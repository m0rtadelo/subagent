/**
 * Simple subagents for pi.
 *
 * Adds a `subagent` tool: the parent model delegates a self-contained task to a
 * named agent. Each agent is a markdown file with YAML frontmatter, executed in a
 * fresh `pi` subprocess with an isolated context window:
 *
 *   ~/.pi/agent/agents/<file>.md   user agents (always available)
 *   .pi/agents/<file>.md           project agents (nearest directory above cwd)
 *
 * Frontmatter:
 *   name: explorer                     required
 *   description: One line for humans   optional (defaults to first body line)
 *   tools: read, bash                  optional allowlist (default: all built-ins)
 *   model: ollama/qwen3.8-27b-q3_S     optional override (default: parent's model)
 *   thinking: high                     optional level (off, minimal, low, medium,
 *                                      high, xhigh, max); default: parent's level
 *                                      when inheriting its model, else pi default
 *   timeout: 30m                     optional wall-clock limit (default: 30m);
 *                                      accepts "90s"/"30m"/"1h30m"/raw seconds,
 *                                      or "off" to disable
 *
 * The markdown body becomes the agent's system prompt (appended to pi's
 * default prompt). The child inherits user packages (needed for provider
 * model catalogs). Multiple `subagent` calls in one model message run in
 * parallel.
 */

import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import type { AgentToolResult, ThinkingLevel } from "@earendil-works/pi-agent-core";
import type { Usage } from "@earendil-works/pi-ai";
import {
	CONFIG_DIR_NAME,
	getAgentDir,
	getMarkdownTheme,
	parseFrontmatter,
	type ExtensionAPI,
	type ExtensionContext,
} from "@earendil-works/pi-coding-agent";
import { Markdown, Text } from "@earendil-works/pi-tui";
import { Type } from "typebox";

// ---------------------------------------------------------------------------
// Agent discovery
// ---------------------------------------------------------------------------

interface AgentConfig {
	name: string;
	description: string;
	tools: string[] | undefined;
	model: string | undefined;
	thinking: ThinkingLevel | undefined;
	/** Resolved wall-clock limit in ms; 0 means no timeout. */
	timeoutMs: number;
	systemPrompt: string;
	source: "user" | "project";
}

type AgentFrontmatter = {
	name?: unknown;
	description?: unknown;
	tools?: unknown;
	model?: unknown;
	thinking?: unknown;
	timeout?: unknown;
};

const THINKING_LEVELS: readonly ThinkingLevel[] = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];

/** Accepts a valid thinking level string; returns undefined otherwise. */
function parseThinkingLevel(value: unknown): ThinkingLevel | undefined {
	if (typeof value !== "string") return undefined;
	const normalized = value.trim().toLowerCase();
	return (THINKING_LEVELS as readonly string[]).includes(normalized)
		? (normalized as ThinkingLevel)
		: undefined;
}

const DEFAULT_SUBAGENT_TIMEOUT_MS = 30 * 60 * 1000;

/**
 * Accepts `timeout: 30m`, `timeout: 90s`, `timeout: 1h30m`, raw seconds (`1800`),
 * or `timeout: off`/`0` to disable. Returns milliseconds (0 = no timeout).
 * Invalid values return undefined so the caller applies the default.
 */
function parseTimeoutMs(value: unknown): number | undefined {
	if (typeof value === "number" && Number.isFinite(value) && value >= 0) return value * 1000;
	if (typeof value !== "string") return undefined;
	const s = value.trim().toLowerCase();
	if (!s) return undefined;
	if (s === "off" || s === "none") return 0;
	if (/^\d+(\.\d+)?$/.test(s)) return Math.round(Number(s) * 1000);
	const m = s.match(/^(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s)?$/);
	if (!m || (!m[1] && !m[2] && !m[3])) return undefined;
	const seconds = Number(m[1] ?? 0) * 3600 + Number(m[2] ?? 0) * 60 + Number(m[3] ?? 0);
	return Math.round(seconds * 1000);
}

// ---------------------------------------------------------------------------
// Live progress
// ---------------------------------------------------------------------------

/** Current activity of the subagent process. */
type SubagentStatus = "starting" | "thinking" | "working";

/** Progress snapshot passed to RunAgentOptions.onProgress. */
interface SubagentProgress {
	status: SubagentStatus;
	elapsedMs: number;
	/** Wall-clock start of the current step (thinking or tool run). */
	stepStartedAt: number;
	lastTool: string | undefined;
	toolCalls: number;
	lastText: string;
	stats: SubagentStats;
}

/** Details carried on partial and final tool results for custom rendering. */
interface SubagentDetails {
	agent: string;
	source: "user" | "project";
	task: string;
	streaming?: boolean;
	status?: SubagentStatus;
	startedAt?: number;
	stepStartedAt?: number;
	lastTool?: string;
	toolCalls?: number;
	lastText?: string;
	stats?: SubagentStats;
	footer?: string;
	timeoutMs?: number;
	contextTotal?: number;
}

/** 45s · 3m 12s · 1h 04m */
function formatElapsed(ms: number): string {
	const s = Math.max(0, Math.floor(ms / 1000));
	const h = Math.floor(s / 3600);
	const m = Math.floor((s % 3600) / 60);
	const rem = s % 60;
	if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m`;
	if (m > 0) return rem > 0 ? `${m}m ${rem}s` : `${m}m`;
	return `${rem}s`;
}

function statusLabel(status: SubagentStatus): string {
	return status === "working" ? "Working" : status === "thinking" ? "Thinking" : "Starting…";
}

/** Accepts `tools: read, bash` (string) or `tools: [read, bash]` (array). */
function parseToolList(value: unknown): string[] | undefined {
	const raw = Array.isArray(value) ? value : typeof value === "string" ? value.split(",") : [];
	const tools = raw
		.filter((t): t is string => typeof t === "string")
		.map((t) => t.trim())
		.filter(Boolean);
	return tools.length > 0 ? tools : undefined;
}

function loadAgentsFromDir(dir: string, source: AgentConfig["source"]): AgentConfig[] {
	let entries: fs.Dirent[];
	try {
		entries = fs.readdirSync(dir, { withFileTypes: true });
	} catch {
		return [];
	}

	const agents: AgentConfig[] = [];
	for (const entry of entries) {
		if (!entry.name.endsWith(".md")) continue;
		if (!entry.isFile() && !entry.isSymbolicLink()) continue;

		const filePath = path.join(dir, entry.name);
		let content: string;
		try {
			content = fs.readFileSync(filePath, "utf-8");
		} catch {
			continue;
		}

		const { frontmatter, body } = parseFrontmatter<AgentFrontmatter>(content);
		const name = typeof frontmatter.name === "string" ? frontmatter.name.trim() : "";
		if (!name) continue;

		const bodyText = body.trim();
		agents.push({
			name,
			description:
				typeof frontmatter.description === "string" && frontmatter.description.trim()
					? frontmatter.description.trim()
					: bodyText.split(/\r?\n/)[0] || name,
			tools: parseToolList(frontmatter.tools),
			model: typeof frontmatter.model === "string" ? frontmatter.model.trim() || undefined : undefined,
			thinking: parseThinkingLevel(frontmatter.thinking),
			timeoutMs: parseTimeoutMs(frontmatter.timeout) ?? DEFAULT_SUBAGENT_TIMEOUT_MS,
			systemPrompt: bodyText,
			source,
		});
	}
	return agents;
}

function findProjectAgentsDir(cwd: string): string | null {
	let dir = cwd;
	for (;;) {
		const candidate = path.join(dir, CONFIG_DIR_NAME, "agents");
		try {
			if (fs.statSync(candidate).isDirectory()) return candidate;
		} catch {
			// not here; keep walking up
		}
		const parent = path.dirname(dir);
		if (parent === dir) return null;
		dir = parent;
	}
}

function discoverAgents(cwd: string): AgentConfig[] {
	const agents = loadAgentsFromDir(path.join(getAgentDir(), "agents"), "user");
	const projectDir = findProjectAgentsDir(cwd);
	if (projectDir) agents.push(...loadAgentsFromDir(projectDir, "project"));
	return agents;
}

// ---------------------------------------------------------------------------
// Subprocess execution
// ---------------------------------------------------------------------------

interface SubagentStats {
	turns: number;
	toolCalls: number;
	input: number;
	output: number;
	cacheRead: number;
	cacheWrite: number;
	cost: number;
	/** Prompt + completion tokens of the latest turn: current context size. */
	contextUsed: number;
	model: string | undefined;
	/** Thinking level in effect (requested; overridden by the provider-reported level when observed). */
	thinking: string | undefined;
	contextTotal?: number;
}

function emptyStats(): SubagentStats {
	return {
		turns: 0,
		toolCalls: 0,
		input: 0,
		output: 0,
		cacheRead: 0,
		cacheWrite: 0,
		cost: 0,
		contextUsed: 0,
		model: undefined,
		thinking: undefined,
	};
}

function formatTokens(count: number): string {
	if (count < 1000) return String(count);
	if (count < 1_000_000) return `${(count / 1000).toFixed(1).replace(/\.0$/, "")}k`;
	return `${(count / 1_000_000).toFixed(1)}M`;
}

/** 90s, 30m, 1h 30m */
function formatDuration(ms: number): string {
	const totalSecs = Math.max(0, Math.round(ms / 1000));
	const h = Math.floor(totalSecs / 3600);
	const m = Math.floor((totalSecs % 3600) / 60);
	const s = totalSecs % 60;
	if (h > 0) return m > 0 ? `${h}h ${m}m` : `${h}h`;
	if (m > 0) return s > 0 ? `${m}m ${s}s` : `${m}m`;
	return `${s}s`;
}

function formatStats(stats: SubagentStats): string {
	const parts = [`${stats.turns} turn${stats.turns === 1 ? "" : "s"}`];
	if (stats.toolCalls > 0) parts.push(`${stats.toolCalls} tool${stats.toolCalls === 1 ? "" : "s"}`);
	if (stats.input) parts.push(`in ${formatTokens(stats.input)}`);
	if (stats.output) parts.push(`out ${formatTokens(stats.output)}`);
	if (stats.cost > 0) parts.push(`$${stats.cost.toFixed(4)}`);
	if (stats.model) parts.push(stats.model);
	if (stats.thinking) parts.push(`thinking: ${stats.thinking}`);
	return parts.join(" · ");
}

/** Spawn the current pi entrypoint (works for node, bun, and global installs). */
function getPiInvocation(args: string[]): { command: string; args: string[] } {
	const script = process.argv[1];
	if (script && !script.startsWith("/$bunfs/root/") && fs.existsSync(script)) {
		return { command: process.execPath, args: [script, ...args] };
	}
	const execName = path.basename(process.execPath).toLowerCase();
	if (!/^(node|bun)(\.exe)?$/.test(execName)) {
		return { command: process.execPath, args };
	}
	return { command: "pi", args };
}

interface RunAgentOptions {
	cwd: string;
	parentModel: string | undefined;
	parentThinkingLevel: ThinkingLevel | undefined;
	signal: AbortSignal | undefined;
	onProgress?: (progress: SubagentProgress) => void;
}

async function runAgent(
	agent: AgentConfig,
	task: string,
	opts: RunAgentOptions,
): Promise<{ output: string; stats: SubagentStats; elapsedMs: number; usage: Usage }> {
	// Note: no --no-extensions, because provider packages (e.g. pi-ollama) are
	// loaded as extensions and the child needs the model catalog to work.
	const args: string[] = ["--mode", "json", "-p", "--no-session"];
	if (agent.tools && agent.tools.length > 0) args.push("--tools", agent.tools.join(","));
	if (agent.model) {
		args.push("--model", agent.model);
	} else if (opts.parentModel) {
		args.push("--model", opts.parentModel);
	}
	// Thinking level: agent frontmatter wins. Otherwise inherit the parent's
	// level when reusing the parent's model; with an agent-specific model,
	// leave it unset so pi applies the per-model default for that model.
	const thinkingLevel = agent.thinking ?? (agent.model ? undefined : opts.parentThinkingLevel);
	if (thinkingLevel) args.push("--thinking", thinkingLevel);

	// Pass the system prompt via a temp file so leading dashes or newlines are safe.
	// Must be pushed before the `--` prompt separator.
	let tmpPromptPath: string | null = null;
	let tmpPromptDir: string | null = null;
	if (agent.systemPrompt) {
		tmpPromptDir = await fs.promises.mkdtemp(path.join(os.tmpdir(), "pi-subagent-"));
		tmpPromptPath = path.join(tmpPromptDir, "prompt.md");
		await fs.promises.writeFile(tmpPromptPath, agent.systemPrompt, { encoding: "utf-8", mode: 0o600 });
		args.push("--append-system-prompt", tmpPromptPath);
	}
	args.push("--", task);

	const stats = emptyStats();
	// Report the requested level up front; if the child's provider reports the
	// level it actually used (providerThinkingLevel), that overrides it.
	if (thinkingLevel) stats.thinking = thinkingLevel;
	let lastText = "";
	let stderr = "";
	let rawStdout = "";
	let wasAborted = false;
	let wasTimedOut = false;
	let liveStatus: SubagentStatus = "starting";
	let lastTool: string | undefined;
	const startedAt = Date.now();
	let stepStartedAt = startedAt;
	let progressTimer: ReturnType<typeof setInterval> | undefined;
	let timeoutTimer: ReturnType<typeof setTimeout> | undefined;

	const emitProgress = () => {
		opts.onProgress?.({
			status: liveStatus,
			elapsedMs: Date.now() - startedAt,
			stepStartedAt,
			lastTool,
			toolCalls: stats.toolCalls,
			lastText,
			stats: { ...stats },
		});
	};

	const handleEvent = (line: string) => {
		if (!line.trim()) return;
		let event: any;
		try {
			event = JSON.parse(line);
		} catch {
			return;
		}
		switch (event.type) {
			case "message_start":
				if (event.message?.role === "assistant") {
					liveStatus = "thinking";
					stepStartedAt = Date.now();
					emitProgress();
				}
				break;
			case "tool_execution_start":
				if (typeof event.toolName === "string") {
					liveStatus = "working";
					lastTool = event.toolName;
					stats.toolCalls++;
					stepStartedAt = Date.now();
					emitProgress();
				}
				break;
			case "tool_execution_end":
				// Model resumes generating after the tool completes.
				liveStatus = "thinking";
				stepStartedAt = Date.now();
				break;
			case "message_end":
				if (event.message?.role === "assistant") {
					const msg = event.message;
					stats.turns++;
					const usage = msg.usage;
					if (usage) {
						stats.input += usage.input || 0;
						stats.output += usage.output || 0;
						stats.cacheRead += usage.cacheRead || 0;
						stats.cacheWrite += usage.cacheWrite || 0;
						stats.cost += usage.cost?.total || 0;
						stats.contextUsed =
							(usage.input || 0) + (usage.cacheRead || 0) + (usage.cacheWrite || 0) + (usage.output || 0);
					}
					if (typeof msg.provider === "string" && typeof msg.model === "string") {
						stats.model = `${msg.provider}/${msg.model}`;
					}
					if (typeof msg.providerThinkingLevel === "string" && msg.providerThinkingLevel) {
						stats.thinking = msg.providerThinkingLevel;
					}
					const text = (msg.content ?? [])
						.filter((part: any) => part.type === "text")
						.map((part: any) => part.text)
						.join("");
					if (text) {
						lastText = text;
						emitProgress();
					}
				}
				break;
		}
	};

	try {
		const exitCode = await new Promise<number>((resolve) => {
			const { command, args: spawnArgs } = getPiInvocation(args);
			const proc = spawn(command, spawnArgs, {
				cwd: opts.cwd,
				shell: false,
				stdio: ["ignore", "pipe", "pipe"],
			});

			let buffer = "";
			const flushLine = (line: string) => {
				if (line.trim()) {
					rawStdout += line + "\n";
					handleEvent(line);
				}
			};

			proc.stdout.on("data", (data: Buffer) => {
				buffer += data.toString();
				const lines = buffer.split("\n");
				buffer = lines.pop() ?? "";
				for (const line of lines) flushLine(line);
			});
			proc.stderr.on("data", (data: Buffer) => {
				stderr += data.toString();
			});
			proc.on("close", (code) => {
				flushLine(buffer);
				resolve(code ?? 0);
			});
			proc.on("error", () => resolve(1));

			if (opts.signal) {
				const kill = () => {
					wasAborted = true;
					proc.kill("SIGTERM");
					setTimeout(() => {
						if (!proc.killed) proc.kill("SIGKILL");
					}, 5000);
				};
				if (opts.signal.aborted) kill();
				else opts.signal.addEventListener("abort", kill, { once: true });
			}

			if (agent.timeoutMs > 0) {
				timeoutTimer = setTimeout(() => {
					wasTimedOut = true;
					proc.kill("SIGTERM");
					setTimeout(() => {
						if (!proc.killed) proc.kill("SIGKILL");
					}, 5000);
				}, agent.timeoutMs);
			}

			// Refresh the elapsed-time display once per second.
			progressTimer = setInterval(emitProgress, 1000);
		});

		if (wasTimedOut) {
			throw new Error(`Subagent "${agent.name}" timed out after ${formatDuration(agent.timeoutMs)}`);
		}
		if (wasAborted) throw new Error("Subagent aborted");
		if (exitCode !== 0) {
			throw new Error(stderr.trim().slice(-4000) || `subagent process exited with code ${exitCode}`);
		}

		return {
			output: lastText || rawStdout.trim(),
			stats,
			elapsedMs: Date.now() - startedAt,
			usage: {
				input: stats.input,
				output: stats.output,
				cacheRead: stats.cacheRead,
				cacheWrite: stats.cacheWrite,
				totalTokens: stats.input + stats.output + stats.cacheRead + stats.cacheWrite,
				cost: {
					input: 0,
					output: 0,
					cacheRead: 0,
					cacheWrite: 0,
					total: stats.cost,
				},
			},
		};
	} finally {
		if (progressTimer) clearInterval(progressTimer);
		if (timeoutTimer) clearTimeout(timeoutTimer);
		if (tmpPromptPath) {
			try {
				fs.unlinkSync(tmpPromptPath);
			} catch {
				/* ignore */
			}
		}
		if (tmpPromptDir) {
			try {
				fs.rmdirSync(tmpPromptDir);
			} catch {
				/* ignore */
			}
		}
	}
}

/** Context window of the model the subagent will run with (undefined if unknown). */
function resolveContextTotal(agent: AgentConfig, ctx: ExtensionContext): number | undefined {
	const lookup = (ref: string): number | undefined => {
		const idx = ref.indexOf("/");
		if (idx <= 0) return undefined;
		return ctx.modelRegistry.find(ref.slice(0, idx), ref.slice(idx + 1))?.contextWindow;
	};
	if (agent.model) return lookup(agent.model);
	return ctx.model?.contextWindow;
}

// ---------------------------------------------------------------------------
// Extension entry
// ---------------------------------------------------------------------------

const SubagentParams = Type.Object({
	agent: Type.String({ description: "Name of the subagent to run" }),
	task: Type.String({
		description:
			"Complete, self-contained task description. The subagent cannot see this conversation, so include all context it needs.",
	}),
	// Optional per-run overrides. Any value provided here takes precedence over
	// the same field defined in the agent's .md frontmatter. Omitted fields fall
	// back to the frontmatter value, and then to pi's current settings.
	model: Type.Optional(
		Type.String({
			description:
				"Optional model override (e.g. 'ollama/qwen3.5-7b'). Overrides the agent's 'model' frontmatter; defaults to pi's current model.",
		}),
	),
	thinking: Type.Optional(
		Type.String({
			description:
				"Optional thinking level override (off, minimal, low, medium, high, xhigh, max). Overrides the agent's 'thinking' frontmatter; defaults to pi's current level.",
		}),
	),
	tools: Type.Optional(
		Type.String({
			description:
				"Optional comma-separated tool allowlist override (e.g. 'read,bash'). Overrides the agent's 'tools' frontmatter; defaults to all built-ins.",
		}),
	),
	timeout: Type.Optional(
		Type.String({
			description:
				"Optional wall-clock timeout override (e.g. '30m', '90s', '1h30m', raw seconds, or 'off'). Overrides the agent's 'timeout' frontmatter; default 30m.",
		}),
	),
});

type AgentRun = {
	name: string;
	task: string;
	output: string;
	stats: SubagentStats;
	elapsedMs: number;
	model: string | undefined;
	thinking: string | undefined;
	timeoutMs: number;
	timestamp: number;
};

const agentRunHistory: AgentRun[] = [];
const MAX_HISTORY = 50;

export default function (pi: ExtensionAPI) {
	const startupAgents = discoverAgents(process.cwd());
	const agentList = startupAgents.map((a) => a.name).join(", ") || "none";
	const userAgentsDir = path.join(getAgentDir(), "agents");

	pi.registerTool({
		name: "subagent",
		label: "Subagent",
		description: [
			"Delegate a self-contained task to a specialized subagent with an isolated context window.",
			"The subagent runs in a fresh pi process with its own system prompt and tools; only its final text is returned here.",
			"Issue multiple subagent calls in one message to run them in parallel.",
			"Each run has a per-agent wall-clock timeout (default 30 minutes; configurable via the agent's \"timeout\" frontmatter). The footer shows elapsed/limit and context used/total.",
			"You can override the agent's settings for this run by passing any of: model, thinking, tools, timeout. A provided value wins over the agent's .md frontmatter; omit a field to use the frontmatter value, or pi's current settings if the frontmatter also omits it.",
			`Available agents: ${agentList}. New ones can be defined as markdown files in ${userAgentsDir} or in .pi/agents/ of the project.`,
		].join(" "),
		parameters: SubagentParams,
		promptSnippet: "Delegate self-contained subtasks to specialized subagents (isolated context).",

		async execute(_toolCallId, params, signal, onUpdate, ctx) {
			const agents = discoverAgents(ctx.cwd);
			const agent = agents.find((a) => a.name === params.agent);
			if (!agent) {
				const available = agents.map((a) => `"${a.name}" (${a.source})`).join(", ") || "none";
				throw new Error(`Unknown subagent "${params.agent}". Available: ${available}.`);
			}

			// Per-run overrides: a value provided in the tool call wins over the
			// agent's .md frontmatter. Omitted fields fall back to the frontmatter
			// value, and then to pi's current settings (handled inside runAgent).
			const effectiveModel = params.model?.trim() || agent.model;
			const effectiveThinking =
				params.thinking?.trim() ? (parseThinkingLevel(params.thinking) ?? agent.thinking) : agent.thinking;
			const effectiveTools =
				params.tools?.trim() ? (parseToolList(params.tools) ?? agent.tools) : agent.tools;
			const effectiveTimeout =
				params.timeout?.trim() ? (parseTimeoutMs(params.timeout) ?? agent.timeoutMs) : agent.timeoutMs;
			const resolved: AgentConfig = {
				...agent,
				model: effectiveModel,
				thinking: effectiveThinking,
				tools: effectiveTools,
				timeoutMs: effectiveTimeout,
			};

			const startedAt = Date.now();
			const contextTotal = resolveContextTotal(resolved, ctx);
			const result = await runAgent(resolved, params.task, {
				cwd: ctx.cwd,
				parentModel: ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : undefined,
				parentThinkingLevel: ctx.thinkingLevel,
				signal,
				onProgress: (progress) => {
					const stepElapsed = formatElapsed(Date.now() - progress.stepStartedAt);
					const text = `${agent.name} · ${statusLabel(progress.status)} [${stepElapsed}]${progress.lastTool ? `\nLast tool: ${progress.lastTool}` : ""}`;
					onUpdate?.({
						content: [{ type: "text", text }],
						details: {
							agent: agent.name,
							source: agent.source,
							task: params.task,
							streaming: true,
							status: progress.status,
							startedAt,
							stepStartedAt: progress.stepStartedAt,
							lastTool: progress.lastTool,
							toolCalls: progress.toolCalls,
							lastText: progress.lastText,
							stats: progress.stats,
							timeoutMs: resolved.timeoutMs,
							contextTotal,
						} satisfies SubagentDetails,
					});
				},
			});

			const timeBudget = resolved.timeoutMs > 0 ? formatDuration(resolved.timeoutMs) : "no limit";
			const elapsed = formatElapsed(Date.now() - startedAt);
			const ctxLabel = result.stats.contextUsed
				? `ctx ${formatTokens(result.stats.contextUsed)}${contextTotal ? `/${formatTokens(contextTotal)}` : ""}`
				: "";
			const footer = `[${agent.name} · ${formatStats(result.stats)} · ${elapsed} / ${timeBudget}${ctxLabel ? ` · ${ctxLabel}` : ""}]`;
			const text = result.output
				? `${result.output}\n\n${footer}`
				: `(subagent produced no output)\n\n${footer}`;

			agentRunHistory.unshift({
				name: agent.name,
				task: params.task,
				output: result.output || "",
				stats: result.stats,
				elapsedMs: Date.now() - startedAt,
				model: result.stats.model,
				thinking: result.stats.thinking,
				timeoutMs: resolved.timeoutMs,
				timestamp: Date.now(),
			});
			if (agentRunHistory.length > MAX_HISTORY) {
				agentRunHistory.pop();
			}

			return {
				content: [{ type: "text", text }],
				details: {
					agent: agent.name,
					source: agent.source,
					task: params.task,
					stats: result.stats,
					footer,
					timeoutMs: resolved.timeoutMs,
					contextTotal,
				} satisfies SubagentDetails,
				usage: result.usage,
			} satisfies AgentToolResult;
		},

		renderCall(args, theme, _context) {
			const taskPreview = args.task
				? args.task.length > 70
					? `${args.task.slice(0, 70)}…`
					: args.task
				: "";
			let text = theme.fg("toolTitle", theme.bold("subagent ")) + theme.fg("accent", args.agent);
			if (taskPreview) text += `\n  ${theme.fg("dim", taskPreview)}`;
			return new Text(text, 0, 0);
		},

		renderResult(result, { expanded, isPartial }, theme, _context) {
			const details = result.details as SubagentDetails | undefined;

			// Live status while the subagent is running.
			if (isPartial && details?.streaming) {
				const status = details.status ?? "starting";
				const elapsed = formatElapsed(Date.now() - (details.stepStartedAt ?? details.startedAt ?? Date.now()));
				const phase = status === "working" && details.lastTool ? `Working: ${details.lastTool}` : statusLabel(status);
				const statusText =
					status === "working" ? theme.fg("toolTitle", phase) : theme.fg("accent", phase);
				let text = `${statusText} ${theme.fg("muted", `[${elapsed}]`)}`;
				if (status !== "working" && details.lastTool) {
					text += `\n${theme.fg("muted", "Last tool: ")}${theme.fg("toolOutput", details.lastTool)}`;
				}
				if (details.lastText) {
					const snippet = details.lastText.trim().split("\n").slice(-2).join(" ").trim();
					if (snippet) {
						const short = snippet.length > 160 ? `${snippet.slice(0, 160)}…` : snippet;
						text += `\n${theme.fg("dim", `» ${short}`)}`;
					}
				}
				if (details.stats) {
					const liveElapsed = formatElapsed(Date.now() - (details.startedAt ?? Date.now()));
					const budget =
						details.timeoutMs !== undefined
							? details.timeoutMs > 0
								? ` · ${liveElapsed} / ${formatDuration(details.timeoutMs)}`
								: ` · ${liveElapsed} / no limit`
							: ` · ${liveElapsed}`;
					const ctx =
						details.stats.contextUsed > 0
							? ` · ctx ${formatTokens(details.stats.contextUsed)}${details.contextTotal ? `/${formatTokens(details.contextTotal)}` : ""}`
							: "";
					text += `\n${theme.fg("mdHeading", `[${details.agent} · ${formatStats(details.stats)}${budget}${ctx}]`)}`;
				}
				return new Text(text, 0, 0);
			}

			const block = result.content[0];
			const text = block?.type === "text" ? (block.text ?? "(no output)") : "(no output)";

			if (result.isError) {
				return new Text(theme.fg("error", text), 0, 0);
			}

			if (expanded) {
				return new Markdown(text.trim(), 0, 0, getMarkdownTheme());
			}

			// Collapsed: preview the first lines, always with the footer.
			let lines = text.split("\n");
			if (details?.footer && lines[lines.length - 1] === details.footer) {
				lines = lines.slice(0, -1);
			}
			const PREVIEW_LINES = 8;
			const shown = lines.slice(0, PREVIEW_LINES);
			const remaining = lines.length - shown.length;
			let preview = shown.map((l) => theme.fg("toolOutput", l)).join("\n");
			if (remaining > 0) preview += `\n${theme.fg("muted", `… (${remaining} more lines)`)}`;
			if (details?.footer) preview += `\n${theme.fg("mdHeading", details.footer)}`;
			return new Text(preview, 0, 0);
		},
	});

	pi.registerCommand("agents", {
		description: "List available subagents",
		handler: (_args, ctx) => {
			const agents = discoverAgents(ctx.cwd);
			if (agents.length === 0) {
				ctx.ui.notify(`No subagents found. Add markdown files to ${userAgentsDir}/ or .pi/agents/.`, "info");
				return;
			}
			const lines = agents.map((a) => {
				const tools = a.tools ? a.tools.join(", ") : "all built-ins";
				const model = a.model ? ` | ${a.model}` : "";
				const thinking = a.thinking ? ` | thinking: ${a.thinking}` : "";
				const timeout = a.timeoutMs === 0 ? "none" : formatDuration(a.timeoutMs);
				return `- ${a.name} (${a.source}) — ${a.description} [tools: ${tools}${model}${thinking} | timeout: ${timeout}]`;
			});
			ctx.ui.notify(`Subagents:\n${lines.join("\n")}`, "info");
		},
	});

	pi.registerCommand("agents-status", {
		description: "Show status of agents run in current session",
		handler: (_args, ctx) => {
			if (agentRunHistory.length === 0) {
				ctx.ui.notify("No agents have been run in this session yet.", "info");
				return;
			}
			const lines = agentRunHistory.map((run, i) => {
				const model = run.model ? ` | ${run.model}` : "";
				const thinking = run.thinking ? ` | thinking: ${run.thinking}` : "";
				const timeout = run.timeoutMs === 0 ? "none" : formatDuration(run.timeoutMs);
				const ctxLabel = run.stats.contextUsed
					? `ctx ${formatTokens(run.stats.contextUsed)}${run.stats.contextTotal ? `/${formatTokens(run.stats.contextTotal)}` : ""}`
					: "";
				const statsSummary = `${run.stats.turns} turn${run.stats.turns === 1 ? "" : "s"} · ${run.stats.toolCalls} tool${run.stats.toolCalls === 1 ? "" : "s"} · in ${formatTokens(run.stats.input)} · out ${formatTokens(run.stats.output)} · ${formatDuration(run.elapsedMs)}`;
				return `${i + 1}. ${run.name} [${statsSummary}${model}${thinking} | ${formatDuration(run.elapsedMs)} · ${ctxLabel}]\n   Task: ${run.task.substring(0, 60)}${run.task.length > 60 ? "…" : ""}`;
			});
			ctx.ui.notify(`Agent Run History:\n${lines.join("\n")}`, "info");
		},
	});
}
