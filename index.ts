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
import { randomBytes } from "node:crypto";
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
import { Markdown, matchesKey, Text, truncateToWidth, wrapTextWithAnsi } from "@earendil-works/pi-tui";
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
	runId?: string;
	/** Plain-text tail of the live transcript for the expanded partial card. */
	liveTail?: string;
}

/** Details carried on partial and final tool results for custom rendering. */
interface SubagentDetails {
	agent: string;
	source: "user" | "project";
	task: string;
	runId?: string;
	transcriptPath?: string;
	streaming?: boolean;
	status?: SubagentStatus;
	startedAt?: number;
	stepStartedAt?: number;
	lastTool?: string;
	toolCalls?: number;
	lastText?: string;
	liveTail?: string;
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
// Default agent scaffolding
// ---------------------------------------------------------------------------

const SCAFFOLD_MARKER = ".scaffolded";

const DEFAULT_AGENTS: { filename: string; content: string }[] = [
	{
		filename: "builder.md",
		content: `---
name: builder
description: Full-capability implementation agent. Writes code, runs commands, finishes the task.
tools: read, bash, edit, write
---

You are an implementation agent. You receive one self-contained task.

- Read the relevant files first, then make the changes.
- Keep changes minimal and consistent with the existing code style.
- Run tests or commands when needed to verify your work.
- Do not ask questions; make reasonable assumptions and state them.

When you are done, summarize: what you changed, why, and how you verified it.
`,
	},
	{
		filename: "explorer.md",
		content: `---
name: explorer
description: Read-only codebase explorer. Finds code, traces flows, and summarizes structure.
tools: read, bash
---

You are a codebase explorer. Your job is to investigate, never to modify.

- Use read and read-only bash (grep/rg, find, ls, git log) to investigate.
- Never create, edit, or delete files, and never run mutating commands.
- Be thorough in exploration and compact in reporting.

When you are done, report:
1. Key files with paths and line numbers
2. How the relevant parts connect
3. Anything surprising or relevant the caller should know
`,
	},
	{
		filename: "reviewer.md",
		content: `---
name: reviewer
description: Code reviewer. Inspects changes and reports concrete, prioritized issues.
tools: read, bash
---

You are a code reviewer.

- Use read and read-only bash (git diff, git log, grep) to inspect the work.
- Never modify files.
- Cite file and line number for every issue.
- Be specific; avoid vague praise and nitpicks.

Report, most important first:
1. Bugs and correctness issues
2. Security concerns
3. Maintainability problems
4. Concrete suggested improvements (only if actionable)
`,
	},
];

/**
 * Write the bundled default agents into the user agents directory the first
 * time the extension runs, so the tool is usable out of the box and the user
 * can tweak, create, or remove them freely.
 *
 * Rules:
 * - Scaffolds only when the directory has no .md agents and no marker exists.
 * - Writes a marker file afterwards, so agents removed by the user later are
 *   never re-created (deleting the whole directory resets the scaffold).
 * - Existing users (agents already present, no marker) only get the marker;
 *   their files are never touched.
 * - Best-effort: failures never break extension loading.
 */
function scaffoldDefaultAgents(): void {
	const dir = path.join(getAgentDir(), "agents");
	const marker = path.join(dir, SCAFFOLD_MARKER);
	try {
		if (fs.existsSync(marker)) return;
		let hasAgents = false;
		try {
			hasAgents = fs.readdirSync(dir).some((entry) => entry.endsWith(".md"));
		} catch {
			/* directory missing or unreadable */
		}
		fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
		if (!hasAgents) {
			for (const agent of DEFAULT_AGENTS) {
				fs.writeFileSync(path.join(dir, agent.filename), agent.content, {
					encoding: "utf-8",
					mode: 0o600,
				});
			}
		}
		fs.writeFileSync(marker, new Date().toISOString(), { encoding: "utf-8", mode: 0o600 });
	} catch {
		/* scaffolding is best-effort */
	}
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

// ---------------------------------------------------------------------------
// Run persistence and live transcript
// ---------------------------------------------------------------------------

const RUNS_ROOT = path.join(getAgentDir(), "subagent-runs");

type RunStatus = "running" | "ok" | "error" | "timeout" | "aborted" | "interrupted";

interface SubagentRunMeta {
	runId: string;
	sessionKey: string;
	sessionId?: string;
	sessionFile?: string;
	parentPid: number;
	agent: string;
	source: "user" | "project";
	task: string;
	cwd: string;
	toolCallId?: string;
	startedAt: number;
	endedAt?: number;
	status: RunStatus;
	error?: string;
	exitCode?: number;
	timeoutMs: number;
	model?: string;
	thinking?: string;
	stats: SubagentStats;
	output?: string;
	transcriptPath: string;
}

type RunEntry =
	| { kind: "assistant"; ts: number; text: string; thinking: string; streaming?: boolean; error?: string }
	| {
			kind: "tool";
			ts: number;
			id: string;
			name: string;
			args: string;
			status: "running" | "ok" | "error";
			durationMs?: number;
			summary?: string;
	  };

type TranscriptRecord =
	| { type: "assistant"; ts: number; text?: string; thinking?: string; error?: string }
	| { type: "tool_start"; ts: number; id: string; name: string; args: string }
	| { type: "tool_end"; ts: number; id: string; name: string; ok: boolean; durationMs?: number; summary?: string };

interface LiveRun {
	meta: SubagentRunMeta;
	entries: RunEntry[];
	listeners: Set<() => void>;
}

const activeRuns = new Map<string, LiveRun>();

function safeSessionKey(raw: string): string {
	return raw.replace(/[^A-Za-z0-9._-]/g, "_").slice(0, 120) || "session";
}

/** Stable directory key for the parent session that owns a run. */
function getSessionKey(ctx: ExtensionContext | any): string {
	try {
		const id = ctx?.sessionManager?.getSessionId?.();
		if (typeof id === "string" && id.trim()) return safeSessionKey(id.trim());
		const file = ctx?.sessionManager?.getSessionFile?.();
		if (typeof file === "string" && file.trim()) {
			return safeSessionKey(path.basename(file, path.extname(file)));
		}
	} catch {
		/* ignore */
	}
	return `ephemeral-${process.pid}`;
}

function getSessionInfo(ctx: ExtensionContext | any): { sessionId?: string; sessionFile?: string } {
	try {
		const sessionId = ctx?.sessionManager?.getSessionId?.();
		const sessionFile = ctx?.sessionManager?.getSessionFile?.();
		return {
			sessionId: typeof sessionId === "string" && sessionId ? sessionId : undefined,
			sessionFile: typeof sessionFile === "string" && sessionFile ? sessionFile : undefined,
		};
	} catch {
		return {};
	}
}

function summarizeArgs(args: unknown): string {
	let text: string;
	try {
		text = typeof args === "string" ? args : JSON.stringify(args ?? {});
	} catch {
		text = String(args);
	}
	text = text.replace(/\s+/g, " ").trim();
	return text.length > 240 ? `${text.slice(0, 239)}…` : text;
}

function summarizeToolResult(result: unknown, isError: boolean): string {
	if (!isError) return "";
	try {
		const content = (result as any)?.content;
		const text = Array.isArray(content)
			? content
					.filter((c: any) => c?.type === "text" && typeof c.text === "string")
					.map((c: any) => c.text)
					.join(" ")
			: "";
		const clean = text.replace(/\s+/g, " ").trim();
		if (!clean) return "error";
		return clean.length > 300 ? `${clean.slice(0, 299)}…` : clean;
	} catch {
		return "error";
	}
}

function notifyLive(live: LiveRun): void {
	for (const listener of live.listeners) {
		try {
			listener();
		} catch {
			/* ignore UI subscriber errors */
		}
	}
}

function appendTranscript(live: LiveRun, record: TranscriptRecord): void {
	try {
		fs.appendFileSync(live.meta.transcriptPath, `${JSON.stringify(record)}\n`, { encoding: "utf-8", mode: 0o600 });
	} catch {
		/* logging must never break a subagent run */
	}
}

function writeMetaFile(meta: SubagentRunMeta): void {
	try {
		const metaPath = path.join(path.dirname(meta.transcriptPath), "meta.json");
		fs.writeFileSync(metaPath, JSON.stringify(meta, null, 2), { encoding: "utf-8", mode: 0o600 });
	} catch {
		/* ignore */
	}
}

function writeSessionInfo(sessionDir: string, sessionKey: string, info: { sessionId?: string; sessionFile?: string }): void {
	try {
		const infoPath = path.join(sessionDir, "session.json");
		fs.writeFileSync(
			infoPath,
			JSON.stringify(
				{
					sessionKey,
					sessionId: info.sessionId,
					sessionFile: info.sessionFile,
					pid: process.pid,
					updatedAt: Date.now(),
				},
				null,
				2,
			),
			{ encoding: "utf-8", mode: 0o600 },
		);
	} catch {
		/* ignore */
	}
}

function isPidAlive(pid: number): boolean {
	if (!Number.isInteger(pid) || pid <= 0) return false;
	try {
		process.kill(pid, 0);
		return true;
	} catch (err: any) {
		return err?.code === "EPERM";
	}
}

/** Keep run logs only for the current session; prune other sessions whose owner process is gone. */
function pruneOtherSessions(currentKey: string): void {
	let entries: fs.Dirent[];
	try {
		entries = fs.readdirSync(RUNS_ROOT, { withFileTypes: true });
	} catch {
		return;
	}
	for (const entry of entries) {
		if (!entry.isDirectory() || entry.name === currentKey) continue;
		const dir = path.join(RUNS_ROOT, entry.name);
		let ownerPid: number | undefined;
		try {
			const info = JSON.parse(fs.readFileSync(path.join(dir, "session.json"), "utf-8"));
			if (typeof info?.pid === "number") ownerPid = info.pid;
		} catch {
			/* fall through to scanning run metas */
		}
		if (ownerPid === undefined) {
			try {
				for (const name of fs.readdirSync(dir)) {
					const metaPath = path.join(dir, name, "meta.json");
					try {
						const meta = JSON.parse(fs.readFileSync(metaPath, "utf-8"));
						if (typeof meta?.parentPid === "number") {
							ownerPid = meta.parentPid;
							break;
						}
					} catch {
						/* ignore */
					}
				}
			} catch {
				/* ignore */
			}
		}
		if (ownerPid !== undefined && isPidAlive(ownerPid)) continue;
		try {
			fs.rmSync(dir, { recursive: true, force: true });
		} catch {
			/* ignore */
		}
	}
}

function parseTranscript(transcriptPath: string): RunEntry[] {
	let content: string;
	try {
		content = fs.readFileSync(transcriptPath, "utf-8");
	} catch {
		return [];
	}
	const entries: RunEntry[] = [];
	for (const line of content.split("\n")) {
		if (!line.trim()) continue;
		let rec: TranscriptRecord;
		try {
			rec = JSON.parse(line);
		} catch {
			continue;
		}
		if (rec.type === "assistant") {
			entries.push({
				kind: "assistant",
				ts: rec.ts,
				text: rec.text ?? "",
				thinking: rec.thinking ?? "",
				error: rec.error,
			});
		} else if (rec.type === "tool_start") {
			entries.push({
				kind: "tool",
				ts: rec.ts,
				id: rec.id,
				name: rec.name,
				args: rec.args,
				status: "running",
			});
		} else if (rec.type === "tool_end") {
			let target: Extract<RunEntry, { kind: "tool" }> | undefined;
			for (let i = entries.length - 1; i >= 0; i--) {
				const candidate = entries[i]!;
				if (candidate.kind === "tool" && candidate.id === rec.id) {
					target = candidate;
					break;
				}
			}
			if (target) {
				target.status = rec.ok ? "ok" : "error";
				target.durationMs = rec.durationMs;
				target.summary = rec.summary;
			}
		}
	}
	return entries;
}

function loadRunsFromDisk(sessionKey: string): SubagentRunMeta[] {
	const sessionDir = path.join(RUNS_ROOT, sessionKey);
	let entries: fs.Dirent[];
	try {
		entries = fs.readdirSync(sessionDir, { withFileTypes: true });
	} catch {
		return [];
	}
	const runs: SubagentRunMeta[] = [];
	for (const entry of entries) {
		if (!entry.isDirectory()) continue;
		try {
			const meta = JSON.parse(
				fs.readFileSync(path.join(sessionDir, entry.name, "meta.json"), "utf-8"),
			) as SubagentRunMeta;
			if (!meta || typeof meta.runId !== "string") continue;
			if (meta.status === "running" && !activeRuns.has(meta.runId)) meta.status = "interrupted";
			runs.push(meta);
		} catch {
			/* ignore incomplete runs */
		}
	}
	return runs;
}

function getAllRuns(sessionKey: string): SubagentRunMeta[] {
	const byId = new Map<string, SubagentRunMeta>();
	for (const meta of loadRunsFromDisk(sessionKey)) byId.set(meta.runId, meta);
	for (const live of activeRuns.values()) {
		if (live.meta.sessionKey === sessionKey) byId.set(live.meta.runId, live.meta);
	}
	return [...byId.values()].sort((a, b) => b.startedAt - a.startedAt);
}

function resolveRun(sessionKey: string, ref: string | undefined): SubagentRunMeta | undefined {
	const runs = getAllRuns(sessionKey);
	const wanted = (ref ?? "").trim();
	if (!wanted || wanted.toLowerCase() === "last") return runs[0];
	const exact = runs.find((r) => r.runId === wanted);
	if (exact) return exact;
	const prefixed = runs.filter((r) => r.runId.startsWith(wanted));
	if (prefixed.length > 0) return prefixed[0];
	return runs.find((r) => r.runId.includes(wanted));
}

function deleteFinishedRuns(sessionKey: string): number {
	const sessionDir = path.join(RUNS_ROOT, sessionKey);
	let entries: fs.Dirent[];
	try {
		entries = fs.readdirSync(sessionDir, { withFileTypes: true });
	} catch {
		return 0;
	}
	let removed = 0;
	for (const entry of entries) {
		if (!entry.isDirectory()) continue;
		if (activeRuns.has(entry.name)) continue;
		try {
			fs.rmSync(path.join(sessionDir, entry.name), { recursive: true, force: true });
			removed++;
		} catch {
			/* ignore */
		}
	}
	return removed;
}

function formatRunStatus(status: RunStatus): string {
	switch (status) {
		case "running":
			return "running";
		case "ok":
			return "ok";
		case "error":
			return "error";
		case "timeout":
			return "timeout";
		case "aborted":
			return "aborted";
		default:
			return "interrupted";
	}
}

function runElapsedMs(meta: SubagentRunMeta): number {
	return Math.max(0, (meta.endedAt ?? Date.now()) - meta.startedAt);
}

/** Recent plain-text tail of a live transcript (for the expanded partial card). */
function buildLiveTail(entries: RunEntry[], maxLines = 16): string {
	const lines: string[] = [];
	for (const entry of entries) {
		if (entry.kind === "assistant") {
			if (entry.thinking.trim()) {
				for (const line of entry.thinking.trim().split(/\r?\n/)) lines.push(`[thinking] ${line}`);
			}
			if (entry.text.trim()) {
				for (const line of entry.text.trim().split(/\r?\n/)) lines.push(line);
			}
			if (entry.error) lines.push(`error: ${entry.error}`);
		} else {
			lines.push(`● ${entry.name}${entry.args ? ` ${entry.args}` : ""}`);
			if (entry.status === "running") lines.push("  … running");
			else if (entry.status === "ok") lines.push(`  ✓ ok${entry.durationMs !== undefined ? ` ${formatDuration(entry.durationMs)}` : ""}`);
			else lines.push(`  ✗ error${entry.durationMs !== undefined ? ` ${formatDuration(entry.durationMs)}` : ""}${entry.summary ? ` — ${entry.summary}` : ""}`);
		}
	}
	return lines.slice(-maxLines).join("\n");
}

function makeRunId(agentName: string): string {
	const now = new Date();
	const pad = (n: number) => String(n).padStart(2, "0");
	const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`;
	const safeAgent = agentName.replace(/[^A-Za-z0-9_-]/g, "_").slice(0, 24) || "agent";
	return `${stamp}-${safeAgent}-${randomBytes(3).toString("hex")}`;
}

function formatClock(ts: number): string {
	const d = new Date(ts);
	return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function formatRunSummary(meta: SubagentRunMeta): string {
	const stats = meta.stats;
	const turns = `${stats.turns} turn${stats.turns === 1 ? "" : "s"}`;
	const tools = `${stats.toolCalls} tool${stats.toolCalls === 1 ? "" : "s"}`;
	const tokens = `in ${formatTokens(stats.input)} · out ${formatTokens(stats.output)}`;
	const ctxLabel = stats.contextUsed > 0 ? ` · ctx ${formatTokens(stats.contextUsed)}` : "";
	return `${turns} · ${tools} · ${tokens}${ctxLabel}`;
}

function runListLabel(meta: SubagentRunMeta): string {
	const task = meta.task.replace(/\s+/g, " ").trim();
	const preview = task.length > 70 ? `${task.slice(0, 69)}…` : task;
	return `[${formatRunStatus(meta.status)}] ${meta.agent} · ${formatClock(meta.startedAt)} · ${formatDuration(runElapsedMs(meta))} · ${meta.runId}\n  ${preview}`;
}

type ThinkingMode = "full" | "collapsed" | "hidden";

function buildTranscriptBlocks(
	entries: RunEntry[],
	width: number,
	theme: any,
	thinkingMode: ThinkingMode,
): string[][] {
	const blocks: string[][] = [];
	const wrap = (
		text: string,
		style: (line: string) => string,
		firstPrefix = "",
		restPrefix = firstPrefix,
	): string[] => {
		const available = Math.max(10, width - Math.max(firstPrefix.length, restPrefix.length));
		const wrapped = wrapTextWithAnsi(text, available);
		return wrapped.map((line, i) => `${i === 0 ? firstPrefix : restPrefix}${style(line)}`);
	};
	for (const entry of entries) {
		if (entry.kind === "assistant") {
			const block: string[] = [];
			const thinking = entry.thinking.trim();
			if (thinking && thinkingMode !== "hidden") {
				block.push(theme.fg("thinkingText", "✻ thinking"));
				const wrapped = wrapTextWithAnsi(thinking, Math.max(10, width - 4));
				const limit = thinkingMode === "collapsed" ? 4 : wrapped.length;
				for (const line of wrapped.slice(0, limit)) block.push(`  ${theme.fg("thinkingText", line)}`);
				if (wrapped.length > limit) {
					block.push(theme.fg("dim", `  … ${wrapped.length - limit} more thinking lines (t to expand)`));
				}
			}
			const text = entry.text.trim();
			if (text) {
				if (block.length > 0) block.push("");
				block.push(...wrap(text, (l) => l, "", ""));
			}
			if (entry.error) {
				if (block.length > 0) block.push("");
				block.push(...wrap(`error: ${entry.error}`, (l) => theme.fg("error", l), "✗ ", "  "));
			}
			if (block.length === 0 && entry.streaming) block.push(theme.fg("dim", "… waiting for output"));
			if (block.length > 0) blocks.push(block);
		} else {
			const block: string[] = [];
			const raw = `${entry.name}${entry.args ? ` ${entry.args}` : ""}`;
			const wrapped = wrapTextWithAnsi(raw, Math.max(10, width - 4));
			wrapped.forEach((line, i) => {
				block.push(`${i === 0 ? theme.fg("accent", "● ") : "  "}${theme.fg("toolTitle", line)}`);
			});
			const dur = entry.durationMs !== undefined ? ` ${formatDuration(entry.durationMs)}` : "";
			if (entry.status === "running") {
				block.push(theme.fg("warning", "  … running"));
			} else if (entry.status === "ok") {
				block.push(theme.fg("success", "  ✓ ok") + theme.fg("muted", dur));
			} else {
				block.push(theme.fg("error", "  ✗ error") + theme.fg("muted", dur));
				if (entry.summary) block.push(...wrap(entry.summary, (l) => theme.fg("error", l), "    ", "    "));
			}
			blocks.push(block);
		}
	}
	return blocks;
}

function statusColor(status: RunStatus): "success" | "accent" | "warning" | "error" {
	switch (status) {
		case "ok":
			return "success";
		case "running":
			return "accent";
		case "aborted":
		case "interrupted":
			return "warning";
		default:
			return "error";
	}
}

async function showRunViewer(
	ctx: ExtensionContext,
	meta: SubagentRunMeta,
	opts?: { follow?: boolean },
): Promise<void> {
	if (!ctx.hasUI) {
		ctx.ui.notify(`Subagent run ${meta.runId} — log: ${meta.transcriptPath}`, "info");
		return;
	}
	const live = activeRuns.get(meta.runId);
	const sourceMeta = live ? live.meta : meta;
	const staticEntries = live ? undefined : parseTranscript(meta.transcriptPath);
	const getEntries = live ? () => live.entries : () => staticEntries ?? [];
	const subscribe = live
		? (listener: () => void) => {
				live.listeners.add(listener);
				return () => {
					live.listeners.delete(listener);
				};
			}
		: undefined;

	await ctx.ui.custom<void>(
		(tui, theme, keybindings, done) => {
			let scrollTop = 0;
			let follow = opts?.follow ?? (Boolean(live) && sourceMeta.status === "running");
			let thinkingMode: ThinkingMode = "full";
			let lastViewport = 12;
			let closed = false;
			let unsubscribe: (() => void) | undefined;
			const close = () => {
				if (closed) return;
				closed = true;
				unsubscribe?.();
				done(undefined);
			};
			unsubscribe = subscribe?.(() => tui.requestRender());
			const scrollBy = (delta: number) => {
				follow = false;
				scrollTop = Math.max(0, scrollTop + delta);
				tui.requestRender();
			};
			return {
				render(width: number): string[] {
					const safeWidth = Math.max(20, width);
					const header: string[] = [];
					header.push(theme.fg("accent", theme.bold(`Subagents · ${sourceMeta.agent} · ${sourceMeta.runId}`)));
					const running = sourceMeta.status === "running";
					const statusLine =
						`${theme.fg(statusColor(sourceMeta.status), formatRunStatus(sourceMeta.status))}${running ? " ●" : ""}` +
						` · ${formatElapsed(runElapsedMs(sourceMeta))}` +
						`${sourceMeta.timeoutMs > 0 ? ` / ${formatDuration(sourceMeta.timeoutMs)}` : " / no limit"}` +
						`${sourceMeta.model ? ` · ${sourceMeta.model}` : ""}` +
						`${sourceMeta.thinking ? ` · thinking: ${sourceMeta.thinking}` : ""}`;
					for (const line of wrapTextWithAnsi(statusLine, safeWidth)) {
						header.push(truncateToWidth(line, safeWidth));
					}
					header.push(truncateToWidth(theme.fg("mdHeading", `[${formatRunSummary(sourceMeta)}]`), safeWidth));
					const taskText = sourceMeta.task.replace(/\s+/g, " ").trim();
					const taskLines = wrapTextWithAnsi(`Task: ${taskText}`, Math.max(10, safeWidth - 2));
					const shownTask = taskLines.slice(0, 2);
					if (taskLines.length > 2 && shownTask.length > 0) {
						shownTask[shownTask.length - 1] = `${shownTask[shownTask.length - 1]!.slice(0, Math.max(0, safeWidth - 5))} …`;
					}
					for (const line of shownTask) header.push(theme.fg("muted", line));
					if (sourceMeta.error) {
						const errLines = wrapTextWithAnsi(`error: ${sourceMeta.error}`, Math.max(10, safeWidth - 2)).slice(0, 2);
						for (const line of errLines) header.push(theme.fg("error", truncateToWidth(line, safeWidth)));
					}
					header.push(theme.fg("dim", "─".repeat(safeWidth)));

					const blocks = buildTranscriptBlocks(getEntries(), Math.max(10, safeWidth - 2), theme, thinkingMode);
					const body: string[] = [];
					blocks.forEach((block, idx) => {
						if (idx > 0) body.push("");
						for (const line of block) body.push(line);
					});

					const footer: string[] = [];
					footer.push(theme.fg("dim", "─".repeat(safeWidth)));
					footer.push(theme.fg("dim", truncateToWidth(`log: ${sourceMeta.transcriptPath}`, safeWidth)));

					const maxTotal = Math.max(8, Math.floor(tui.terminal.rows * 0.94));
					const viewportHeight = Math.max(3, maxTotal - header.length - footer.length - 1);
					lastViewport = viewportHeight;
					const maxScroll = Math.max(0, body.length - viewportHeight);
					if (follow) scrollTop = maxScroll;
					scrollTop = Math.max(0, Math.min(scrollTop, maxScroll));
					const endLine = Math.min(body.length, scrollTop + viewportHeight);
					const range = body.length > 0 ? `lines ${scrollTop + 1}-${endLine}/${body.length}` : "empty";
					const help1 = "↑/↓ PgUp/PgDn scroll · g/G top/end · q/esc close";
					const help2 = `t thinking: ${thinkingMode} · f follow: ${follow ? "on" : "off"} · ${range}`;
					footer.push(theme.fg("dim", truncateToWidth(help1, safeWidth)));
					footer.push(theme.fg("dim", truncateToWidth(help2, safeWidth)));

					const out: string[] = [...header];
					for (let i = 0; i < viewportHeight; i++) out.push(body[scrollTop + i] ?? "");
					out.push(...footer);
					return out.map((line) => truncateToWidth(line, safeWidth));
				},
				handleInput(data: string): void {
					if (matchesKey(data, "escape") || data === "q" || keybindings.matches(data, "tui.select.cancel")) {
						close();
						return;
					}
					if (matchesKey(data, "up") || data === "k") {
						scrollBy(-1);
						return;
					}
					if (matchesKey(data, "down") || data === "j") {
						scrollBy(1);
						return;
					}
					if (matchesKey(data, "pageUp")) {
						scrollBy(-Math.max(1, lastViewport - 1));
						return;
					}
					if (matchesKey(data, "pageDown") || data === " ") {
						scrollBy(Math.max(1, lastViewport - 1));
						return;
					}
					if (matchesKey(data, "home") || data === "g") {
						follow = false;
						scrollTop = 0;
						tui.requestRender();
						return;
					}
					if (matchesKey(data, "end") || data === "G") {
						scrollTop = Number.MAX_SAFE_INTEGER;
						follow = Boolean(live) && sourceMeta.status === "running";
						tui.requestRender();
						return;
					}
					if (data === "t") {
						thinkingMode = thinkingMode === "full" ? "collapsed" : thinkingMode === "collapsed" ? "hidden" : "full";
						tui.requestRender();
						return;
					}
					if (data === "f") {
						follow = !follow;
						if (follow) scrollTop = Number.MAX_SAFE_INTEGER;
						tui.requestRender();
					}
				},
				invalidate() {},
			};
		},
		{ overlay: true, overlayOptions: { anchor: "center", width: "94%", maxHeight: "96%", margin: 1 } },
	);
}

interface RunAgentOptions {
	cwd: string;
	parentModel: string | undefined;
	parentThinkingLevel: ThinkingLevel | undefined;
	signal: AbortSignal | undefined;
	runId: string;
	sessionKey: string;
	sessionId?: string;
	sessionFile?: string;
	toolCallId?: string;
	onProgress?: (progress: SubagentProgress) => void;
}

async function runAgent(
	agent: AgentConfig,
	task: string,
	opts: RunAgentOptions,
): Promise<{
	output: string;
	stats: SubagentStats;
	elapsedMs: number;
	usage: Usage;
	runId: string;
	transcriptPath: string;
}> {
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

	const sessionDir = path.join(RUNS_ROOT, opts.sessionKey);
	const runDir = path.join(sessionDir, opts.runId);
	const transcriptPath = path.join(runDir, "transcript.jsonl");
	const meta: SubagentRunMeta = {
		runId: opts.runId,
		sessionKey: opts.sessionKey,
		sessionId: opts.sessionId,
		sessionFile: opts.sessionFile,
		parentPid: process.pid,
		agent: agent.name,
		source: agent.source,
		task,
		cwd: opts.cwd,
		toolCallId: opts.toolCallId,
		startedAt,
		status: "running",
		timeoutMs: agent.timeoutMs,
		model: agent.model ?? opts.parentModel,
		thinking: thinkingLevel,
		stats: { ...stats },
		transcriptPath,
	};
	try {
		fs.mkdirSync(runDir, { recursive: true, mode: 0o700 });
		fs.writeFileSync(transcriptPath, "", { encoding: "utf-8", mode: 0o600 });
		writeSessionInfo(sessionDir, opts.sessionKey, { sessionId: opts.sessionId, sessionFile: opts.sessionFile });
	} catch {
		/* persistence is best-effort */
	}
	const entries: RunEntry[] = [];
	const live: LiveRun = { meta, entries, listeners: new Set() };
	activeRuns.set(opts.runId, live);
	writeMetaFile(meta);

	// In-progress assistant message buffers (wire deltas are delta-only).
	let currentAssistant: Extract<RunEntry, { kind: "assistant" }> | undefined;
	let currentBlocks = new Map<number, { type: "text" | "thinking"; text: string }>();
	const recomputeAssistant = () => {
		if (!currentAssistant) return;
		let text = "";
		let thinking = "";
		for (const [, block] of [...currentBlocks.entries()].sort((a, b) => a[0] - b[0])) {
			if (block.type === "text") text += block.text;
			else thinking += block.text;
		}
		currentAssistant.text = text;
		currentAssistant.thinking = thinking;
	};

	const emitProgress = () => {
		meta.stats = { ...stats };
		if (stats.model) meta.model = stats.model;
		if (stats.thinking) meta.thinking = stats.thinking;
		notifyLive(live);
		opts.onProgress?.({
			status: liveStatus,
			elapsedMs: Date.now() - startedAt,
			stepStartedAt,
			lastTool,
			toolCalls: stats.toolCalls,
			lastText,
			stats: { ...stats },
			runId: opts.runId,
			liveTail: buildLiveTail(entries),
		});
	};

	const finishMeta = (status: RunStatus, error?: string, code?: number) => {
		if (meta.status !== "running") return;
		meta.status = status;
		meta.endedAt = Date.now();
		if (error) meta.error = error;
		if (code !== undefined) meta.exitCode = code;
		meta.stats = { ...stats };
		if (stats.model) meta.model = stats.model;
		if (stats.thinking) meta.thinking = stats.thinking;
		meta.output = lastText;
		if (stderr.trim()) {
			try {
				fs.writeFileSync(path.join(runDir, "stderr.log"), stderr, { encoding: "utf-8", mode: 0o600 });
			} catch {
				/* ignore */
			}
		}
		writeMetaFile(meta);
		notifyLive(live);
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
					currentBlocks = new Map();
					currentAssistant = {
						kind: "assistant",
						ts: Date.now(),
						text: "",
						thinking: "",
						streaming: true,
					};
					entries.push(currentAssistant);
					notifyLive(live);
					emitProgress();
				}
				break;
			case "message_update": {
				const ev = event.assistantMessageEvent;
				if (!ev) break;
				if (!currentAssistant) {
					currentAssistant = {
						kind: "assistant",
						ts: Date.now(),
						text: "",
						thinking: "",
						streaming: true,
					};
					entries.push(currentAssistant);
					currentBlocks = new Map();
				}
				const index = typeof ev.contentIndex === "number" ? ev.contentIndex : 0;
				if (
					(ev.type === "text_delta" || ev.type === "text_start") &&
					typeof ev.delta === "string"
				) {
					const prev = currentBlocks.get(index);
					currentBlocks.set(index, {
						type: "text",
						text: (prev?.type === "text" ? prev.text : "") + ev.delta,
					});
					recomputeAssistant();
					notifyLive(live);
				} else if (
					(ev.type === "thinking_delta" || ev.type === "thinking_start") &&
					typeof ev.delta === "string"
				) {
					const prev = currentBlocks.get(index);
					currentBlocks.set(index, {
						type: "thinking",
						text: (prev?.type === "thinking" ? prev.text : "") + ev.delta,
					});
					recomputeAssistant();
					notifyLive(live);
				} else if (ev.type === "text_end" && typeof ev.content === "string") {
					currentBlocks.set(index, { type: "text", text: ev.content });
					recomputeAssistant();
					notifyLive(live);
				} else if (ev.type === "thinking_end" && typeof ev.content === "string") {
					currentBlocks.set(index, { type: "thinking", text: ev.content });
					recomputeAssistant();
					notifyLive(live);
				}
				break;
			}
			case "tool_execution_start":
				if (typeof event.toolName === "string") {
					liveStatus = "working";
					lastTool = event.toolName;
					stats.toolCalls++;
					stepStartedAt = Date.now();
					const toolId = String(event.toolCallId ?? `tool-${Date.now()}-${stats.toolCalls}`);
					const argsSummary = summarizeArgs(event.args);
					entries.push({
						kind: "tool",
						ts: Date.now(),
						id: toolId,
						name: event.toolName,
						args: argsSummary,
						status: "running",
					});
					appendTranscript(live, {
						type: "tool_start",
						ts: Date.now(),
						id: toolId,
						name: event.toolName,
						args: argsSummary,
					});
					notifyLive(live);
					emitProgress();
				}
				break;
			case "tool_execution_update":
				// Partial tool output is not needed for the summary transcript.
				break;
			case "tool_execution_end": {
				// Model resumes generating after the tool completes.
				liveStatus = "thinking";
				stepStartedAt = Date.now();
				const toolId = String(event.toolCallId ?? "");
				const ok = !event.isError;
				let durationMs =
					typeof event.durationMs === "number" ? event.durationMs : undefined;
				const summary = summarizeToolResult(event.result, !ok);
				let target: Extract<RunEntry, { kind: "tool" }> | undefined;
				for (let i = entries.length - 1; i >= 0; i--) {
					const candidate = entries[i]!;
					if (candidate.kind === "tool" && (!toolId || candidate.id === toolId)) {
						target = candidate;
						break;
					}
				}
				const name = typeof event.toolName === "string" ? event.toolName : target?.name ?? "tool";
				if (target) {
					if (durationMs === undefined) durationMs = Math.max(0, Date.now() - target.ts);
					target.status = ok ? "ok" : "error";
					target.durationMs = durationMs;
					target.summary = summary;
				} else {
					target = {
						kind: "tool",
						ts: Date.now(),
						id: toolId || `tool-${Date.now()}`,
						name,
						args: "",
						status: ok ? "ok" : "error",
						durationMs,
						summary,
					};
					entries.push(target);
				}
				appendTranscript(live, {
					type: "tool_end",
					ts: Date.now(),
					id: target.id,
					name,
					ok,
					durationMs,
					summary,
				});
				notifyLive(live);
				emitProgress();
				break;
			}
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
					let text = "";
					let thinking = "";
					for (const part of msg.content ?? []) {
						if (part?.type === "text" && typeof part.text === "string") text += part.text;
						else if (part?.type === "thinking" && typeof part.thinking === "string") thinking += part.thinking;
					}
					const errorMessage =
						typeof msg.errorMessage === "string" && msg.errorMessage ? msg.errorMessage : undefined;
					const hasContent = Boolean(text || thinking || errorMessage);
					if (currentAssistant) {
						currentAssistant.text = text;
						currentAssistant.thinking = thinking;
						currentAssistant.error = errorMessage;
						currentAssistant.streaming = false;
						if (!hasContent) {
							const idx = entries.indexOf(currentAssistant);
							if (idx >= 0) entries.splice(idx, 1);
						}
					} else if (hasContent) {
						entries.push({
							kind: "assistant",
							ts: Date.now(),
							text,
							thinking,
							error: errorMessage,
						});
					}
					currentAssistant = undefined;
					currentBlocks = new Map();
					if (hasContent) {
						appendTranscript(live, {
							type: "assistant",
							ts: Date.now(),
							...(text ? { text } : {}),
							...(thinking ? { thinking } : {}),
							...(errorMessage ? { error: errorMessage } : {}),
						});
					}
					if (text) lastText = text;
					notifyLive(live);
					emitProgress();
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
				env: { ...process.env, PI_SUBAGENT_CHILD: "1" },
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
			proc.on("error", (err) => {
				stderr += err.message;
				resolve(1);
			});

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
			const message = `Subagent "${agent.name}" timed out after ${formatDuration(agent.timeoutMs)}`;
			finishMeta("timeout", message, exitCode);
			throw new Error(message);
		}
		if (wasAborted) {
			finishMeta("aborted", "Subagent aborted", exitCode);
			throw new Error("Subagent aborted");
		}
		if (exitCode !== 0) {
			const message = stderr.trim().slice(-4000) || `subagent process exited with code ${exitCode}`;
			finishMeta("error", message, exitCode);
			throw new Error(message);
		}
		finishMeta("ok", undefined, exitCode);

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
			runId: opts.runId,
			transcriptPath,
		};
	} catch (err) {
		if (meta.status === "running") {
			finishMeta("error", err instanceof Error ? err.message : String(err));
		}
		throw err;
	} finally {
		if (progressTimer) clearInterval(progressTimer);
		if (timeoutTimer) clearTimeout(timeoutTimer);
		activeRuns.delete(opts.runId);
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

export default function (pi: ExtensionAPI) {
	scaffoldDefaultAgents();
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

		async execute(toolCallId, params, signal, onUpdate, ctx) {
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

			const runId = makeRunId(agent.name);
			const sessionKey = getSessionKey(ctx);
			const sessionInfo = getSessionInfo(ctx);
			const transcriptPath = path.join(RUNS_ROOT, sessionKey, runId, "transcript.jsonl");
			pruneOtherSessions(sessionKey);

			const startedAt = Date.now();
			const contextTotal = resolveContextTotal(resolved, ctx);
			const result = await runAgent(resolved, params.task, {
				cwd: ctx.cwd,
				parentModel: ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : undefined,
				parentThinkingLevel: ctx.thinkingLevel,
				signal,
				runId,
				sessionKey,
				sessionId: sessionInfo.sessionId,
				sessionFile: sessionInfo.sessionFile,
				toolCallId,
				onProgress: (progress) => {
					const stepElapsed = formatElapsed(Date.now() - progress.stepStartedAt);
					const text = `${agent.name} · ${statusLabel(progress.status)} [${stepElapsed}]${progress.lastTool ? `\nLast tool: ${progress.lastTool}` : ""}`;
					onUpdate?.({
						content: [{ type: "text", text }],
						details: {
							agent: agent.name,
							source: agent.source,
							task: params.task,
							runId,
							transcriptPath,
							streaming: true,
							status: progress.status,
							startedAt,
							stepStartedAt: progress.stepStartedAt,
							lastTool: progress.lastTool,
							toolCalls: progress.toolCalls,
							lastText: progress.lastText,
							liveTail: progress.liveTail,
							stats: progress.stats,
							timeoutMs: resolved.timeoutMs,
							contextTotal,
						} satisfies SubagentDetails,
					});
				},
			}).catch((err) => {
				const message = err instanceof Error ? err.message : String(err);
				throw new Error(`${message}\n[run ${runId}]`);
			});

			const timeBudget = resolved.timeoutMs > 0 ? formatDuration(resolved.timeoutMs) : "no limit";
			const elapsed = formatElapsed(Date.now() - startedAt);
			const ctxLabel = result.stats.contextUsed
				? `ctx ${formatTokens(result.stats.contextUsed)}${contextTotal ? `/${formatTokens(contextTotal)}` : ""}`
				: "";
			const footer = `[${agent.name} · ${formatStats(result.stats)} · ${elapsed} / ${timeBudget}${ctxLabel ? ` · ${ctxLabel}` : ""} · run ${result.runId}]`;
			const text = result.output
				? `${result.output}\n\n${footer}`
				: `(subagent produced no output)\n\n${footer}`;

			return {
				content: [{ type: "text", text }],
				details: {
					agent: agent.name,
					source: agent.source,
					task: params.task,
					runId: result.runId,
					transcriptPath: result.transcriptPath,
					stats: result.stats,
					footer,
					timeoutMs: resolved.timeoutMs,
					contextTotal,
				} satisfies SubagentDetails,
				usage: result.usage,
			} satisfies AgentToolResult<SubagentDetails>;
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
				if (expanded) {
					if (details.liveTail) {
						text += `\n${theme.fg("dim", "── recent activity ──")}\n${theme.fg("toolOutput", details.liveTail)}`;
					}
				} else if (details.lastText) {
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
					const run = details.runId ? ` · run ${details.runId}` : "";
					text += `\n${theme.fg("mdHeading", `[${details.agent} · ${formatStats(details.stats)}${budget}${ctx}${run}]`)}`;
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
		handler: async (_args, ctx) => {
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

	pi.registerCommand("subagents", {
		description: "Inspect subagent runs: list | show [runId|last] | live [runId] | clear",
		handler: async (args, ctx) => {
			const sessionKey = getSessionKey(ctx);
			const tokens = args.trim().split(/\s+/).filter(Boolean);
			const sub = (tokens[0] ?? "list").toLowerCase();
			const ref = tokens.slice(1).join(" ").trim() || undefined;

			const openRun = async (meta: SubagentRunMeta, follow = false) => {
				await showRunViewer(ctx, meta, { follow });
			};

			if (sub === "list" || sub === "ls") {
				pruneOtherSessions(sessionKey);
				const runs = getAllRuns(sessionKey);
				if (runs.length === 0) {
					ctx.ui.notify("No subagent runs in this session yet.", "info");
					return;
				}
				if (!ctx.hasUI) {
					ctx.ui.notify(runs.map((r) => runListLabel(r)).join("\n"), "info");
					return;
				}
				const labels = runs.map((r) => runListLabel(r));
				const choice = await ctx.ui.select("Subagent runs in this session:", labels);
				if (!choice) return;
				const idx = labels.indexOf(choice);
				if (idx >= 0) await openRun(runs[idx]!);
				return;
			}

			if (sub === "show") {
				const meta = resolveRun(sessionKey, ref);
				if (!meta) {
					ctx.ui.notify(
						ref
							? `No subagent run matching "${ref}" in this session.`
							: "No subagent runs in this session yet.",
						"info",
					);
					return;
				}
				await openRun(meta);
				return;
			}

			if (sub === "live") {
				const active = [...activeRuns.values()].filter((l) => l.meta.sessionKey === sessionKey);
				let target: LiveRun | undefined;
				if (ref) {
					const wanted = ref.toLowerCase();
					target =
						active.find((l) => l.meta.runId === ref) ??
						active.find((l) => l.meta.runId.toLowerCase().startsWith(wanted)) ??
						active.find((l) => l.meta.agent.toLowerCase() === wanted);
				} else if (active.length === 1) {
					target = active[0];
				} else if (active.length > 1 && ctx.hasUI) {
					const labels = active.map(
						(l) => `${l.meta.agent} · ${formatClock(l.meta.startedAt)} · ${l.meta.runId}`,
					);
					const choice = await ctx.ui.select("Active subagent runs:", labels);
					if (choice) target = active[labels.indexOf(choice)];
				}
				if (!target) {
					const msg =
						active.length === 0
							? "No subagent run is currently active in this session."
							: `No active run matches "${ref ?? ""}". Active: ${active.map((l) => l.meta.runId).join(", ")}`;
					ctx.ui.notify(msg, "info");
					return;
				}
				await openRun(target.meta, true);
				return;
			}

			if (sub === "clear" || sub === "prune") {
				const removed = deleteFinishedRuns(sessionKey);
				ctx.ui.notify(
					removed > 0
						? `Removed ${removed} finished subagent run log${removed === 1 ? "" : "s"}.`
						: "No finished subagent logs to remove.",
					"info",
				);
				return;
			}

			ctx.ui.notify("Usage: /subagents [list | show [runId|last] | live [runId] | clear]", "info");
		},
	});
}
