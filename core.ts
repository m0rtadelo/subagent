/**
 * Pure helpers of the subagent extension, extracted from index.ts so they can
 * be unit-tested without pi's runtime (no pi-package imports except types).
 *
 * Conventions:
 * - Filesystem helpers take their root directory as a parameter instead of
 *   reading the global RUNS_ROOT, so tests can point them at temp dirs.
 * - `loadAgentsFromDir` receives the frontmatter parser as a dependency;
 *   index.ts injects pi's `parseFrontmatter`, tests inject a stub.
 */

import * as fs from "node:fs";
import * as path from "node:path";
import { randomBytes } from "node:crypto";
import type { ThinkingLevel } from "@earendil-works/pi-agent-core";

// ---------------------------------------------------------------------------
// Agent definitions
// ---------------------------------------------------------------------------

/** Resolved configuration of one subagent definition. */
export interface AgentConfig {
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

/** Raw frontmatter fields accepted in an agent markdown file. */
export type AgentFrontmatter = {
	name?: unknown;
	description?: unknown;
	tools?: unknown;
	model?: unknown;
	thinking?: unknown;
	timeout?: unknown;
};

/** Minimal shape of a frontmatter parser; pi's `parseFrontmatter` satisfies it. */
export type FrontmatterParser = (content: string) => { frontmatter: any; body: string };

/** Valid thinking levels, in pi's order. */
export const THINKING_LEVELS: readonly ThinkingLevel[] = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];

/** Default wall-clock limit for agents without an explicit `timeout`. */
export const DEFAULT_SUBAGENT_TIMEOUT_MS = 30 * 60 * 1000;

/**
 * Accepts a valid thinking level string; returns undefined otherwise.
 *
 * @param value Raw frontmatter/tool-call value.
 * @returns The normalized level, or undefined when not a valid level.
 */
export function parseThinkingLevel(value: unknown): ThinkingLevel | undefined {
	if (typeof value !== "string") return undefined;
	const normalized = value.trim().toLowerCase();
	return (THINKING_LEVELS as readonly string[]).includes(normalized)
		? (normalized as ThinkingLevel)
		: undefined;
}

/**
 * Accepts `timeout: 30m`, `timeout: 90s`, `timeout: 1h30m`, raw seconds (`1800`),
 * or `timeout: off`/`0` to disable. Returns milliseconds (0 = no timeout).
 * Invalid values return undefined so the caller applies the default.
 *
 * @param value Raw frontmatter/tool-call value (string or number).
 * @returns Timeout in ms, 0 for disabled, or undefined when invalid.
 */
export function parseTimeoutMs(value: unknown): number | undefined {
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

/**
 * Accepts `tools: read, bash` (string) or `tools: [read, bash]` (array).
 *
 * @param value Raw frontmatter/tool-call value.
 * @returns Trimmed non-empty tool names, or undefined when empty/invalid.
 */
export function parseToolList(value: unknown): string[] | undefined {
	const raw = Array.isArray(value) ? value : typeof value === "string" ? value.split(",") : [];
	const tools = raw
		.filter((t): t is string => typeof t === "string")
		.map((t) => t.trim())
		.filter(Boolean);
	return tools.length > 0 ? tools : undefined;
}

/**
 * Load agent definitions from a directory of markdown files with YAML
 * frontmatter. Files without a `name` are skipped; missing directories yield
 * an empty list.
 *
 * @param dir Directory to scan (not recursive).
 * @param source Whether the agents are user-level or project-level.
 * @param parseFrontmatter Parser injected by the caller (pi's parseFrontmatter in production).
 * @returns Agent configs, in directory order.
 */
export function loadAgentsFromDir(
	dir: string,
	source: AgentConfig["source"],
	parseFrontmatter: FrontmatterParser,
): AgentConfig[] {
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

		const { frontmatter, body } = parseFrontmatter(content);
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

/** Per-run overrides accepted by the subagent tool (all optional). */
export type SubagentToolOverrides = {
	model?: string;
	thinking?: string;
	tools?: string;
	timeout?: string;
};

/**
 * Resolve the effective agent config for one run: a trimmed tool-call value
 * wins over the frontmatter value; an omitted (or invalid) override falls back
 * to the frontmatter, and then to whatever the frontmatter already resolved.
 *
 * @param agent Agent definition loaded from its .md file.
 * @param params Overrides from the tool call.
 * @returns A new AgentConfig with the effective values applied.
 */
export function resolveAgentOverrides(agent: AgentConfig, params: SubagentToolOverrides): AgentConfig {
	const effectiveModel = params.model?.trim() || agent.model;
	const effectiveThinking =
		params.thinking?.trim() ? (parseThinkingLevel(params.thinking) ?? agent.thinking) : agent.thinking;
	const effectiveTools =
		params.tools?.trim() ? (parseToolList(params.tools) ?? agent.tools) : agent.tools;
	const effectiveTimeout =
		params.timeout?.trim() ? (parseTimeoutMs(params.timeout) ?? agent.timeoutMs) : agent.timeoutMs;
	return {
		...agent,
		model: effectiveModel,
		thinking: effectiveThinking,
		tools: effectiveTools,
		timeoutMs: effectiveTimeout,
	};
}

// ---------------------------------------------------------------------------
// Stats and formatting
// ---------------------------------------------------------------------------

/** Accumulated usage of one subagent run. */
export interface SubagentStats {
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

/** @returns A zeroed stats accumulator. */
export function emptyStats(): SubagentStats {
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

/**
 * Human-readable token count: `950`, `12.5k`, `1.2M`.
 *
 * @param count Token count.
 * @returns Compact string representation.
 */
export function formatTokens(count: number): string {
	if (count < 1000) return String(count);
	if (count < 1_000_000) return `${(count / 1000).toFixed(1).replace(/\.0$/, "")}k`;
	return `${(count / 1_000_000).toFixed(1)}M`;
}

/**
 * Compact duration: `90s`, `30m`, `1h 30m` (hours and minutes only).
 *
 * @param ms Duration in milliseconds.
 * @returns Compact string representation.
 */
export function formatDuration(ms: number): string {
	const totalSecs = Math.max(0, Math.round(ms / 1000));
	const h = Math.floor(totalSecs / 3600);
	const m = Math.floor((totalSecs % 3600) / 60);
	const s = totalSecs % 60;
	if (h > 0) return m > 0 ? `${h}h ${m}m` : `${h}h`;
	if (m > 0) return s > 0 ? `${m}m ${s}s` : `${m}m`;
	return `${s}s`;
}

/**
 * Elapsed-time label for live status: `45s`, `3m 12s`, `1h 04m`.
 *
 * @param ms Elapsed milliseconds.
 * @returns Compact string representation.
 */
export function formatElapsed(ms: number): string {
	const s = Math.max(0, Math.floor(ms / 1000));
	const h = Math.floor(s / 3600);
	const m = Math.floor((s % 3600) / 60);
	const rem = s % 60;
	if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m`;
	if (m > 0) return rem > 0 ? `${m}m ${rem}s` : `${m}m`;
	return `${rem}s`;
}

/**
 * One-line run stats for tool-card footers: turns, tools, tokens, cost, model, thinking.
 *
 * @param stats Accumulated run stats.
 * @returns ` · `-joined label; zero values are omitted.
 */
export function formatStats(stats: SubagentStats): string {
	const parts = [`${stats.turns} turn${stats.turns === 1 ? "" : "s"}`];
	if (stats.toolCalls > 0) parts.push(`${stats.toolCalls} tool${stats.toolCalls === 1 ? "" : "s"}`);
	if (stats.input) parts.push(`in ${formatTokens(stats.input)}`);
	if (stats.output) parts.push(`out ${formatTokens(stats.output)}`);
	if (stats.cost > 0) parts.push(`$${stats.cost.toFixed(4)}`);
	if (stats.model) parts.push(stats.model);
	if (stats.thinking) parts.push(`thinking: ${stats.thinking}`);
	return parts.join(" · ");
}

// ---------------------------------------------------------------------------
// Transcript summaries
// ---------------------------------------------------------------------------

/**
 * One-line summary of tool arguments for the transcript: whitespace collapsed,
 * truncated to 240 chars with an ellipsis.
 *
 * @param args Tool arguments (any shape; stringified).
 * @returns Compact single-line summary.
 */
export function summarizeArgs(args: unknown): string {
	let text: string;
	try {
		text = typeof args === "string" ? args : JSON.stringify(args ?? {});
	} catch {
		text = String(args);
	}
	text = text.replace(/\s+/g, " ").trim();
	return text.length > 240 ? `${text.slice(0, 239)}…` : text;
}

/**
 * One-line summary of a failed tool result (errors only; successes return "").
 * Extracts text content, collapses whitespace, truncates to 300 chars.
 *
 * @param result Tool result object.
 * @param isError Whether the tool call failed.
 * @returns Summary, "error" when empty, or "" for successful calls.
 */
export function summarizeToolResult(result: unknown, isError: boolean): string {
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

// ---------------------------------------------------------------------------
// Run ids, session keys and run selection
// ---------------------------------------------------------------------------

/**
 * Filesystem-safe directory key for a session id: keeps `[A-Za-z0-9._-]`,
 * truncates to 120 chars, falls back to "session" when empty.
 *
 * @param raw Raw session id or file path.
 * @returns Safe directory name.
 */
export function safeSessionKey(raw: string): string {
	return raw.replace(/[^A-Za-z0-9._-]/g, "_").slice(0, 120) || "session";
}

/**
 * Generate a run id: `YYYYMMDD-HHMMSS-<agent>-<6 hex chars>` (local time).
 *
 * @param agentName Agent name (sanitized to `[A-Za-z0-9_-]`, max 24 chars).
 * @returns Unique run id.
 */
export function makeRunId(agentName: string): string {
	const now = new Date();
	const pad = (n: number) => String(n).padStart(2, "0");
	const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`;
	const safeAgent = agentName.replace(/[^A-Za-z0-9_-]/g, "_").slice(0, 24) || "agent";
	return `${stamp}-${safeAgent}-${randomBytes(3).toString("hex")}`;
}

/**
 * Wall-clock duration of a run (startedAt → endedAt, or now while running).
 *
 * @param meta Run metadata.
 * @returns Elapsed milliseconds, never negative.
 */
export function runElapsedMs(meta: SubagentRunMeta): number {
	return Math.max(0, (meta.endedAt ?? Date.now()) - meta.startedAt);
}

/**
 * Select one run from a newest-first list by reference: empty/`last` returns
 * the first; otherwise exact id, then unique prefix, then substring match.
 *
 * @param runs Runs sorted newest first.
 * @param ref User-supplied reference (id, prefix, substring, or "last").
 * @returns The matching run, or undefined.
 */
export function pickRun(runs: SubagentRunMeta[], ref: string | undefined): SubagentRunMeta | undefined {
	const wanted = (ref ?? "").trim();
	if (!wanted || wanted.toLowerCase() === "last") return runs[0];
	const exact = runs.find((r) => r.runId === wanted);
	if (exact) return exact;
	const prefixed = runs.filter((r) => r.runId.startsWith(wanted));
	if (prefixed.length > 0) return prefixed[0];
	return runs.find((r) => r.runId.includes(wanted));
}

// ---------------------------------------------------------------------------
// Run persistence (filesystem; roots injected for testability)
// ---------------------------------------------------------------------------

/** Lifecycle status of a persisted run. */
export type RunStatus = "running" | "ok" | "error" | "timeout" | "aborted" | "interrupted";

/** Metadata persisted in `<runDir>/meta.json` for every run. */
export interface SubagentRunMeta {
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

/** In-memory transcript entry (assistant message or tool call). */
export type RunEntry =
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

/** One JSONL record appended to `transcript.jsonl`. */
export type TranscriptRecord =
	| { type: "assistant"; ts: number; text?: string; thinking?: string; error?: string }
	| { type: "tool_start"; ts: number; id: string; name: string; args: string }
	| { type: "tool_end"; ts: number; id: string; name: string; ok: boolean; durationMs?: number; summary?: string };

/**
 * Parse a transcript.jsonl file into in-memory entries, pairing tool_end
 * records with their tool_start by id. Malformed lines are skipped.
 *
 * @param transcriptPath Path to the JSONL transcript.
 * @returns Entries in file order; empty when the file is missing.
 */
export function parseTranscript(transcriptPath: string): RunEntry[] {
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

/**
 * Read persisted run metadata for one session. Runs left in "running" state
 * that are not live (per `isLive`) are reported as "interrupted".
 *
 * @param runsRoot Root directory holding `<sessionKey>/<runId>/meta.json`.
 * @param sessionKey Session directory name.
 * @param isLive Predicate telling which run ids are currently executing.
 * @returns Run metas in directory order; empty when the session is missing.
 */
export function loadRunsFromDisk(
	runsRoot: string,
	sessionKey: string,
	isLive: (runId: string) => boolean = () => false,
): SubagentRunMeta[] {
	const sessionDir = path.join(runsRoot, sessionKey);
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
			if (meta.status === "running" && !isLive(meta.runId)) meta.status = "interrupted";
			runs.push(meta);
		} catch {
			/* ignore incomplete runs */
		}
	}
	return runs;
}

/**
 * Delete run directories of one session, skipping runs that are still live.
 *
 * @param runsRoot Root directory holding `<sessionKey>/<runId>/` dirs.
 * @param sessionKey Session directory name.
 * @param isLive Predicate telling which run ids must be kept.
 * @returns Number of run directories removed.
 */
export function deleteFinishedRuns(
	runsRoot: string,
	sessionKey: string,
	isLive: (runId: string) => boolean = () => false,
): number {
	const sessionDir = path.join(runsRoot, sessionKey);
	let entries: fs.Dirent[];
	try {
		entries = fs.readdirSync(sessionDir, { withFileTypes: true });
	} catch {
		return 0;
	}
	let removed = 0;
	for (const entry of entries) {
		if (!entry.isDirectory()) continue;
		if (isLive(entry.name)) continue;
		try {
			fs.rmSync(path.join(sessionDir, entry.name), { recursive: true, force: true });
			removed++;
		} catch {
			/* ignore */
		}
	}
	return removed;
}

/**
 * Whether a process id exists (signal-0 probe); EPERM counts as alive.
 *
 * @param pid Process id.
 * @returns True when the pid exists and is signallable.
 */
export function isPidAlive(pid: number): boolean {
	if (!Number.isInteger(pid) || pid <= 0) return false;
	try {
		process.kill(pid, 0);
		return true;
	} catch (err: any) {
		return err?.code === "EPERM";
	}
}

/**
 * Terminate a child process gracefully: send SIGTERM, then escalate to SIGKILL
 * after `graceMs` if `isAlive` still reports the process running (e.g. it traps
 * or ignores SIGTERM).
 *
 * Do not use `child.killed` as the liveness signal: it flips to true as soon as
 * the SIGTERM request is accepted, not when the process actually exits, so a
 * child that ignores SIGTERM would never be escalated to SIGKILL (issue #1).
 *
 * @param sendKill Sends a signal to the process, e.g. `(s) => child.kill(s)`.
 * @param isAlive Liveness probe; must return false once the process has exited.
 * @param graceMs Delay before escalating to SIGKILL (default 5000).
 */
export function terminateWithEscalation(
	sendKill: (signal: "SIGTERM" | "SIGKILL") => void,
	isAlive: () => boolean,
	graceMs = 5000,
): void {
	sendKill("SIGTERM");
	setTimeout(() => {
		if (isAlive()) sendKill("SIGKILL");
	}, graceMs);
}

/**
 * Keep run logs only for the current session; prune other sessions whose
 * owner process is gone (from session.json pid, else any run meta parentPid).
 *
 * @param runsRoot Root directory holding `<sessionKey>/` dirs.
 * @param currentKey Session key to keep.
 */
export function pruneOtherSessions(runsRoot: string, currentKey: string): void {
	let entries: fs.Dirent[];
	try {
		entries = fs.readdirSync(runsRoot, { withFileTypes: true });
	} catch {
		return;
	}
	for (const entry of entries) {
		if (!entry.isDirectory() || entry.name === currentKey) continue;
		const dir = path.join(runsRoot, entry.name);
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