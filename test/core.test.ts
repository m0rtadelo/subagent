import assert from "node:assert";
import { mkdtemp, mkdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, describe, it } from "node:test";
import {
	deleteFinishedRuns,
	emptyStats,
	formatDuration,
	formatElapsed,
	formatStats,
	formatTokens,
	loadAgentsFromDir,
	loadRunsFromDisk,
	makeRunId,
	parseThinkingLevel,
	parseTimeoutMs,
	parseToolList,
	parseTranscript,
	pickRun,
	pruneOtherSessions,
	resolveAgentOverrides,
	safeSessionKey,
	summarizeArgs,
	summarizeToolResult,
	terminateWithEscalation,
	type AgentConfig,
	type FrontmatterParser,
	type SubagentRunMeta,
} from "../core";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const tempDirs: string[] = [];

after(async () => {
	await Promise.all(tempDirs.map((dir) => rm(dir, { recursive: true, force: true })));
});

async function tempDir(): Promise<string> {
	const dir = await mkdtemp(join(tmpdir(), "subagent-test-"));
	tempDirs.push(dir);
	return dir;
}

/** Minimal `key: value` frontmatter stub; production injects pi's parseFrontmatter. */
const stubParseFrontmatter: FrontmatterParser = (content) => {
	if (!content.startsWith("---")) return { frontmatter: {}, body: content };
	const end = content.indexOf("\n---", 3);
	if (end === -1) return { frontmatter: {}, body: content };
	const frontmatter: Record<string, string> = {};
	for (const line of content.slice(4, end).split("\n")) {
		const idx = line.indexOf(":");
		if (idx > 0) frontmatter[line.slice(0, idx).trim()] = line.slice(idx + 1).trim();
	}
	return { frontmatter, body: content.slice(end + 4).trim() };
};

const makeAgent = (overrides: Partial<AgentConfig> = {}): AgentConfig => ({
	name: "test",
	description: "desc",
	tools: undefined,
	model: undefined,
	thinking: undefined,
	timeoutMs: 1800000,
	systemPrompt: "prompt",
	source: "user",
	...overrides,
});

const makeMeta = (runId: string, overrides: Partial<SubagentRunMeta> = {}): SubagentRunMeta => ({
	runId,
	sessionKey: "s1",
	parentPid: process.pid,
	agent: "test",
	source: "user",
	task: "t",
	cwd: "/",
	startedAt: 1,
	status: "ok",
	timeoutMs: 0,
	stats: emptyStats(),
	transcriptPath: "",
	...overrides,
});

// ---------------------------------------------------------------------------
// Parsing helpers
// ---------------------------------------------------------------------------

describe("parseThinkingLevel", () => {
	it("accepts valid levels, case-insensitive and trimmed", () => {
		assert.equal(parseThinkingLevel("high"), "high");
		assert.equal(parseThinkingLevel(" HIGH "), "high");
		assert.equal(parseThinkingLevel("off"), "off");
		assert.equal(parseThinkingLevel("max"), "max");
	});

	it("returns undefined for invalid or non-string values", () => {
		assert.equal(parseThinkingLevel("bogus"), undefined);
		assert.equal(parseThinkingLevel(""), undefined);
		assert.equal(parseThinkingLevel(42), undefined);
		assert.equal(parseThinkingLevel(undefined), undefined);
	});
});

describe("parseTimeoutMs", () => {
	it("parses unit suffixes", () => {
		assert.equal(parseTimeoutMs("90s"), 90_000);
		assert.equal(parseTimeoutMs("30m"), 1_800_000);
		assert.equal(parseTimeoutMs("1h30m"), 5_400_000);
		assert.equal(parseTimeoutMs("1h2m3s"), 3_723_000);
		assert.equal(parseTimeoutMs("2.5m"), 150_000);
	});

	it("parses raw seconds (string and number)", () => {
		assert.equal(parseTimeoutMs("1800"), 1_800_000);
		assert.equal(parseTimeoutMs(1800), 1_800_000);
	});

	it("disables on off/none/zero", () => {
		assert.equal(parseTimeoutMs("off"), 0);
		assert.equal(parseTimeoutMs("none"), 0);
		assert.equal(parseTimeoutMs("0"), 0);
		assert.equal(parseTimeoutMs(0), 0);
	});

	it("returns undefined for invalid values", () => {
		assert.equal(parseTimeoutMs("abc"), undefined);
		assert.equal(parseTimeoutMs(""), undefined);
		assert.equal(parseTimeoutMs("5x"), undefined);
		assert.equal(parseTimeoutMs(-5), undefined);
		assert.equal(parseTimeoutMs(true), undefined);
	});
});

describe("parseToolList", () => {
	it("parses comma-separated strings and arrays", () => {
		assert.deepEqual(parseToolList("read, bash"), ["read", "bash"]);
		assert.deepEqual(parseToolList(["read", "bash"]), ["read", "bash"]);
		assert.deepEqual(parseToolList("read,,bash"), ["read", "bash"]);
	});

	it("returns undefined when empty or invalid", () => {
		assert.equal(parseToolList(""), undefined);
		assert.equal(parseToolList([]), undefined);
		assert.equal(parseToolList(42), undefined);
	});
});

// ---------------------------------------------------------------------------
// Agent loading and overrides
// ---------------------------------------------------------------------------

describe("loadAgentsFromDir", () => {
	it("returns an empty list for a missing directory", async () => {
		const dir = await tempDir();
		assert.deepEqual(loadAgentsFromDir(join(dir, "nope"), "user", stubParseFrontmatter), []);
	});

	it("skips files without a name and non-markdown files", async () => {
		const dir = await tempDir();
		await writeFile(join(dir, "noname.md"), "---\ndescription: x\n---\nbody\n");
		await writeFile(join(dir, "notes.txt"), "---\nname: ignored\n---\n");
		await writeFile(join(dir, "ok.md"), "---\nname: ok\n---\nfirst line\n");
		const agents = loadAgentsFromDir(dir, "user", stubParseFrontmatter);
		assert.deepEqual(agents.map((a) => a.name), ["ok"]);
	});

	it("applies defaults: description from first body line, 30m timeout", async () => {
		const dir = await tempDir();
		await writeFile(join(dir, "a.md"), "---\nname: a\n---\nFirst body line\nMore body\n");
		const [agent] = loadAgentsFromDir(dir, "user", stubParseFrontmatter);
		assert.equal(agent.description, "First body line");
		assert.equal(agent.timeoutMs, 1_800_000);
		assert.equal(agent.systemPrompt, "First body line\nMore body");
		assert.equal(agent.source, "user");
	});

	it("parses tools, model, thinking and explicit timeout", async () => {
		const dir = await tempDir();
		await writeFile(
			join(dir, "b.md"),
			"---\nname: b\ntools: read, bash\nthinking: high\ntimeout: 5m\n---\nbody\n",
		);
		const [agent] = loadAgentsFromDir(dir, "user", stubParseFrontmatter);
		assert.deepEqual(agent.tools, ["read", "bash"]);
		assert.equal(agent.thinking, "high");
		assert.equal(agent.timeoutMs, 300_000);
	});

	it("timeout off disables the limit", async () => {
		const dir = await tempDir();
		await writeFile(join(dir, "c.md"), "---\nname: c\ntimeout: off\n---\nbody\n");
		const [agent] = loadAgentsFromDir(dir, "user", stubParseFrontmatter);
		assert.equal(agent.timeoutMs, 0);
	});
});

describe("resolveAgentOverrides", () => {
	it("tool-call values win over frontmatter", () => {
		const agent = makeAgent({ model: "front/model", thinking: "low", timeoutMs: 60_000 });
		const resolved = resolveAgentOverrides(agent, { model: "tool/model", thinking: "high", timeout: "5m" });
		assert.equal(resolved.model, "tool/model");
		assert.equal(resolved.thinking, "high");
		assert.equal(resolved.timeoutMs, 300_000);
	});

	it("omitted fields keep the frontmatter value", () => {
		const agent = makeAgent({ model: "front/model", tools: ["read"] });
		const resolved = resolveAgentOverrides(agent, {});
		assert.equal(resolved.model, "front/model");
		assert.deepEqual(resolved.tools, ["read"]);
	});

	it("invalid overrides fall back to frontmatter", () => {
		const agent = makeAgent({ thinking: "low", timeoutMs: 60_000 });
		const resolved = resolveAgentOverrides(agent, { thinking: "bogus", timeout: "abc" });
		assert.equal(resolved.thinking, "low");
		assert.equal(resolved.timeoutMs, 60_000);
	});

	it("timeout off in a tool call disables the limit", () => {
		const resolved = resolveAgentOverrides(makeAgent(), { timeout: "off" });
		assert.equal(resolved.timeoutMs, 0);
	});
});

// ---------------------------------------------------------------------------
// Session keys, run ids and run selection
// ---------------------------------------------------------------------------

describe("safeSessionKey", () => {
	it("sanitizes unsafe characters and truncates", () => {
		assert.equal(safeSessionKey("abc/def"), "abc_def");
		assert.equal(safeSessionKey("keep._-ok"), "keep._-ok");
		assert.equal(safeSessionKey("x".repeat(200)).length, 120);
		assert.equal(safeSessionKey(""), "session");
	});
});

describe("makeRunId", () => {
	it("matches the documented format and sanitizes the agent name", () => {
		const id = makeRunId("my agent!");
		assert.match(id, /^\d{8}-\d{6}-my_agent_-[0-9a-f]{6}$/);
	});

	it("generates unique ids", () => {
		assert.notEqual(makeRunId("a"), makeRunId("a"));
	});
});

describe("pickRun", () => {
	const runs = [makeMeta("20261219-100000-a-aaa111"), makeMeta("20261219-090000-b-bbb222")];

	it("returns the newest run for empty or 'last' refs", () => {
		assert.equal(pickRun(runs, undefined)?.runId, "20261219-100000-a-aaa111");
		assert.equal(pickRun(runs, "last")?.runId, "20261219-100000-a-aaa111");
		assert.equal(pickRun(runs, "LAST")?.runId, "20261219-100000-a-aaa111");
	});

	it("matches exact id, then prefix, then substring", () => {
		assert.equal(pickRun(runs, "20261219-090000-b-bbb222")?.runId, "20261219-090000-b-bbb222");
		assert.equal(pickRun(runs, "20261219-09")?.runId, "20261219-090000-b-bbb222");
		assert.equal(pickRun(runs, "bbb")?.runId, "20261219-090000-b-bbb222");
	});

	it("returns undefined on empty list or no match", () => {
		assert.equal(pickRun([], "last"), undefined);
		assert.equal(pickRun(runs, "zzz"), undefined);
	});
});

// ---------------------------------------------------------------------------
// Summaries and formatting
// ---------------------------------------------------------------------------

describe("summarizeArgs", () => {
	it("collapses whitespace and stringifies objects", () => {
		assert.equal(summarizeArgs({ a: 1 }), '{"a":1}');
		assert.equal(summarizeArgs("a\n  b"), "a b");
	});

	it("truncates at 240 chars with an ellipsis", () => {
		const out = summarizeArgs("x".repeat(300));
		assert.equal(out.length, 240);
		assert.ok(out.endsWith("…"));
	});
});

describe("summarizeToolResult", () => {
	it("returns empty string for successful calls", () => {
		assert.equal(summarizeToolResult({ content: [{ type: "text", text: "ok" }] }, false), "");
	});

	it("summarizes error text content", () => {
		assert.equal(
			summarizeToolResult({ content: [{ type: "text", text: "boom\nthere" }] }, true),
			"boom there",
		);
	});

	it("falls back to 'error' when there is no text", () => {
		assert.equal(summarizeToolResult({}, true), "error");
		assert.equal(summarizeToolResult({ content: [] }, true), "error");
	});

	it("truncates at 300 chars", () => {
		const out = summarizeToolResult({ content: [{ type: "text", text: "e".repeat(400) }] }, true);
		assert.equal(out.length, 300);
		assert.ok(out.endsWith("…"));
	});
});

describe("formatting helpers", () => {
	it("formatElapsed renders seconds, minutes and hours", () => {
		assert.equal(formatElapsed(0), "0s");
		assert.equal(formatElapsed(45_000), "45s");
		assert.equal(formatElapsed(192_000), "3m 12s");
		assert.equal(formatElapsed(1_800_000), "30m");
		assert.equal(formatElapsed(3_840_000), "1h 04m");
	});

	it("formatDuration renders compact durations", () => {
		assert.equal(formatDuration(90_000), "1m 30s");
		assert.equal(formatDuration(1_800_000), "30m");
		assert.equal(formatDuration(3_600_000), "1h");
		assert.equal(formatDuration(5_400_000), "1h 30m");
	});

	it("formatTokens renders k and M", () => {
		assert.equal(formatTokens(950), "950");
		assert.equal(formatTokens(10_000), "10k");
		assert.equal(formatTokens(12_500), "12.5k");
		assert.equal(formatTokens(1_200_000), "1.2M");
	});

	it("formatStats joins non-zero parts", () => {
		const stats = { ...emptyStats(), turns: 2, toolCalls: 1, input: 1500, output: 800, model: "ollama/x", thinking: "high" };
		assert.equal(formatStats(stats), "2 turns · 1 tool · in 1.5k · out 800 · ollama/x · thinking: high");
		assert.equal(formatStats(emptyStats()), "0 turns");
	});
});

// ---------------------------------------------------------------------------
// Process control
// ---------------------------------------------------------------------------

describe("terminateWithEscalation", () => {
	it("sends SIGTERM, then SIGKILL while the process is still alive", async () => {
		const signals: string[] = [];
		let alive = true; // the child ignores SIGTERM and keeps running
		terminateWithEscalation((s) => { signals.push(s); }, () => alive, 20);
		assert.deepEqual(signals, ["SIGTERM"]);
		await new Promise((r) => setTimeout(r, 100));
		assert.deepEqual(signals, ["SIGTERM", "SIGKILL"]);
	});

	it("does not escalate to SIGKILL once the process has exited", async () => {
		const signals: string[] = [];
		let alive = true;
		terminateWithEscalation(
			(s) => {
				signals.push(s);
				if (s === "SIGTERM") alive = false; // the child exits on SIGTERM
			},
			() => alive,
			20,
		);
		await new Promise((r) => setTimeout(r, 100));
		assert.deepEqual(signals, ["SIGTERM"]);
	});
});

// ---------------------------------------------------------------------------
// Run persistence
// ---------------------------------------------------------------------------

describe("loadRunsFromDisk", () => {
	it("returns an empty list for a missing session", async () => {
		const dir = await tempDir();
		assert.deepEqual(loadRunsFromDisk(dir, "nope"), []);
	});

	it("loads metas, marks stale runs interrupted, skips broken ones", async () => {
		const root = await tempDir();
		const sessionDir = join(root, "s1", "r1");
		await mkdir(sessionDir, { recursive: true });
		await writeFile(join(sessionDir, "meta.json"), JSON.stringify(makeMeta("r1", { status: "running" })));
		await mkdir(join(root, "s1", "r2"), { recursive: true });
		await writeFile(join(root, "s1", "r2", "meta.json"), JSON.stringify(makeMeta("r2")));
		await mkdir(join(root, "s1", "r3"), { recursive: true });
		await writeFile(join(root, "s1", "r3", "meta.json"), "{ broken");

		const runs = loadRunsFromDisk(root, "s1");
		assert.deepEqual(runs.map((r) => r.runId).sort(), ["r1", "r2"]);
		assert.equal(runs.find((r) => r.runId === "r1")?.status, "interrupted");
		assert.equal(runs.find((r) => r.runId === "r2")?.status, "ok");
	});

	it("keeps running metas when isLive reports them", async () => {
		const root = await tempDir();
		const runDir = join(root, "s1", "r1");
		await mkdir(runDir, { recursive: true });
		await writeFile(join(runDir, "meta.json"), JSON.stringify(makeMeta("r1", { status: "running" })));
		const runs = loadRunsFromDisk(root, "s1", (id) => id === "r1");
		assert.equal(runs[0].status, "running");
	});
});

describe("deleteFinishedRuns", () => {
	it("deletes non-live run dirs and reports the count", async () => {
		const root = await tempDir();
		for (const id of ["r1", "r2", "r3"]) await mkdir(join(root, "s1", id), { recursive: true });
		const removed = deleteFinishedRuns(root, "s1", (id) => id === "r2");
		assert.equal(removed, 2);
		const { readdir } = await import("node:fs/promises");
		assert.deepEqual(await readdir(join(root, "s1")), ["r2"]);
	});

	it("returns 0 for a missing session", async () => {
		const dir = await tempDir();
		assert.equal(deleteFinishedRuns(dir, "nope"), 0);
	});
});

describe("pruneOtherSessions", () => {
	it("keeps the current session and sessions with a live owner pid", async () => {
		const root = await tempDir();
		await mkdir(join(root, "current", "r1"), { recursive: true });
		await mkdir(join(root, "alive", "r1"), { recursive: true });
		await writeFile(join(root, "alive", "session.json"), JSON.stringify({ pid: process.pid }));
		await mkdir(join(root, "dead", "r1"), { recursive: true });
		await writeFile(join(root, "dead", "session.json"), JSON.stringify({ pid: 2 ** 30 }));

		pruneOtherSessions(root, "current");
		const { readdir } = await import("node:fs/promises");
		assert.deepEqual((await readdir(root)).sort(), ["alive", "current"]);
	});

	it("falls back to run meta parentPid when session.json is missing", async () => {
		const root = await tempDir();
		const runDir = join(root, "legacy", "r1");
		await mkdir(runDir, { recursive: true });
		await writeFile(join(runDir, "meta.json"), JSON.stringify(makeMeta("r1", { parentPid: process.pid })));
		pruneOtherSessions(root, "current");
		const { readdir } = await import("node:fs/promises");
		assert.deepEqual(await readdir(root), ["legacy"]);
	});
});

describe("parseTranscript", () => {
	it("pairs tool_start with tool_end and keeps assistant records", async () => {
		const dir = await tempDir();
		const file = join(dir, "transcript.jsonl");
		await writeFile(
			file,
			[
				JSON.stringify({ type: "assistant", ts: 1, text: "hello", thinking: "hmm" }),
				JSON.stringify({ type: "tool_start", ts: 2, id: "t1", name: "bash", args: "ls" }),
				"{ broken",
				JSON.stringify({ type: "tool_end", ts: 3, id: "t1", name: "bash", ok: true, durationMs: 10, summary: "" }),
			].join("\n"),
		);
		const entries = parseTranscript(file);
		assert.equal(entries.length, 2);
		assert.equal(entries[0].kind, "assistant");
		assert.equal((entries[1] as any).status, "ok");
		assert.equal((entries[1] as any).durationMs, 10);
	});

	it("returns an empty list for a missing file", async () => {
		const dir = await tempDir();
		assert.deepEqual(parseTranscript(join(dir, "nope.jsonl")), []);
	});
});