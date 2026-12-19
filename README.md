# subagent (simple)

Small pi extension that adds a `subagent` tool for delegating tasks to specialized
agents. Each agent runs in a fresh `pi` subprocess with an isolated context window.

## Install

With pi installed ([pi.dev](https://pi.dev)):

```sh
pi install git:github.com/m0rtadelo/subagent
```

Or clone the repo and point pi at the directory (e.g. symlink it into
`~/.pi/agent/extensions/`). The extension has no runtime dependencies: pi
supplies `@earendil-works/*` and `typebox`.

## How it works

- Agent definitions are markdown files with YAML frontmatter:
  - User level: `~/.pi/agent/agents/*.md`
  - Project level: `.pi/agents/*.md` (nearest directory above the working directory)
- Frontmatter:
  - `name` (required)
  - `description` (optional, defaults to first body line)
  - `tools` (optional comma-separated allowlist, e.g. `read, bash`)
  - `model` (optional, e.g. `ollama/qwen3.8-27b-q3_S`; defaults to the parent's model)
  - `thinking` (optional level: `off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`;
    without it, the parent's level is used when the agent inherits the parent's model,
    and pi's per-model default applies when the agent specifies its own model)
  - `timeout` (optional wall-clock limit, default `30m`; accepts `90s`, `30m`, `1h30m`,
    or raw seconds like `1800`; `off`/`0` disables the limit. When exceeded, the child
    gets `SIGTERM`, then `SIGKILL` after 5 seconds, and the run fails with a timeout error)
- The markdown body becomes the agent's system prompt (appended to pi's default prompt).
- The child process runs with `--no-session`. User packages are still loaded
  (provider packages such as pi-ollama are required for model resolution), so the
  subagent also sees the same extension tools. That means a subagent can in turn
  delegate to another subagent.
- Multiple `subagent` calls in one model message run in parallel.
- Ctrl+C / abort kills the child process.

## Per-run overrides

Any of the agent's settings can be overridden for a single run by passing the
matching field to the `subagent` tool. A value provided in the tool call wins
over the same field in the agent's `.md` frontmatter; omit a field to use the
frontmatter value, and fall back to pi's current settings when the frontmatter
also omits it.

```json
{
  "agent": "builder",
  "task": "...",
  "model": "ollama/qwen3.5-7b",      // overrides frontmatter `model`
  "thinking": "high",                  // overrides frontmatter `thinking`
  "tools": "read,bash",                // overrides frontmatter `tools`
  "timeout": "15m"                     // overrides frontmatter `timeout`
}
```

Priority for each field, highest first: tool-call value → `.md` frontmatter →
pi's current settings.

## Live status

While a subagent runs, the tool card shows a live status line instead of a
spinner:

```
subagent explorer
  <task preview>
Working: bash [1m 23s]
» latest line(s) of the subagent's last message
[explorer · 3 turns · 5 tools · in 12k · out 800 · 1m 23s / 30m · ctx 23k/200k]
```

- The footer ends with `elapsed / timeout` (the agent's wall-clock budget, or
  `no limit` when `timeout: off`) and `ctx used/total`, where *used* is the
  prompt + completion tokens of the subagent's latest turn and *total* is the
  context window of the model it runs with (its own `model`, or the parent's
  when inheriting). If the context window is unknown, only the used value is shown.

- `Thinking` = the model is generating; `Working: <tool>` = a tool is executing.
  Fast tools (read, bash) finish in milliseconds, so the `Working` window is brief
  — the other lines are what carry the live picture.
- The elapsed clock ticks once per second; `Last tool` updates on each tool start
  (shown on its own line while the model is thinking).
- `» …` shows the last lines of the subagent's most recent message, so you can see
  what it is saying between tool calls.
- The footer shows running stats (turns, tool calls, tokens, cost, model) while the
  run is in progress and the final stats when it finishes — always visible, collapsed
  or expanded.
- Expanding the card (`ctrl+o`) while the run is in progress replaces the last-line
  snippet with the recent activity tail (thinking, text, and tool calls with their
  status).
- When the run finishes, the card shows the result (first lines when collapsed,
  full markdown when expanded). The footer includes the run id; the same id and the
  transcript path are carried in the tool result `details`.

## Run logs and `/subagents`

Every subagent run (including parallel and failed runs) is persisted in real time,
scoped to the parent session:

```
~/.pi/agent/subagent-runs/<sessionKey>/
  session.json                  owning pi process/session info
  <runId>/
    meta.json                   agent, task, cwd, runId, status, timestamps, stats, final output
    transcript.jsonl            assistant thinking + text, tool call summaries and status
    stderr.log                  child stderr (written when the run finishes)
```

- `runId` looks like `20261217-153045-builder-a1b2c3`; generated per run, so parallel
  runs never collide.
- Only summaries are logged for tools: tool name, argument summary (up to 240 chars),
  ok/error status, duration, and — for errors only — a short error summary. Full tool
  outputs are never stored. Thinking blocks and assistant text are stored in full.
- Everything is written with `0700` directories and `0600` files. Logs survive
  `/reload` and session resume. Other sessions' logs are pruned automatically once
  their owning pi process is gone, so only the current session's history accumulates.
- `/subagents clear` deletes finished run logs of the current session (active runs are
  kept).

### Commands

- `/subagents` or `/subagents list` — list runs of the current session (live and
  completed) and open the selected one in the viewer.
- `/subagents show [runId|last]` — open a transcript (newest run by default; accepts
  an id, unique prefix, or substring; `last` also works).
- `/subagents live [runId]` — follow an active run; with no id it picks the only
  active run, or lets you choose if several are running in parallel.
- `/subagents clear` — remove finished run logs for this session.

### Viewer

The viewer is a scrollable overlay showing the run header (status, elapsed/timeout,
model, thinking level, stats, task), then the transcript: assistant thinking blocks
(dimmed), assistant text, and tool calls with argument summary and ok/error status.

| Key | Action |
| --- | --- |
| `↑`/`↓` or `k`/`j` | Scroll one line |
| `PgUp`/`PgDn` or space | Scroll one page |
| `g` / `G` or Home/End | Jump to top / bottom |
| `t` | Cycle thinking display: full → collapsed (4 lines) → hidden |
| `f` | Toggle follow mode (live runs auto-scroll to the newest output) |
| `q` / Esc | Close |

Scrolling up in a live run turns follow mode off; press `f` or `G` to resume
following. When the run finishes, the viewer refreshes in place with the final
status and output.

## Usage

- The model calls the tool itself: `{ "agent": "explorer", "task": "..." }`
- `/agents` lists the available agents.
- `/subagents` inspects past and live subagent runs (see above).
- To steer it, just ask: "use explorer to find all TODO comments in this repo".

## Adding agents

On first run, if `~/.pi/agent/agents/` has no agent definitions, the extension
writes three generic defaults there (`builder.md`, `explorer.md`, `reviewer.md`)
so the tool is usable out of the box. Tweak, replace or remove them freely:
removed agents are never re-created (a `.scaffolded` marker tracks that you
already have your own set); deleting the whole directory resets the scaffold.
Existing installs keep their agents untouched.

Create `~/.pi/agent/agents/my-agent.md`:

```markdown
---
name: my-agent
description: One line describing when to use this agent.
tools: read, bash
model: anthropic/claude-sonnet-4-5   # optional
thinking: high                       # optional (off, minimal, low, medium, high, xhigh, max)
timeout: 1h30m                       # optional wall-clock limit (default 30m; off disables)
---

System prompt for the agent. It is appended to pi's default prompt.
```

## Security

Project agents are repo-controlled prompts and can instruct the child to run bash.
Only add `.pi/agents/` to repositories you trust. This simple version deliberately
skips the confirmation prompt that the full upstream example has.

## Differences from the upstream example

The bundled `examples/extensions/subagent` adds parallel/chain modes, per-task
rendering, usage widgets, and project-agent confirmation. This version keeps one
mode (single agent) because parallel calls to the tool already run concurrently,
but adds a live status line (Thinking/Working, elapsed time, last tool) and
markdown result rendering.
