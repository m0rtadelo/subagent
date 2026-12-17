# subagent (simple)

Small pi extension that adds a `subagent` tool for delegating tasks to specialized
agents. Each agent runs in a fresh `pi` subprocess with an isolated context window.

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
- When the run finishes, the card shows the result (first lines when collapsed,
  full markdown when expanded).

## Usage

- The model calls the tool itself: `{ "agent": "explorer", "task": "..." }`
- `/agents` lists the available agents.
- To steer it, just ask: "use explorer to find all TODO comments in this repo".

## Adding agents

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
