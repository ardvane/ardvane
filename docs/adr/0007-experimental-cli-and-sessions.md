# 0007. An experimental CLI with sessions in the working directory

- **Status:** Accepted
- **Date:** 2026-12-25

## Context
F6 closes the foundation with a way to use the harness on real work from the start (plan §4.2): one API key or a running Ollama, `harnesscore run "task"` in any folder, sessions kept next to the project, `--continue` and `--resume`. The CLI is also the harness's first real consumer, so its rough edges show early.

It must follow the plan's safe defaults (principle 14) even while experimental:
- the agent reaches only the project folder;
- approvals happen in the terminal;
- runs have budgets;
- transcripts stay private.

The first live runs on llama3.2 shaped two details:
- The model guessed file names (`LICENSE.txt`, `src/statuses.md`) and used `~/`. The system prompt now lists the project's top level, and tool errors say what to do next.
- A small model's answers are often wrong even when the harness works, so judging answer quality waits for cloud-model testing.

## Options
- **A CLI framework (cobra, urfave/cli).** Nicer help output, but a dependency for three commands. The standard `flag` package is enough until the full CLI (M12).
- **Sessions in a user-wide folder (~/.config).** Simple, but sessions belong to a project. The plan chose the working directory (§4.2), like `.git`.
- **Follow-ups that append to the finished run.** A finished run is final in the engine (ADR-0003). A follow-up is a new run whose conversation carries the old one, linked by `parent`, so every run keeps one journal and one outcome.

## Decision
- **`cmd/harnesscore` + `internal/cli`** (testable without a terminal), marked experimental:
  - `run "task"`; `run --continue` / `--resume ID`, which resume an interrupted, cancelled or suspended session; with a task, they follow up on a completed one instead;
  - `sessions` lists the project's sessions; `version`; `help`.
- **Project folder.** The CLI walks up from the working directory to the nearest `.harnesscore/`, like git, or uses the working directory.
  - It never walks up into the home folder: a stray `~/.harnesscore` must not make every folder below it one project that can read the whole home folder.
  - `.harnesscore/.gitignore` ignores `sessions/`, so the user's own `.gitignore` is never edited.
- **A session per run**, with a local-time ID that doubles as the run ID, in `.harnesscore/sessions/<id>/`:
  - `filestore`'s files (ADR-0006);
  - `session.json` (title, provider, model, parent);
  - `events.jsonl`;
  - `harnesscore.log`, so engine logs stay off the terminal.
  - `filestore.Lock` stops a second terminal from running the same session.
  - Listing never creates anything.
- **Provider and model** come from `llm/auto`, and a resumed or followed-up session keeps its own unless flags override them.
- **Tools.** `tools/fstools`, confined to the project folder. The system prompt lists the project's top level (through the same tool, so off-limits files aren't shown) and includes the project's `AGENTS.md` (or `.harnesscore/AGENTS.md`), capped at 32 KB.
- **Approvals** are asked in the terminal for write and destructive calls (wider than the engine's default). Without an interactive terminal every call is rejected. The read-only file tools never need one; MCP and write tools will.
- **Safe defaults** that can be raised but not turned off: 30 turns, 1M tokens, 30 minutes of running time, 200 tool calls.
- **Exit codes and Ctrl-C.** 0 done, 1 failed, 2 usage, 3 waiting for approval, 130 stopped with Ctrl-C (saved as cancelled; the message says how to resume). The answer goes to stdout; progress and messages go to stderr.
- **`examples/minimal`** is the stranger test: the smallest library program (`auto.FromEnv`, `New` with a budget, `Run`). In CI it runs with nothing but an API key pointed at a fake provider; live, it runs against a real key or Ollama.

## Consequences
- The harness can be used on real projects now, read-only.
- Sessions are plain files a person can inspect, and `journal.jsonl` doubles as a recording for evals (M1).
- Still to come: write tools and command execution (M6, with the sandboxes), MCP servers from config, session retention and `sessions rm`, user config, and the full CLI (M12).

## Measurement
- CLI tests (84% coverage) against a scripted fake provider over HTTP. They cover:
  - a new session (files, privacy, system prompt contents, the `.env` secret never reaching the model);
  - listing;
  - following up, by `--continue` and by ID;
  - Ctrl-C then resume;
  - refusals (nothing to resume, following up on an unfinished session);
  - one terminal per session;
  - failure and turn-limit exit codes;
  - usage errors;
  - finding the project (including the home-folder guard);
  - the terminal approver.
- They caught one real bug: listing created the `.harnesscore` folder.
- An end-to-end approval test with a write tool: without a terminal the write is rejected and never runs; at a terminal, `y` lets it run.
- Mutation checks: 19/19 caught. Two tests were too weak at first (the approval rule had no write tool to reach it; `--continue` choosing the latest of several sessions was untested) and were added.
- Live, on Ollama llama3.2 in a scratch project:
  - a new session, a follow-up, a Ctrl-C and a resume all worked;
  - the `.env` secret appears in no session file;
  - the minimal example answered in 6 seconds.
- Answer quality was poor (small model): llama3.2 guessed file names and once answered something unrelated. qwen2.5-coder through Ollama doesn't make tool calls at all.
- llama3.2 sends numbers as strings (`"max_lines": "400"`), so the strict argument decoder refused the whole `read_file` call and the model made up the file's contents. `read_file` now accepts whole numbers written as strings; anything else is still refused. After the fix, 2 of 3 runs read the README and answered correctly (the third chose to list the folder instead).

## Revisit when
- Cloud keys are available: run the CLI's live checks on real providers.
- The full CLI (M12) arrives: subcommand structure, config files, a framework if the commands outgrow `flag`.
