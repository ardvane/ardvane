# 0006. A file store for local runs, and hardening against faults

- **Status:** Accepted
- **Date:** 2026-12-25

## Context
F5 needs a `Store` that survives restarts, for the CLI's sessions (§4.2 of the plan: one directory per session in the working directory), and proof that the engine behaves under the faults real providers and machines produce: rate limits, server errors, stalls, dropped connections, malformed replies and the process being killed mid-run.

Two constraints shape the store:

- **The journal's rules must hold on disk, across processes.** Entries are write-once, except that a pending entry is replaced once by its outcome (ADR-0004). Two terminals may open the same session.
- **A crash can happen at any byte.** A half-written checkpoint or journal line must never be mistaken for a real one, and nothing that was acknowledged may be lost.

Writing the fault tests showed a real gap: the provider adapters used Go's `http.DefaultClient`, which has no timeout. A provider that accepted a request and never answered would hang a run forever unless the host set its own deadline or a wall-time budget.

## Options
For the journal's file format:
1. **One file per entry**, created with `O_EXCL`. Write-once comes for free, but replacing a pending entry needs a separate rule, and a run becomes hundreds of small files.
2. **SQLite.** Robust, but a C dependency or a large pure-Go port for something the standard library can do. That breaks principle 9 (a small dependency surface).
3. **An append-only JSON Lines file with file locks (chosen).** One readable file per run, the plan's `journal.jsonl`, which doubles as a recording for evals and debugging.

For the stall gap: a timeout in each adapter's HTTP client, or one in the engine around every provider call (chosen), so it applies to every client, including hosts' own.

## Decision
- **`store/filestore`**, standard library only:
  - **Layout.** `<dir>/<run-id>/checkpoint.json`, `journal.jsonl`, `store.lock` and `session.lock`.
  - **Checkpoints** are written to a temporary file, synced, renamed over the old one, and then the directory is synced. A crash leaves the old or the new checkpoint, never half of one. The version check runs under an exclusive file lock, so two processes can't both save the same version.
  - **Journal entries** are appended and synced before `Put` returns, under an exclusive file lock.
    - A later line for the same position is a pending entry's outcome.
    - A partial last line (a crash mid-append, never acknowledged) is ignored when reading and cut off before the next append.
    - A damaged line anywhere else, or another run's entry, fails every read and write of that journal: the store never guesses which calls happened.
  - **Index.** Each process keeps an index of byte offsets and only reads lines appended since it last looked. The file only grows, so the index stays valid.
  - **Locks.** Every operation takes an `flock(2)` lock, polling so it respects the context. `Lock(runID)` gives a process exclusive use of a run; it is non-blocking and fails with `ErrLocked`, so a second terminal can't resume a running session. The operating system drops these locks when a process dies.
  - **Safety.** Run IDs become directory names, so only plain names are accepted (letters, digits, `.`, `_`, `-`; not starting with `.` or `-`; at most 128 characters). Files are `0600` and directories `0700`.
  - **Platforms.** On platforms without `flock` (Windows) every operation fails: the store refuses to run unprotected (principle 4).
- **`WithModelTimeout`** (default 10 minutes, must be positive) bounds each provider call. Running out of time is reported as an `llm` timeout whatever the client returned, so the retry policy retries it like any other timeout.

## Consequences
- The CLI (F6) gets durable sessions with no new dependency. Hosts with a database (FounderStack: Postgres) write their own store against the same conformance suites.
- Journal writes are serialised per process and synced one at a time. That's right for one person's sessions; a busy multi-tenant server wants a database store.
- Fault behaviour is now covered end to end against the real OpenAI-compatible adapter:
  - a 429 with `Retry-After` is honoured, and a wait longer than `MaxDelay` fails at once;
  - 5xx errors are retried, then fail with kind `server`;
  - a stall is cut off and retried, and a provider that never answers fails with kind `timeout`;
  - a dropped connection and a garbage body are retried;
  - a tool call without a name is retried, and broken arguments are reported to the model without running the tool;
  - cancelling during a stall leaves the run resumable.
- A child-process test kills the harness with SIGKILL, again and again, until the run completes. Some kills land in the middle of a write call, some just after one finished, some at random early moments. No write ever takes effect twice. Every charge ends either done (one effect) or in doubt, and the journal holds no damaged line afterwards.
- What tests can't prove: that `fsync` really reaches the disk through a power cut. That rests on the operating system and the hardware, as for every database.

## Measurement
- Conformance: `filestore` passes `harnesstest.TestCheckpointer` and `TestJournal`.
- The kill test passed 33/33 under stress (25 without and 8 with the race detector), with 4–8 kills per run and both crash paths exercised each time.
- Mutation checks: 19/19 caught. The one first missed, the store directory's own permissions, gained a test.
- Live, on Ollama llama3.2: the kill-and-resume test passed 3/3 with 3–6 real kills each, with no repeated effect and a clean journal. The model's own replies were unreliable (it batched the charges and once misreported their outcome), which is what the in-doubt message is for.

## Revisit when
- A host needs many concurrent runs on local disk (consider a per-run lock instead of one per store, or SQLite behind the same interface).
- Windows support becomes a goal (`LockFileEx`).
- Sessions need retention, listing or metadata (`session.json`): the CLI in F6.
