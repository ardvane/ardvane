# 0003. Engine core: checkpoints, a write-once journal, events as the trace

- **Status:** Accepted
- **Date:** 2026-11-26

## Context
F3 needs the engine itself: something that runs the model ↔ tools loop, survives a crash without repeating side effects, reports what it did, and is safe for many tenants in one process (principles 5 and 16, and the §3.1 lessons: failed runs must log and store their error; an approved financial action must run exactly once).

The hard part is crash recovery. A checkpoint after every step isn't enough: a process can die after a tool ran but before the next checkpoint, and a resumed run would run it again.

## Options
1. **Checkpoints only.** Simple, but repeats any call made after the last checkpoint. That's not acceptable for payments.
2. **Checkpoints + a journal of every call (chosen).** Each model and tool call is written to a write-once journal, keyed by run and position (`seq`), *before* its result is used. A resumed run replays from its last checkpoint and takes recorded results from the journal instead of calling again.
3. **Event sourcing (rebuild state from the journal alone).** Elegant, but it makes every reader replay the log, and it ties the state format to the log format. Checkpoints keep resume cheap and the state readable.
4. **A durable-execution framework (Temporal and similar).** Proven, but a heavy dependency for every host. It stays an optional adapter for M9.

## Decision
Option 2, with these rules:
- **One loop, decided from state.** Each step either runs the tool calls the last model reply asked for (if they have no results yet) or calls the model. Resuming is the same loop starting from a checkpoint, so there's no separate recovery code to get wrong.
- **Checkpoints are versioned.** `Save` succeeds only for the stored version + 1, so two processes that resume the same run can't overwrite each other (the loser gets `ErrConflict`).
- **Journal entries are write-once and fingerprinted.** Each entry holds a SHA-256 of what was sent: the whole model request, or the tool name and arguments. On resume, an entry whose fingerprint doesn't match what the run would send now fails the run (`journal_mismatch`) instead of reusing a result that doesn't belong to it. Example: the tools changed between the crash and the resume.
- **Each tool call is journaled as soon as it returns**, inside the executor (an interceptor), not after the batch. A crash in the middle of a batch therefore never repeats the calls that finished.
- **Records are written even after cancellation.** Checkpoint and journal writes use a context that ignores the run's cancellation (with a 30s timeout): losing the record of something that happened is worse than finishing late.
- **Fail closed when unsure.** If the journal can't be read, the call isn't made. If it can't be written, the run fails after saving what it has. A final reply cut off at max_tokens, a refusal or an unknown stop reason fails the run instead of being reported as an answer.
- **The final reply and the outcome are one checkpoint.** A crash before it replays the reply from the journal (no second provider call) and decides again.
- **Events are the trace.** Model and tool calls emit events with spans (ID, parent, start, duration) plus tokens, cost, attempts and a `replayed` flag; run-ending events carry the run span and totals. Events carry no message content, tool arguments or results, so they're safe to log and ship. The plan sketched a separate `Hooks` struct for tracing. A hook that only observes is just an `EventSink` (`SinkFunc`), so we don't add a second mechanism. Hooks that *change* behaviour (gates, approvals) come with F4.
- **Tenancy.** All settings live on the `Engine`. A `Limiter` keyed by the host's tenant caps concurrent runs, model calls and tool calls. Model-call retries use exponential backoff with jitter, honour `Retry-After` (giving up when it's longer than `MaxDelay`), and stop at a per-run budget.

## Consequences
- Easier: crash recovery is testable with an ordinary store that fails one save. The journal is also M1's recording format, so evals get replay for free. Hosts can plug in their own stores and check them with `harnesstest`.
- Harder: a resumed run must be deterministic up to its last journaled call. Changing tools, model or messages mid-run is detected and refused, not tolerated.
- Not covered yet: a call that *started* but was never journaled (the process died during the call) still runs again on resume. M9 adds idempotency keys and approval-before-retry for that window. A tool's timeout also includes any wait for a limiter slot.
- `filestore` (F5) is the second implementation of `Checkpointer` and `Journal`, as principle 1 requires; it must pass `harnesstest`.

## Measurement
n/a (infrastructure). Covered by tests: crash-and-resume runs a write tool exactly once, a journaled final reply is not paid for twice, the noisy-neighbour test (a quiet tenant's runs stay under 400 ms while another tenant floods the provider) and a bounded 429 storm (20 runs → exactly 60 provider calls).

## Revisit when
- A host needs to resume runs whose tools legitimately change (for example tool lists that are refreshed mid-run).
- M9 adds crash-mid-call semantics, or a store needs compaction or retention of journals.
