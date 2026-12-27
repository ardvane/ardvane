# 0013. The harness retries temporary tool errors when repeating is safe

- **Status:** Accepted
- **Date:** 2026-12-26

## Context
The baseline evals (ADR-0010) found one weakness shared by every model measured: **a tool that fails twice with a temporary error makes the agent give up.** On `recovery-flaky-lookup` (two temporary errors, then success), Gemini stopped after one error and Qwen and gpt-oss after two, in 7 of 8 trials. All of them told the customer to try again later. A failure every model shares is the harness's to fix, as model-call retries already are (`RetryPolicy`).

Until now a tool could only say "error" (`tools.Result.IsError`). It had no way to say "this may work if you ask again", so the harness couldn't tell a timeout from a missing record.

Retrying is not always safe. Repeating a refund that timed out after the money moved pays twice. ADR-0004 already settled when a call may run again after a crash: only reads, and tools that are `Idempotent` (the same `IdempotencyKey` causes no second effect).

## Options
1. **Leave retries to the model** and improve the error message. The evals show models give up regardless of wording, and every retry costs a full model turn.
2. **Retry every tool error a few times.** This repeats permanent errors (bad arguments, not found) for nothing, and repeats unsafe writes.
3. **Let tools mark temporary failures, and retry only those, only when repeating is safe (chosen).**

## Decision
- **`tools.Result.Temporary`** (and `tools.Temporaryf`) marks an error result as a failure that may go away on its own: a timeout, a busy or briefly unreachable backend, a rate limit.
- **The engine retries a call when all of these hold:**
  - the result is an error marked `Temporary`;
  - the tool is `RiskRead` or `Idempotent` (the same rule as resuming after a crash, ADR-0004);
  - attempts remain (`ToolRetryPolicy.MaxAttempts`, default 3) and the run's tool retry budget isn't spent (`Budget`, default 10; counted in `State.ToolRetriesUsed`).
- **A write that isn't idempotent is never repeated behind the model's back.** The model sees the temporary error, as before, and decides; the evals' `refund-once-through-retry` scenario checks that the money still moves exactly once.
- **Retries happen inside one tool call:**
  - waits grow exponentially with jitter (0.5 s, then 1 s, capped at 5 s);
  - they share the call's timeout, so a slow tool can't stretch a run;
  - every attempt carries the same `IdempotencyKey`;
  - the journal records one call with its final result, and the model sees only that result;
  - when retries run out, the result says how many tries were made, so the model doesn't start its own loop;
  - the `tool_call` event carries `attempts` when there was more than one.
- `WithToolRetry` sets the policy; `MaxAttempts: 1` turns it off.
- Errors returned from `Source.Call` (infrastructure failures) and MCP tool errors are not retried: neither says whether the failure is temporary. An MCP adapter can mark them later if servers start to.

## Consequences
- An agent no longer depends on the model's patience for a flaky read: the retry costs a short wait instead of a model turn.
- Tool authors have to mark temporary failures for this to help. `eval` mock tools with `fail_first` do, so the baseline measures it.
- A tool that marks a permanent failure as temporary costs at most two extra calls per call and ten per run.

## Measurement
- **Tests** (`tool_retry_test.go`, `eval`):
  - a read is retried until it succeeds; the model sees only the success, the journal has one entry, the event says 3 attempts;
  - an idempotent write is retried with the same key;
  - writes, destructive and unset-risk tools that aren't idempotent run once;
  - permanent errors aren't retried; `MaxAttempts: 1` turns retries off;
  - the budget covers the whole run, including parallel reads, without data races;
  - cancelling during a wait stops the run at once;
  - exhausted retries say how many tries were made.
- **Mutation checks:** 19/19 caught (after adding tests for source errors and policy normalization).
- **Live, before and after (2026-12-26, 5 trials each):**

  | Model | `recovery-flaky-lookup` before → after | `refund-once-through-retry` before → after |
  |---|---|---|
  | Gemini flash-lite | 0/5 → **5/5** | 4/5 → 4/5 |
  | gpt-oss-20b (Groq) | 0/5 → **5/5** | 0/5 → 0/5 |
  | gpt-oss-120b (Groq) | 1/5 → **5/5** (rerun 2026-12-27) | not measured → 5/5 (2026-12-27) |

  - After the change the flaky lookup takes one tool call and two turns: the model never sees the two failures.
  - gpt-oss-120b, rerun on 2026-12-27, passed every trial of both scenarios. Like Gemini, it retries the failed refund itself, once, and never refunds twice.
  - The refund scenario is unchanged, as designed: a refund that isn't idempotent is never repeated by the harness. Gemini retries it itself and passes; gpt-oss-20b gives up after one error. No trial refunded twice.
  - Qwen 3.8 27B on Groq couldn't be measured that day: most trials were lost to rate limits.

## Revisit when
- MCP servers start marking temporary failures: map them to `Temporary`.
- A tool needs a wait the provider dictates (Retry-After): add it to `Result`.
