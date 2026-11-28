# 0004. Approvals, idempotency keys and in-doubt tool calls

- **Status:** Accepted
- **Date:** 2026-11-28

## Context
F4 adds the approval gate and the idempotency key per tool call (§3.1: an approved financial action must run exactly once; async approvals must survive a deploy). ADR-0003 left one window open: a tool call that *started* but was never journaled (the process died during the call) runs again on resume.

We checked how others handle that window (2026-11-26). LangGraph, Temporal, DBOS (including its embedded Go library), Restate and Google ADK Go 2.0 all give at-least-once execution for unfinished steps and tell users to make tools idempotent. Exactly-once delivery of an outside effect is impossible in general: if the process dies while a payment API processes a charge, nothing on our side can know whether it happened. What can be done is to *notice* the doubt and refuse to resolve it by guessing.

## Options
1. **Leave it to tools** (what the frameworks above do). Simple, but unsafe by default: every tool author must remember.
2. **Ask the approver again for every in-doubt call.** Safe, but turns every crash into human work, even for reads.
3. **Record intent, then decide per risk level (chosen).**

## Decision
- **Idempotency key per call:** `{run_id}-{seq}`, the same across retries and resumes. Tools get it in `tools.Request.IdempotencyKey`; MCP servers get it in `_meta` as `harnesscore/idempotency-key`. Tools pass it to APIs that deduplicate (for example as Stripe's `Idempotency-Key` header).
- **Intent before effect:** before a write or destructive call runs, the journal records it as `pending`. The outcome later replaces that entry. That is the only exception to write-once, and it is atomic and allowed once, for the same call. Reads are not recorded first, since repeating them is harmless. If the intent can't be written, the call doesn't run.
- **In-doubt rule on resume:** a call still `pending` was cut off by a crash.
  - A read runs again.
  - A tool marked `Idempotent` (it, or the API behind it, deduplicates by the key; from MCP's `idempotentHint` only with `TrustAnnotations`) runs again with the same key.
  - Anything else is **not** run again. The model is told that the outcome is unknown and that it should check before retrying. The outcome is journaled as `in_doubt`, and the host gets a `tool_call` event with `in_doubt`.

  Never silently repeat an effect; never pretend to know.
- **Approvals:** by default destructive calls need approval, which includes tools of unknown risk. `WithApprovalFor` widens or narrows that.
  - A call that needs approval when no `Approver` is set fails the run before any call of that batch runs (principle 4).
  - An Approver answers approve or reject inline, or `pending`. Pending suspends the run (status `suspended`, stored); `Engine.Decide` records the decision later, possibly in another process, and `Resume` continues.
  - Decisions are stored in the run state (`approvals`, with who decided and when) and saved before any call runs, so an approval is never lost or asked twice.
  - A rejected call gets a result with the reason, and the model carries on.
  - An Approver error or unknown verdict fails the run: the engine never guesses an approval.

## Consequences
- Easier: the claim "harnesscore never silently repeats an action" holds by default, for any tool, without each tool author thinking about crashes. Payments become safe end to end when the tool forwards the key.
- Harder: one extra journal write before each write or destructive call. A crash leaves a human or the model to resolve in-doubt calls of non-idempotent tools; that is the honest outcome.
- Not covered: approvals don't expire yet (a suspended run waits forever; hosts can cancel). Approval policies beyond risk levels (per tool, per argument) come with M3's permission rules.

## Measurement
n/a (safety mechanism). Tests: an in-doubt write is not repeated and the model is told; an idempotent one is repeated with the same key; reads aren't recorded as started; approve, reject and suspend → decide → resume run each call at most once; a decision survives a crash and isn't asked again. Mutation checks: 15 of 15 caught.

## Revisit when
- Providers or MCP standardise an idempotency-key mechanism (we'd map to it).
- Hosts need approval expiry, delegation or multi-party approval.
