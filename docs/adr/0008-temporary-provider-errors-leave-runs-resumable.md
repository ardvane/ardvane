# 0008. Temporary provider errors leave a run resumable

- **Status:** Accepted (amends ADR-0003's rule that a failed model call fails the run)
- **Date:** 2026-12-25

## Context
ADR-0003 made every model call that still failed after its retries fail the run (`model_error`), and a failed run is final.

Live testing on Gemini's free tier (15 requests a minute per model) showed what that costs. A 429 asked for a 58-second wait. That was longer than the retry policy's `MaxDelay` (30s), so the call wasn't retried, and **a session was lost for good over a limit that cleared a minute later.**

The same holds for an outage, an overloaded model, a timeout or a network drop: none of them says anything about the run itself.

## Options
1. **Raise `MaxDelay`.** That helps, and the CLI now waits up to 90 seconds (it shows the wait). But some waits are longer, and outages last minutes, so raising it alone isn't enough.
2. **Retry forever.** It never loses a run, but a server process would hold runs and limiter slots for an unbounded time.
3. **Stop, but stay resumable (chosen).** When the retries run out on a retryable error, save the run as it is (status `running`) and return `ErrProviderUnavailable`, which wraps the provider's error. The host decides when to resume: a person runs `--resume`; a server can schedule it.

## Decision
- **Retryable kinds** (`rate_limit`, `overloaded`, `timeout`, `server`, `network`) that are still failing after the retry policy are no longer a failure:
  - the run is saved, including the retries it has used up;
  - `Run` or `Resume` returns `ErrProviderUnavailable`, wrapping the `llm.Error`, so `llm.KindOf` still says which kind;
  - `Resume` continues from the same point later.
- **Errors that waiting won't fix still fail the run** with `model_error`: `auth`, `quota` (no credit left), `invalid_request`, `context_length`, `model_not_found`, and anything unclassified.
- **The CLI:**
  - its retry policy waits up to 90 seconds (4 attempts, a budget of 20 retries per run);
  - it shows each wait ("the provider said rate_limit; retrying in 37s");
  - when the provider is still unavailable, it exits with code 4 and says how to resume.

## Consequences
- A temporary limit or outage no longer costs a run. A host that never resumes such runs has them stay `running`; listing them is the host's job, as with a run interrupted by a crash.
- The trace shows the failed call (an `llm_call` event with its error) but no run-ending event, because the run hasn't ended.
- The per-run retry budget still applies across resumes, so a struggling provider can't multiply calls without bound.

## Measurement
- Unit and fault tests: a rate limit, a server outage and a provider that never answers each stop the run resumably, and resuming completes it. A bad key and exhausted quota still fail the run.
- CLI tests: a 1-second `Retry-After` is waited out visibly; a 600-second one exits with code 4, and `--resume` completes the session afterwards.
- Live on Gemini's free tier: three questions in a row hit the per-minute limit. The CLI waited the 37 seconds Gemini asked for and finished with the right answer.

## Revisit when
- A server mode (M13) needs to resume such runs automatically: add a scheduled resume, or a "waiting for provider" status with a resume-after time.
