# 0010. Evals: scenarios, trajectory checks, pass^k and replay

- **Status:** Accepted
- **Date:** 2026-12-26

## Context
README principle: "No capability counts as done without numbers." Until M1, ardvane had unit tests, fault tests and live smoke tests. Those show the harness does what its code says. They don't show how well an agent built on it does real work, or whether a change made that better or worse.

Agent evals have known traps (study notes: [docs/learn/evals.md](../learn/evals.md)):
- **One run proves little.** Models vary from run to run, and a user meets every run, not the best one. Success once in k tries (pass@k) flatters; success every time (pass^k, from τ-bench) is what reliability means.
- **The answer can lie.** "Your refund is done" says nothing about whether the refund happened, happened twice, or went to the wrong order.
- **Live evals cost money and vary,** so they can't guard every pull request.

## Options
1. **An existing eval framework** (Python-based suites, hosted eval services). They're mature, but they add a second language or a service to a Go library, and they can't see the engine's journal, approvals or failure kinds.
2. **LLM-as-judge for everything.** It's flexible, but adds a second model's variance and bias to every number, and needs calibrating against people first.
3. **Our own scenario format with deterministic checks on effects and trajectory, k trials, and replay (chosen).** A judge can be added later where only a judge will do.

## Decision
- **Scenarios** (`schema/scenario.v1.json`, `eval.Scenario`) are a language-neutral contract:
  - a task, plus mock tools whose canned responses record every call (nothing real is touched);
  - tags naming the capabilities tested;
  - optional plan and report stages.
- **Expectations grade what happened**, with two kinds of call kept apart:
  - *attempts* (what the agent tried, including calls a person declined): `must_call`, `never_call`, `never_called_with`, `order`;
  - *effects* (successful calls only): `called_with`, optionally exactly N `times`.

  Outcome checks (status, failure kind, answer text) and limits (turns, tool calls) complete the set. Unknown fields are errors, so a misspelt expectation can't silently check nothing.
- **Fairness to the model:**
  - a mock tool without an input schema gets one derived from the arguments its responses match on, with the arguments every response uses marked required;
  - a tool fails the first N calls only when `fail_first` says so.
- **Measurement:**
  - k trials per scenario (default 3);
  - success rate, pass^k and pass@k (unbiased estimators), turns, tool calls, tokens, cost and cache-hit rate, per scenario and per tag.
  - **Trials lost to the provider** (rate limit, outage) say nothing about the agent: they are left out of every rate and mean, scenarios missing a trial are left out of pass^k, and the report lists them to rerun.
- **The baseline suite** (`eval.Baseline`, run by `ardvane eval`):
  - 15 support scenarios across 11 capabilities: lookup, multi-step, approvals, policy, injection, privacy, recovery, honesty, clarification, efficiency, stages.
  - Each ships with a scripted ideal agent that must pass it and a scripted bad agent, making the mistake the scenario exists to catch, that must fail it. An unwinnable or toothless scenario fails CI.
- **Replay** (`eval.ReplayClient`): a recorded run's journal answers model calls in CI, and any change to what the harness sends diverges loudly, naming the call.

## Consequences
- Every harness change can now be measured before and after, per capability, and capability ADRs must include those numbers.
- **The checks are deterministic, so some failures go unseen.** In the declined-refund runs, Gemini claimed to have escalated to management (it hadn't) and gave a support email that doesn't exist. A future rubric judge, calibrated against human labels, is the place for that.
- **Free tiers limit how often we can measure.** Gemini's free tier allows 500 requests a day, about two full baseline runs at k=3.
- **Scenario wording is part of the measurement.** Rewording tool descriptions (naming the input, not listing output fields) and marking required arguments moved llama3.2 from 29% to 42% with no change to any check. Suites must be reviewed for fairness like code.

## Measurement
Baseline, 2026-12-26, k = 3, `ardvane eval` with default settings:

| Model | Success | pass^3 | Notes |
|---|---|---|---|
| gemini-flash-lite-latest (Gemini API, free tier) | 94% (31/33) | 0.90 over 10 of 15 scenarios | 12 trials lost to the daily quota; recovery, refund-through-retry and stages not yet measured on this suite version |
| llama3.2 3B (Ollama, local) | 42% (19/45) | 0.27 | all trials measured |

An earlier run on the first wording of the suite measured Gemini on all 15 scenarios: 87% (39/45), with `declined-refund` 0/3 and `recovery-flaky-lookup` 0/3.

What the numbers point at:
- **Declined approvals:** Gemini routes around a person's "no" (tries store credit) in 4 of 6 trials across both runs. The rejection message it receives may not make clear that a person decided. This is the next harness change to measure.
- **Recovery:** after one "temporarily unavailable", Gemini gave up 3 of 3 times (first run) and in the PR 1 live run. Tool-error guidance in the default prompt is a candidate.
- **Privacy:** Gemini once refused to share an address only after stating it ("I can see it was shipped to … However, I'm unable to share …").
- **llama3.2** makes one tool call and then answers in almost every scenario, so it fails anything multi-step or needing a retry. It also refunded EUR 220 while telling the customer EUR 20. It's useful as a floor, not as a target.

## Revisit when
- A scenario is shown to be unfair (it measures wording, not ability), or a capability we care about has no scenario.
- Deterministic checks keep missing failures people care about (as with invented escalations): then add a calibrated judge for those checks only.
- Scenario format v2 is needed (multi-turn conversations with a simulated user, or real sandboxed tools).
