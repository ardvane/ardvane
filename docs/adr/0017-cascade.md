# 0017. A cascade that escalates on checks it can verify, never on the model's confidence

- **Status:** Accepted
- **Date:** 2026-12-27

## Context
Most agent calls are easy: look something up, call a tool, write a short answer. A small model handles them at a fraction of the cost. A **cascade** (FrugalGPT) asks the cheap model first and moves to a stronger one only when the answer isn't good enough. The question is how to tell.
- **Asking the model** ("how confident are you?", or reading token probabilities) is unreliable. Models are overconfident, and most providers don't expose probabilities for chat with tools. The plan rules it out.
- **A separate judge model** costs a call on every turn, which eats the saving.
- **Checks on the reply itself** cost nothing and are objective, but they only catch failures that are visible in the reply's shape, not wrong judgement.

ADR-0016's fallback chain already handles switching models mid-conversation: `Message.Origin` and per-model history rewriting. A cascade reuses both.

## Options
1. **Confidence-based escalation.** Unreliable, and ruled out by the plan.
2. **A judge model on every reply.** It may be worth adding as an optional check later, but not as the default.
3. **Verifiable checks, a built-in set plus host checks (chosen).**

## Decision
- **`route.NewCascade(tiers)`** returns an `llm.Client` that asks its tiers cheapest first.
  - The first reply that passes the checks is returned.
  - The last tier's reply is returned whatever the checks say: there is nothing stronger to ask.
  - Every call starts at the cheapest tier again.
- **`route.Basic`** always runs. It rejects replies that are:
  - cut off by the output limit, or refused;
  - empty;
  - calling a tool the request didn't offer;
  - carrying tool arguments that aren't a JSON object, or that lack an argument the tool's schema marks as required;
  - not a JSON object when structured output was requested.
- **`WithCheck`** adds host checks, run in order after `Basic`. A check returns why the reply isn't good enough. Example: a test suite for generated code, or a policy rule.
- **Errors:** a tier that fails with an error `FallsBack` accepts (outage, quota) moves on too. An invalid request, a cancelled call or the last tier's error is returned as is.
- **Usage:** the reply's `Usage` is the sum over every tier asked, so budgets count the replies that were set aside. The engine prices `Usage` by the answering model, so an escalated call's cost is overstated, never understated. `WithOnEscalate` reports each set-aside reply with its own usage, for exact accounting.
- **Configuration:**
  - `auto` builds a cascade from `ARDVANE_CASCADE` (stronger tiers after the chosen model) and a fallback chain from `ARDVANE_FALLBACK`. Entries are `[provider:]model`, and each is probed at startup.
  - The CLI shows the route.
  - Eval trials and reports count replies by the model that wrote them (`answered_by`), which shows how often the strong model was needed.

## Consequences
- An agent can run on a cheap model and pay for a strong one only on the replies that need it, as far as the checks can tell.
- `Basic` catches only failures visible in a reply's shape. A plausible but wrong answer passes. The value of a cascade depends on the host's checks, and the measurement below shows the size of that gap.
- Mixing tiers inside one conversation means the strong model sometimes continues a conversation the cheap one started, with the cheap model's reasoning stripped. That's the same trade as ADR-0016.

## Measurement
- **Tests:**
  - tiers asked in order, the last tier always returned, usage summed;
  - escalations reported with their reason and usage;
  - host checks run after `Basic`, in order, never on a reply `Basic` rejected;
  - errors that escalate and errors that don't, and cancellation;
  - each call starting cheap again, with history rewritten;
  - every `Basic` rule;
  - `auto` building a cascade or fallback from the environment: probing, `[provider:]model` entries including model IDs with colons, and each error;
  - eval's `answered_by` per trial and in the report;
  - a mutation pass: 34 of 34 caught, after it exposed one missing test (`ARDVANE_CASCADE` building a fallback would have passed).
- **Live (`TestLiveCascadeEscalates`, 2026-12-27):** Gemini flash-lite as the cheap tier, behind a check that rejects everything, and Groq gpt-oss-20b as the stronger tier. Both turns of a tool loop escalated, the set-aside replies' tokens were counted, and the answer was correct.
- **Baseline eval with and without the cascade** (Groq, 15 scenarios, 1 trial each, `Basic` only, 2026-12-27):

  | Run | Success | Tokens per trial | Replies by model |
  |---|---|---|---|
  | gpt-oss-20b alone | 80% (12/15) | 964 | |
  | gpt-oss-120b alone | 100% (15/15) | 985 | |
  | cascade 20b → 120b | 87% (13/15) | 1105 | 20b: 38 of 38 |

  **The cascade never escalated.**
  - **Why:** all of the small model's failures were judgement mistakes in well-formed replies, which `Basic` can't see. It issued store credit after a declined refund, gave up on a refund after a temporary error, and skipped one of two refunds.
  - **So:** with `Basic` alone, a cascade costs what the cheap model costs and scores what it scores. The 87% against 80% is one trial's noise at k=1 (`stages-two-refunds` passed once and failed once).
  - **What would help:** checks for the task, written by the host, such as "no store credit when a refund was declined" or "every refund the ticket asks for was made". The cascade's mechanism is ready for them, and that's where its value is.
  - **Caveats:** one trial per scenario is a small sample, and the Groq models are unpriced in the default table, so tokens stand in for cost here.

## Revisit when
- Hosts ask for a judge-model check: offer one as an optional `Check`, measured against its cost.
- Providers expose reliable confidence for tool calls: measure it against the checks before using it.
- A cascade should stick to the stronger tier for the rest of a run after one escalation: measure whether that beats starting cheap on every call.
