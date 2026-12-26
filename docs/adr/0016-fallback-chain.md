# 0016. A fallback chain behind one client, with each reply tagged with who wrote it

- **Status:** Accepted
- **Date:** 2026-12-26

## Context
When a provider is down, out of quota or has retired a model, the engine retries the same model with backoff. If that keeps failing, the run is saved as resumable (ADR-0008). Waiting is right for a short outage. It's wrong when another model could answer now. M2 asks for a fallback chain, with a cascade (cheap model first) to follow.

Switching models in the middle of a conversation has a catch. Replies carry state that only the provider that wrote it can use, and the others refuse it. All of the following were checked on 2026-12-26:
- **Anthropic:** its docs say that editing or reordering thinking blocks in a tool loop is a 400. Dropping all of them is accepted; the model just loses that reasoning.
- **Gemini 3, foreign state:** Gemini refused a Groq reasoning item sent back as its thought signature (400, "Base64 decoding failed").
- **Gemini 3, no signature:** a function call with no signature is refused too (400, "Function call is missing a thought_signature"). Google documents a stand-in value, `skip_thought_signature_validator`, for calls Gemini didn't write, and Gemini accepted it.
- **OpenAI Responses (ADR-0015):** the adapter already sends only reasoning items it recognises.

So a conversation where one model made the tool calls broke when continued on Gemini, even without a fallback chain.

## Options
1. **Fall back inside the engine** (a list of models on `RunSpec`). This mixes provider choice into the run loop, and every host would have to configure it per run.
2. **A wrapper `llm.Client` that knows nothing about history.** It is simple, but the first switch in the middle of a tool loop fails on Anthropic or Gemini.
3. **A wrapper client, with each reply tagged with who wrote it (chosen).**

## Decision
- **`route.NewFallback(entries)`** returns an `llm.Client` that tries its entries in order.
  - Each entry is a client plus a model, with an optional name (default: the model).
  - The request's `Model` is replaced by each entry's model.
  - It works anywhere a client does: the engine, `llm/structured`, evals.
- **When it moves on (`FallsBack`):** on rate limits, overload, timeouts, server and network errors, quota, auth, unknown models and inputs that are too long, since another model may not share any of these.
- **When it stops:** on `ErrInvalidRequest` (usually the caller's to fix), on errors that aren't `*llm.Error` (validation, a cancelled call), and when the context ends. `WithFallsBack` replaces the rule.
- **Cooldown:** an entry that failed is passed over for a minute (`WithCooldown`; longer if the provider's `Retry-After` asks for it), so later calls don't each fail on it first. Entries that are cooling down are still tried, last, rather than not at all. A success ends the cooldown.
- **Who answered:** `llm.Message.Origin` (new, saved in checkpoints and journals) is set to the entry that wrote each reply. The engine's `llm_call` event reports it as `origin`, and `WithOnSwitch` reports each move with its reason.
- **History for each entry:** before a request goes to an entry, assistant messages written by another entry go through `llm.Message.WithoutProviderState`:
  - thinking parts are dropped and tool-call signatures cleared, while text and tool calls carry over;
  - a message left with no parts is dropped;
  - messages without an `Origin` count as the first entry's, so a run started without a chain keeps its state for its own model.
- **Gemini:** a step whose tool calls carry no Gemini signature gets the stand-in signature on its first call, as Google documents. This fixes foreign history whether or not a chain is used.
- **When every entry fails:** the result is one `*llm.Error` listing every entry's failure. Its kind is the first retryable kind, if there is one, so the engine still keeps the run resumable; otherwise it's the last entry's kind. `RetryAfter` is the shortest wait any provider asked for.

## Consequences
- A run survives one provider's outage, quota or model retirement without waiting, and the events show which model answered.
- After a switch, the new model doesn't see the old model's reasoning; it sees the text and tool calls. That's the price of portability. Staying on one provider keeps it.
- Fingerprints include `Origin`, so a run replayed from its journal must be answered by the same entries. That's correct: a different model is a different run.
- The cooldown state lives on the `Fallback` value, not in a package variable. Hosts that want it shared across runs share the value.
- `auto` and the CLI don't build chains yet. A host builds one in code.

## Measurement
- **Tests:**
  - order and switches, every kind that moves on and every one that doesn't;
  - cancellation;
  - cooldown, including `Retry-After`, zero cooldown and entries cooling down being tried last;
  - the combined error;
  - history rewriting: own state kept, others' stripped, no `Origin` counts as the first entry's, empty messages dropped, the caller's messages untouched, no copy when nothing changes;
  - `NewFallback` validation;
  - an engine run reporting `origin` in the event and in the saved message;
  - Gemini's stand-in signature on unsigned steps only;
  - schema fixtures for `origin`;
  - a mutation pass: 32 of 32 caught, after it exposed three missing tests (a cooldown ending on success, no call once the context is cancelled, zero cooldown ignoring `Retry-After`).
- **Live (2026-12-26, synthetic prompts):**

  | Case | Result |
  |---|---|
  | Gemini makes the tool call, Groq gpt-oss-20b (Responses) answers after a forced switch | passes |
  | Groq makes the tool call (with a reasoning item), Gemini flash-lite answers after a forced switch | passes |
  | The same, with history stripping turned off | Gemini 400: the Groq reasoning item is not a valid thought signature |
  | The same, with Gemini's stand-in signature turned off | Gemini 400: function call missing a thought_signature |
  | Groq primary with a model that doesn't exist | falls back to Gemini on the first call, and the switch is reported |

## Revisit when
- The cascade lands (cheap model first, escalating on a failed check): it reuses `Origin` and the history rewriting.
- Hosts want chains from configuration: add them to `auto` and the CLI.
- A provider documents accepting another provider's reasoning in some form: keep it instead of dropping it.
