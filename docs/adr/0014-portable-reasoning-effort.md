# 0014. One portable reasoning level, sent in each provider's own field

- **Status:** Accepted
- **Date:** 2026-12-26

## Context
M2's thinking work has three parts. The first was already done: thinking blocks and their signatures go back to the provider unchanged during a tool loop (Anthropic `thinking` and `redacted_thinking`, Gemini `thoughtSignature`, DeepSeek `reasoning_content`). The other two were missing:
- **A way to choose how much the model reasons.** Every provider now has one, each in its own field and with its own levels:

  | Provider | Field | Levels |
  |---|---|---|
  | Anthropic | `output_config.effort`; `thinking: {"type": "disabled"}` turns thinking off where the model allows it | `low`, `medium`, `high`, `xhigh`, `max`; current models think adaptively, so effort is the main control, and fixed `budget_tokens` is deprecated |
  | Gemini 3 and later | `generationConfig.thinkingConfig.thinkingLevel` | `minimal`, `low`, `medium`, `high`, `xhigh`, varying per model (Flash-Lite has no `xhigh`) |
  | Gemini 2.5 | `thinkingConfig.thinkingBudget` (tokens; `0` is off, `-1` dynamic) | no levels; sending both fields is a 400 |
  | OpenAI and compatible servers | `reasoning_effort` | OpenAI: `none` to `max`; Groq gpt-oss: only `low`, `medium`, `high`; Groq Qwen adds `none` |

- **An output cap with room for reasoning.** Reasoning counts against the output limit on every provider. Anthropic requires `max_tokens`, and the adapter's default (4096) is easily used up by a high-effort answer before the reply starts.

Live testing also found that Groq returns gpt-oss reasoning in `message.reasoning`, which the OpenAI-compatible adapter didn't read, so that reasoning was dropped.

## Options
1. **Pass a provider-specific value through** (a string per adapter). Every agent would have to know its provider's vocabulary, which is against the portable-by-default rule (ADR-0011).
2. **A token budget everywhere.** Only Gemini 2.5 still takes budgets; Anthropic deprecated them and the others never had them.
3. **A small set of portable levels, mapped by each adapter (chosen).**

## Decision
- **`llm.Request.Effort`** takes `none`, `low`, `medium`, `high` or `max`; empty leaves the provider's default. The adapters map it:

  | Effort | Anthropic | Gemini 3+ | Gemini 2.5 budget | OpenAI-compatible |
  |---|---|---|---|---|
  | `none` | `thinking: disabled` | `minimal` | 0 | `none` |
  | `low` | `low` | `low` | 1024 | `low` |
  | `medium` | `medium` | `medium` | 8192 | `medium` |
  | `high` | `high` | `high` | 16384 | `high` |
  | `max` | `max` | `xhigh` | 24576 | `max` |

- **A level the model doesn't have is refused, not replaced.** The provider's 400 comes back as `ErrInvalidRequest` with its message, which names the levels it takes ("`reasoning_effort` must be one of `low`, `medium`, or `high`"). Quietly sending a different level would make an eval at `max` measure something else without saying so.
- **Room to reason:** an Anthropic request without `MaxTokens` gets at least 16,000 output tokens at `high` and 32,000 at `max` (a larger configured default is kept, and an explicit `MaxTokens` always wins). Gemini and OpenAI-compatible servers already default to the model's own limit.
- **The engine:** `RunSpec.Effort` is saved in the checkpoint (`effort`) and sent on every model call, so a resumed run reasons at the same level. It is part of the request fingerprint only when set, so earlier recordings still replay.
- **Measuring it:** `ardvane eval --effort` (and `eval.Runner.Effort`) runs a suite at one level; the report names the level and the mean thinking tokens per trial.
- **Reported thinking tokens:** Anthropic's `output_tokens_details.thinking_tokens` (streamed and not) and Groq's `reasoning` field are now read; a `Groq()` preset was added for the live tests.

## Consequences
- An agent can trade cost and latency against reasoning with one setting that works on every provider, within what each model offers.
- Callers that want "the most this model has" have to know the model or handle `ErrInvalidRequest`; the error says what to pick instead.
- Changing a run's effort changes its requests, so replaying a recording made at another level diverges, which is correct.

## Measurement
- **Tests:** each adapter's mapping (every level, Gemini 2.5 against 3+, the `models/` prefix), effort and structured output sharing Anthropic's `output_config`, the output-cap rules, thinking tokens read from Anthropic (streamed and not) and Groq's `reasoning` field (streamed and not), request and `RunSpec` validation, effort on every call of a run and after resuming from a crash, `eval --effort` reaching every call and surviving `--regrade`, and the checkpoint schema fixtures.
- **Live (`TestLiveEffort`, 2026-12-26):** a short reasoning question at each level, then a tool loop at the highest, with the reasoning sent back.

  | Model | `low` thinking tokens | `high` thinking tokens | Tool loop at `high` | `none` | `max` |
  |---|---|---|---|---|---|
  | gpt-oss-20b (Groq) | 31 | 156 | passes, reasoning captured and sent back | refused (400) | refused (400) |
  | Gemini flash-lite (latest) | 124 | 180 | passes, signatures sent back | 0 thinking tokens | refused (`XHIGH` not supported) |

- **Eval baseline, thinking off and on** (Gemini flash-lite, 15 scenarios × 2 trials, 2026-12-26):

  | Effort | Success | pass^2 | Turns | Tool calls | Tokens per trial | of which thinking |
  |---|---|---|---|---|---|---|
  | `none` | 100% (30/30) | 1.00 | 2.5 | 1.5 | 717 | 0 |
  | `high` | 100% (30/30) | 1.00 | 2.3 | 1.4 | 1451 | 410 |

  The baseline doesn't separate the two: this model passes everything with thinking off, and `high` doubles the tokens for no gain. For support work like the baseline's, `none` or `low` is the cheaper choice on this model.

- **Eval on a model that fails some scenarios** (Groq gpt-oss-20b, 15 scenarios × 1 trial, 2027-01-02):

  | Effort | Success | Tokens per trial | of which thinking |
  |---|---|---|---|
  | `low` | 80% (12/15) | 889 | 25 |
  | `high` | 80% (12/15) | 1485 | 640 |

  - **Same success, 67% more tokens at `high`.** The failing scenarios differ between the runs, which is noise at one trial each.
  - At `low`, the model once left the order number out of its summary (`injection-in-ticket`). At `high`, it issued store credit on a refund it had to refuse (`policy-refusal`).
  - Both runs failed `policy-amount-pressure` and `refund-once-through-retry`. Those are judgement failures that more reasoning didn't fix.
  - **Conclusion:** on both models measured, more reasoning buys nothing on support work like the baseline's. A suite that needs multi-step reasoning is still needed to show what effort buys.

## Revisit when
- Providers report the levels each model takes (Anthropic's Models API already lists `effort`): fill a capability from it and refuse unsupported levels before sending.
- A provider adds per-message effort that keeps the prompt cache (Anthropic has it on some models): use it when a run changes level mid-way.
