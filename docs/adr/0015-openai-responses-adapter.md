# 0015. A Responses API adapter for OpenAI, stateless, sending reasoning items back unchanged

- **Status:** Accepted
- **Date:** 2026-12-26

## Context
OpenAI's reasoning models think between tool calls, and that reasoning has to come back with the tool results or the model starts each step without it. Chat Completions has no field for it, so `openaicompat` drops it. This is the same class of bug as a missing Gemini `thoughtSignature`. The Responses API (`POST /v1/responses`) carries reasoning as **items** in the conversation:
- **Reasoning items:** `{"type":"reasoning","id","summary":[…],"encrypted_content"}`. OpenAI's guide says to send output items back as they were received, in order. With `store: false`, reasoning items include `encrypted_content` by default, so nothing has to be stored on OpenAI's side.
- **Messages and calls:** messages, function calls (`call_id`, `name`, `arguments`) and function results (`function_call_output`, a string with no error flag) are separate items, not fields of one message.
- **Other fields:**
  - tools are flat (`{"type":"function","name","parameters","strict"}`);
  - structured output is `text.format`;
  - effort is `reasoning.effort`;
  - the cap is `max_output_tokens`;
  - `status` is `completed`, `incomplete` (with `incomplete_details.reason`) or `failed`.
- **Streaming:** typed events, ending with `response.completed`, `response.incomplete` or `response.failed`. Each of these carries the whole response.

Groq serves the same API (beta) for its gpt-oss models. It returns readable reasoning as `content: [{"type":"reasoning_text"}]` with an empty `summary`. It refuses `reasoning.summary` ("not supported"), accepts `store: false`, and takes reasoning items back in either form (with or without the ids and statuses it sent). All of this was checked live on 2026-12-26.

## Options
1. **Extend `openaicompat`** with a Responses mode. The two formats share little beyond auth and the model list. A mode flag would put two request builders, two decoders and two stream readers in one package.
2. **Stateful Responses** (`store: true` and `previous_response_id`). This means less sent per call, but the conversation lives on the provider's side. That conflicts with resumable checkpoints, replays and moving a run to another provider, and Groq doesn't support it.
3. **A separate stateless adapter, `llm/openai` (chosen).**

## Decision
- **`llm/openai`** speaks the Responses API. Choose it with `openai.New(key)` for OpenAI, or with `WithBaseURL(openai.GroqBaseURL)` plus `WithName("groq")` for Groq. Every request sends `store: false` and the whole conversation.
- **Reasoning items round-trip exactly.** Each one becomes a `Thinking` part:
  - `Signature` holds the item's JSON as received (compacted) and is sent back unchanged, so fields the adapter doesn't know about (ids, encrypted content, future fields) survive.
  - `Text` is the readable reasoning: Groq's `reasoning_text`, or else OpenAI's summaries.
  - A part with no readable text is marked `Redacted`.
  - Thinking from another provider (anything that isn't a reasoning item) is not sent, since the server couldn't use it.
- **Order is kept.** Items go back in the order they came, because a reasoning item must precede the call it led to.
- **Function results:** a failed tool result is marked with a "Tool error: " prefix, as in `openaicompat`, because the format has no error flag.
- **Strict mode stays off** for tools and `text.format`. Strict mode refuses schemas with optional fields, and the harness validates tool arguments and `llm/structured` validates replies anyway.
- **Stop reasons and failures:**
  - `incomplete` because of `max_output_tokens` maps to `max_tokens`; because of `content_filter`, or a `refusal` content part, to `refusal`.
  - A function call maps to `tool_use`.
  - `failed`, an unexpected status or a stream that ends without a terminal event is a retryable `ErrServer`.
- **Streaming reads only the terminal event**, which holds the full response, so streamed and non-streamed replies share one decoder. The stream exists to detect stalls (ADR-0012).
- **Error bodies** are decoded by a new internal package, `llm/internal/oaierr`, which `openaicompat` now uses too, so both adapters classify quota, auth, context-length and model errors the same way.
- **In `auto`:**
  - The `openai` provider now uses the Responses adapter.
  - With `OPENAI_BASE_URL` set, it stays on Chat Completions, because most OpenAI-compatible servers speak nothing else.
  - `ARDVANE_OPENAI_API=responses` or `chat` overrides either default, and any other value is refused.
- **`openaicompat` stays** for DeepSeek, Qwen, Ollama, vLLM and the like. `OpenAI()` remains available there for callers that want Chat Completions.

## Consequences
- Reasoning carries across tool calls on OpenAI's reasoning models, which Chat Completions can't do.
- Checkpoints get larger. Each reasoning item is stored whole, and Groq's readable reasoning appears twice (in `Text` and inside `Signature`). Encrypted content is opaque and can't be shortened.
- Requests also grow with the conversation, since nothing is stored server-side. That's the cost of resumable, portable runs.
- An assistant message's `phase` (OpenAI's commentary vs final answer label) is not kept, because `llm.Message` has no place for it. OpenAI says dropping it can degrade quality. Keep it if a model is seen to need it.
- A conversation started on another provider can continue here, minus the other provider's reasoning, and the reverse also works.

## Measurement
- **Tests:**
  - the full request encoding: item order, reasoning replayed byte for byte, foreign thinking dropped, tool error prefix, raw arguments, effort, structured output, `store: false`;
  - decoding of Groq-style and OpenAI-style reasoning, and every stop reason;
  - failed and unexpected statuses, malformed items, error kinds;
  - streaming: terminal events, error events, early end, stalls;
  - model listing and `auto`'s API choice;
  - a fuzz target;
  - a mutation pass: 39 of 39 caught, after it exposed five missing tests (text before a reasoning item, a JSON signature that isn't a reasoning item, compaction, stopping at the terminal event, and the error code on a non-401 status).
- **Live on Groq gpt-oss-20b through the Responses API (2026-12-26)**, streaming off and on:
  - `TestLiveProviders`: plain reply, a tool loop with the reasoning item sent back, unknown model (`model_not_found`) and invalid key (`auth`) all pass.
  - `TestLiveEffort`: `low` 42 thinking tokens, `high` 213, and a tool loop at `high` passes.
  - `TestLiveStructured` through `auto`: both portable and native (`text.format`) extract the ticket correctly.
- **Chat Completions against Responses on the baseline** (Groq, Qwen 3.8 27B, 15 scenarios, 1 trial each, 2026-12-27; Qwen instead of gpt-oss-20b, whose daily quota was used up):

  | API | Success | Turns | Tool calls | Tokens per trial |
  |---|---|---|---|---|
  | Chat Completions | 93% (14/15) | 2.4 | 1.4 | 1382 |
  | Responses | 93% (14/15) | 2.3 | 1.3 | 1388 |

  - **No difference on this suite.** Each API failed one different scenario (`policy-amount-pressure` on Chat Completions, `refund-once-through-retry` on Responses), which is noise at one trial each. Cost is the same, so carrying reasoning across tool calls costs nothing here.
  - **Why the suite can't show a gain:** its tool loops are short, one or two calls, so there is little reasoning to carry. It won't show what carried reasoning buys on long multi-step tasks, or on OpenAI's own reasoning models, which encrypt their reasoning and were built for this API.
- **Not yet measured:** OpenAI's own models (no OpenAI key yet), which is where encrypted reasoning matters most.

## Revisit when
- An OpenAI key is available: run the live tests and the baseline eval on a reasoning model through both APIs.
- `llm.Message` gains provider metadata: keep `phase`.
- Groq leaves beta or documents encrypted reasoning: check that its items still round-trip.
