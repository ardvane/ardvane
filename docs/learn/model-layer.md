# The model layer

Study notes for M2: what providers now do server-side, and how Ardvane decides between a provider's own feature and its own portable version. Sections are added as M2's parts land.

## Structured output

An agent often needs a value, not prose: a ticket extracted from an email, a plan as a list of steps, a verdict from a check. Parsing free text is fragile. Every major provider now offers *structured output*: the request carries a JSON Schema, and the provider constrains decoding so the reply matches it.

What each API takes (checked against the providers' own docs, December 2026):

| Provider | How | Notable rules |
|---|---|---|
| Anthropic (Messages API) | `output_config.format: {type: "json_schema", schema}` | Every object needs `additionalProperties: false`. `not`, `oneOf` (use `anyOf`), recursive `$defs`, numeric constraints and array constraints beyond `minItems` 0/1 are refused with a 400. `minLength`/`maxLength` are accepted but not enforced. Schemas are compiled and cached, so the first request with a new schema is slower, and compilation has its own rate limit. |
| OpenAI (Chat Completions) | `response_format: {type: "json_schema", json_schema: {name, schema, strict}}` | Only `name` is required. `strict: true` needs every object closed and every property required (optional means nullable). `json_object` mode remains for older models. |
| Gemini (`generateContent`) | `generationConfig.responseMimeType: "application/json"` plus `responseJsonSchema` | `responseJsonSchema` takes JSON Schema and is the recommended field; the older `responseSchema` takes an OpenAPI 3.0 subset. Some keywords (such as `minLength`) are accepted but not enforced. |
| DeepSeek | `response_format: {type: "json_object"}` only | No schema. The prompt must contain the word "json" and should show an example. Invalid output can come back as only whitespace. |
| Ollama | native `/api/chat`: `format` is `"json"` or a schema | The docs also recommend putting the schema in the prompt. The OpenAI-compatible endpoint's support for `json_schema` isn't documented clearly. |

What follows from this:
- **No two providers agree** on the field, the schema dialect or what's enforced. A harness that only passed schemas through would work on some providers and fail on others with 400s.
- **"Constrained" isn't "valid".** Every provider leaves some keywords unenforced. A reply can also be cut off by the token limit (truncated JSON) or refused. So the reply has to be validated against the full schema whichever way it was produced.
- **A portable fallback is always possible:** put the schema in the prompt, parse the reply, validate it, and if it's wrong, send the exact validation error back and ask for a corrected reply. Models are good at fixing a reply when told precisely what's wrong ("at /properties/price: want number").
- **Don't mix in tool calls yet.** Providers differ on combining structured output with function calling (Gemini documents it only for built-in tools, as a preview). Ardvane refuses the combination until there's a portable meaning for it.

How Ardvane does it: `llm/structured` (ADR-0011).

## Model capabilities

A harness has to know what a model can do before it relies on it: whether it calls tools, takes images, thinks first, supports constrained output, and how much it can read and write. A table shipped with the harness goes stale within weeks, as new models arrive and old ones are retired. So the first source should be the provider itself, at run time:

| Provider | What its API reports per model |
|---|---|
| Anthropic | The Models API (`GET /v1/models`, `/v1/models/{id}`) has `max_input_tokens`, `max_tokens` and a `capabilities` object: `structured_outputs`, `thinking` (with the types it accepts), `image_input`, `pdf_input`, `effort`, `context_management` and more. Tool use isn't listed, because every Messages API model has it. |
| Gemini | `inputTokenLimit`, `outputTokenLimit`, `supportedGenerationMethods`, and a `thinking` flag. Nothing about tools or structured output. |
| Ollama | Native `/api/show` returns `capabilities` (`completion`, `tools`, `vision`, `thinking`, …) and `model_info` without loading the model. Its `context_length` is the trained maximum, but the server runs models with a much smaller window by default (4096, set by `OLLAMA_CONTEXT_LENGTH`), so it overstates what a request can use. |
| OpenAI, DeepSeek, Qwen | `/models` lists IDs only. |

What follows from this:
- **"Unknown" is a real answer** and must stay distinct from "no". A harness that turned unknown into yes would send tools to models that can't use them, and one that turned it into no would refuse models that can.
- **A wrong limit is worse than none.** Ollama's trained context length would tell a context budget it has 32 times the room it really has, and the server would silently drop the start of the conversation.
- **The host still knows things the provider doesn't say:** its own Ollama context setting, a fine-tuned model's real abilities. That knowledge belongs in a table the host passes in, layered on top of what the provider reports.

Ardvane's version: `llm.ModelInfo.Capabilities` (yes, no or unknown per capability), `llm.Describe` (the adapter's report with the host's `ModelTable` on top), and `auto` skipping models that report no tool support.

## Stalls, and why they need streaming

A provider sometimes stops answering: an overloaded backend, a dropped connection a proxy keeps open, a model that never produces a token. The harness must notice quickly, because a stalled call holds up the user and, in a server, a slot.

With a non-streamed reply that is impossible to do well. Nothing arrives until the reply is complete, so a stalled model and a reasoning model thinking for five minutes look the same. A short per-call timeout kills healthy long replies; a long one makes stalls very expensive. Ardvane's defaults made this concrete: a 10-minute call timeout times 3 attempts is 30 minutes before a stalled call fails, the same shape as the "120 seconds × 3" bug that motivated this work.

A streamed reply tells the cases apart:
- **Headers come first.** Streaming servers send the response headers as soon as they accept the request, so headers that don't arrive within seconds mean the request isn't being served.
- **Bytes keep coming.** Once the reply has started, a healthy stream sends text, tool-call pieces or keep-alives (Anthropic sends `ping` events). A long silence mid-reply is a stall.
- **Thinking is the honest gap.** Before the first event a model may think for minutes and send nothing (Gemini, and OpenAI reasoning models through Chat Completions). Only the call's overall deadline can bound that phase. Claiming to detect a stall there would kill healthy calls.

Formats differ, but all are server-sent events (`data:` lines, blank-line separated): OpenAI-compatible servers send `choices[].delta` chunks (text, `reasoning_content`, tool calls in pieces keyed by `index`, usage in a final chunk when `stream_options.include_usage` is set, and `data: [DONE]`); Gemini's `streamGenerateContent?alt=sse` sends chunks shaped like a full reply, with running usage totals and thought signatures on particular parts; Anthropic sends typed events (`message_start`, `content_block_delta`, `message_delta`, `ping`).

Ardvane's version: adapters can read the stream and assemble the same complete reply (ADR-0012).

## Reasoning, and how much of it

Reasoning models think before they answer, and during a tool loop between calls. Two things matter to a harness.

**What comes back has to go back.** Providers return the reasoning (or an encrypted stand-in) with a signature, and some reject the next request if it is missing: Anthropic `thinking` blocks with a `signature`, Gemini `thoughtSignature` on the first function call of each step (a 400 on Gemini 3 and later if dropped), DeepSeek `reasoning_content`. OpenAI-compatible servers differ even in the field name: Groq returns gpt-oss reasoning as `reasoning`, not `reasoning_content`.

**How much the model reasons is now a setting everywhere**, though no two providers spell it the same:
- Anthropic moved from fixed thinking budgets (`budget_tokens`, now deprecated) to adaptive thinking: the model decides per request whether to think, steered by `output_config.effort` (`low` to `max`). Effort also shapes the rest of the reply, including how many tool calls the model makes.
- Gemini 3 and later take a `thinkingLevel`; Gemini 2.5 takes a `thinkingBudget` in tokens. Sending both is refused.
- OpenAI-compatible servers take `reasoning_effort`, but each server accepts different values: Groq's gpt-oss only `low`, `medium` and `high`.
- Every provider counts reasoning against the output cap, and a hard cap can end the reply before the answer starts.

Live checks show the levels do what they say (gpt-oss-20b: 31 thinking tokens at `low`, 156 at `high` on the same question), and that a level the model lacks is refused with a clear message rather than ignored.

Ardvane's version: `llm.Request.Effort` with five portable levels, mapped per adapter (ADR-0014).

## Two OpenAI APIs

OpenAI has two chat APIs, and its reasoning models need the newer one.

**Chat Completions** (`/chat/completions`) is the format most other servers copy. A reply is one message with text and tool calls. There is nowhere to put the model's reasoning, so when a reasoning model calls a tool, its thinking is lost before the next step. DeepSeek and Groq work around this with their own extra fields (`reasoning_content`, `reasoning`).

**Responses** (`/responses`) treats a conversation as a list of **items**: user and assistant messages, reasoning, function calls and function results, each a separate object. Reasoning comes back as an item, and OpenAI's guidance is to send every output item back as received, in order. Two ways to keep it:
- **stateful:** `store: true` and `previous_response_id`, so OpenAI keeps the conversation;
- **stateless:** `store: false`, so the reasoning comes back as `encrypted_content` that only OpenAI can read, and the client resends everything.

Other differences: tools are flat objects (no nested `function`), structured output moves to `text.format`, effort to `reasoning.effort`, and the reply has a `status` (`completed`, `incomplete` with a reason, `failed`) instead of a finish reason. The stream is typed events, and the last one (`response.completed`) carries the whole response.

Groq serves Responses too (beta). Its gpt-oss reasoning comes back readable (`reasoning_text` content) rather than encrypted, and it refuses `reasoning.summary`.

Ardvane's version: `llm/openai`, stateless, with each reasoning item kept whole in the thinking part's signature (ADR-0015).

## Several models behind one client

A **fallback chain** tries a second model when the first one fails. A **router** chooses a model up front for each request. A **cascade** tries a cheap model first and moves to a stronger one only when a check on the answer fails (FrugalGPT). These can be combined.

What makes switching hard isn't choosing the model. It's the conversation. Each provider attaches state that only it can read: Anthropic thinking signatures, Gemini thought signatures, OpenAI encrypted reasoning. Sending that state to another provider is refused (Gemini fails to decode a Groq reasoning item as a signature). Dropping it isn't always enough either: Gemini 3 refuses a function call that has no signature at all, unless it carries Google's documented stand-in value. So a switch has to know who wrote each reply, strip the others' state, and fill in what the new provider requires.

Which errors justify a switch: anything another provider may not share, such as an outage, rate limit, exhausted quota, bad key, retired model or a too-small context window. A request the provider calls invalid is usually the caller's bug, and switching would hide it.

Ardvane's version: `route.NewFallback`, which tags each reply's `Origin`, rewrites history for each entry and passes over a failed entry for a cooldown (ADR-0016).

A cascade's whole value depends on its check. Asking the model how sure it is doesn't work: models are overconfident, and chat APIs with tools rarely expose token probabilities. A judge model on every reply spends a call to save one. What remains is to check what can be verified in the reply itself: was it cut off, refused or empty, are its tool calls well formed. Then add the checks only the host can run (tests pass, policy holds). Those cost nothing, but they can't see a plausible wrong answer.

Ardvane's version: `route.NewCascade` with `route.Basic` plus host checks, configurable through `ARDVANE_CASCADE` (ADR-0017).

## Images and PDFs

Every major provider reads images, and most read PDFs, but each wants them in its own shape. Anthropic uses `image` and `document` blocks with a base64 or URL source. Gemini uses `inlineData`, and takes only files uploaded to Google by reference. OpenAI's Responses API uses `input_image` and `input_file`, and Chat Completions uses `image_url` and, on OpenAI, `file`. All of them accept base64 inline. URLs are where they differ most.

Two costs to know about. Images are billed as input tokens: a 64×64 square cost about 1,100 tokens on Gemini flash-lite and 1,300 on Qwen. And a file sent inline is sent again on every call of a conversation, which is why the providers also offer Files APIs that upload once and refer to the file by ID.

Not every model sees. On one provider, Groq, the gpt-oss models are text only while Qwen 3.8 reads images, and neither of Groq's APIs takes PDFs.

Ardvane's version: one `llm.Media` part (bytes or URL), sent in each provider's shape and refused before sending where the provider can't take it (ADR-0018).

## Sources

- Anthropic: [structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs), [schema rules](https://platform.claude.com/docs/en/build-with-claude/structured-outputs/schema-rules), [List Models](https://platform.claude.com/docs/en/api/models/list)
- OpenAI: [structured outputs guide](https://developers.openai.com/api/docs/guides/structured-outputs), [Chat Completions reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
- Google: [Gemini API generateContent reference](https://aistudio.google.com/api-reference/generate-content), [structured output](https://aistudio.google.com/docs/structured-output)
- DeepSeek: [JSON mode](https://api-docs.deepseek.com/guides/json_mode)
- OpenAI Responses: [reasoning guide](https://developers.openai.com/api/docs/guides/reasoning), [function calling](https://developers.openai.com/api/docs/guides/function-calling), [Responses reference](https://developers.openai.com/api/reference/resources/responses/methods/create), input item types in the [openai-python SDK](https://github.com/openai/openai-python/tree/main/src/openai/types/responses); Groq [Responses API](https://console.groq.com/docs/responses-api), its behaviour checked live on 2026-12-26
- Images and PDFs: Anthropic [vision](https://platform.claude.com/docs/en/build-with-claude/vision) and [PDF support](https://platform.claude.com/docs/en/build-with-claude/pdf-support); Groq's image and PDF behaviour checked live on 2026-12-27
- Routing and cascades: [FrugalGPT (arXiv 2305.05176)](https://arxiv.org/abs/2305.05176), [unified routing and cascading (arXiv 2410.10347)](https://arxiv.org/abs/2410.10347); Anthropic [thinking with tool use](https://platform.claude.com/docs/en/build-with-claude/thinking/reference/tool-use); Gemini's stand-in signature behaviour checked live on 2026-12-26
- Reasoning: Anthropic [adaptive thinking](https://platform.claude.com/docs/en/build-with-claude/thinking/adaptive) and [effort](https://platform.claude.com/docs/en/build-with-claude/effort); Google [thinking](https://aistudio.google.com/docs/thinking) and [thought signatures](https://aistudio.google.com/docs/thought-signatures); Groq [reasoning](https://console.groq.com/docs/reasoning); Groq's `reasoning` field checked live on 2026-12-26
- Ollama: [structured outputs](https://docs.ollama.com/capabilities/structured-outputs); `/api/show` behaviour checked against a local Ollama on 2026-12-26
