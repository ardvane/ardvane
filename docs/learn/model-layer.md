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

## Sources

- Anthropic: [structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs), [schema rules](https://platform.claude.com/docs/en/build-with-claude/structured-outputs/schema-rules), [List Models](https://platform.claude.com/docs/en/api/models/list)
- OpenAI: [structured outputs guide](https://developers.openai.com/api/docs/guides/structured-outputs), [Chat Completions reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
- Google: [Gemini API generateContent reference](https://aistudio.google.com/api-reference/generate-content), [structured output](https://aistudio.google.com/docs/structured-output)
- DeepSeek: [JSON mode](https://api-docs.deepseek.com/guides/json_mode)
- Ollama: [structured outputs](https://docs.ollama.com/capabilities/structured-outputs); `/api/show` behaviour checked against a local Ollama on 2026-12-26
