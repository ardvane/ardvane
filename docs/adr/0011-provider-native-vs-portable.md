# 0011. Provider-native vs portable features, starting with structured output

- **Status:** Accepted
- **Date:** 2026-12-26

## Context
Design principle 17: providers keep shipping harness features server-side, and Ardvane must not end up with capabilities that work on only one of them. M2 is where that policy is first applied. Structured output (a reply that is one JSON value matching a schema) is the first case: every major provider offers it, and no two do it the same way ([docs/learn/model-layer.md](../learn/model-layer.md)).

## Options
1. **Pass the schema through and trust the provider.** It's simple, but it fails with a 400 on providers or models without support, and "constrained" replies can still be invalid (unenforced keywords, truncation, refusal).
2. **Portable only:** schema in the prompt, then validate, then repair. It works everywhere, but gives up the reliability of constrained decoding where it exists.
3. **One interface, portable by default, native when the adapter reports support, always validated (chosen).**

## Decision
**The general policy, for every provider-side feature:**
- There's **one harness interface** per capability.
- Its **portable implementation works on every provider.**
- A **native implementation** sits behind the same interface and is used only when the adapter reports support.
- **Which one runs is a per-use option** (Auto, Portable, Native).
- **Native output is never trusted on its own**, where it can be checked.
- **If the provider refuses the native request as invalid, Auto falls back to portable once.** That covers a model too old for the feature, or a schema it won't compile. Native mode never falls back; it reports the error.
- Each milestone's evals measure both paths.

**Structured output under this policy:**
- **The interface:** `structured.Generate[T](ctx, client, request, options...)` returns a decoded `T`. The schema is inferred from `T` (`google/jsonschema-go`, already in the build through the MCP SDK and allowed only in `llm/structured`), or given with `WithSchema`.
- **Portable mode:**
  - the schema goes into the system prompt;
  - the reply is parsed (a Markdown code fence is tolerated), validated against the full schema and decoded;
  - an invalid reply is sent back with the validator's exact reason ("at /properties/price: … want number"), up to `DefaultRepairs` (2) times.
- **Native mode:**
  - `llm.Request.Output` carries the schema, and adapters that implement `llm.NativeOutput` send it in the provider's own field;
  - adapters without support refuse a request with `Output` instead of silently ignoring it.
- **What each adapter does:**
  - *Anthropic* sends `output_config.format`, after adapting the schema: objects closed, `oneOf` turned into `anyOf`, unsupported constraints dropped (validation still enforces them). Schemas it can't adapt without changing their meaning (`not`, objects with arbitrary keys) are refused before sending.
  - *Gemini* sends `responseMimeType` plus `responseJsonSchema`.
  - *OpenAI-compatible* servers send `response_format` json_schema with `strict: false` where the preset says the server supports it (OpenAI). DeepSeek (only `json_object`), Qwen and Ollama use portable mode until their support is verified.
- **No repair for these:** a reply cut off at the token limit (`ErrTruncated`) or refused (`ErrRefused`) gets its own error, because asking again wouldn't fix either.
- **Not together:** tools and an output format in one request are refused for now, because providers disagree on combining them.

## Consequences
- Typed results work on every provider today, with constrained decoding where it exists.
- **Live verification so far:** only Gemini and Ollama can be checked with the keys at hand. The Anthropic and OpenAI encodings follow their current reference docs and are covered by wire-format tests, but haven't been seen working live. The Auto fallback limits the damage if either is wrong.
- Adapters declare native support per model (`NativeOutput(model)`). The capability registry that followed (`llm.Describe`, `ModelInfo.Capabilities`) follows the same policy: what the provider reports at run time comes first, the host's own `ModelTable` goes on top, and anything neither knows stays **unknown**, never guessed. A limit that would overstate what a request can use is left unknown too (Ollama's trained context length, see [docs/learn/model-layer.md](../learn/model-layer.md)).

## Measurement
- **Unit tests** (scripted model) cover:
  - both modes and the fallback (once only, never in Native mode);
  - repairs (exact reasons, the limit, none);
  - truncation, refusal, fences, trailing text, empty replies, type mismatches, custom schemas, usage summed over attempts.
- **Wire tests per adapter** cover:
  - the exact request field and schema adaptation;
  - refusal before sending where the provider can't take the schema.
- **Live** (`TestLiveStructured`): extracting a ticket from an email in Portable and Auto modes. Results are added when the Gemini quota allows.
- An eval scenario comparing the two modes belongs with the agent-level use of structured output, later in M2.

## Revisit when
- A provider documents combining structured output with function calling in a way the others can match.
- Ollama's or Qwen's OpenAI-compatible `json_schema` support is verified (turn on the preset's `JSONSchemaOutput`).
- Measurements show native mode doesn't beat portable mode on a provider: then Auto should prefer portable there.
