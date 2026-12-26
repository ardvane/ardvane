# 0012. Stream under the hood to detect stalled providers

- **Status:** Accepted
- **Date:** 2026-12-26

## Context
A stalled provider call is noticed only when the call's deadline runs out. With the defaults (`DefaultModelTimeout` 10 minutes, 3 attempts) that's up to 30 minutes, which is FounderStack's old "120 s × 3" stall bug at a larger scale. With non-streamed replies, a shorter timeout can't fix it without killing healthy long replies from reasoning models ([docs/learn/model-layer.md](../learn/model-layer.md)).

## Options
1. **A shorter call timeout.** It's simple, but it breaks long healthy replies.
2. **Probing a model before each run.** It catches dead models, but not stalls in the middle of a run.
3. **Reading the reply as a stream and watching it, while `Chat` still returns the complete reply (chosen).**

## Decision
- **`httpx.Stream`** reads server-sent events and enforces two limits (`StreamLimits`):
  - **Start** (default 30 s): the response headers must arrive.
  - **Idle** (default 60 s): the longest silence once the first event has arrived. Every byte resets it, keep-alives included.
  - Exceeding either is an `*llm.Error` of kind `timeout`, so the retry policy handles it like any other temporary failure.
  - **Before the first event, only the call's own deadline applies**, because a model may legitimately think for minutes there.
- **The adapters assemble the stream into the same wire response the non-streamed path decodes,** so tool-call parsing, thought signatures, usage and stop reasons share one tested decoder:
  - **OpenAI-compatible:** `stream: true` plus `include_usage`; deltas are joined and tool calls rebuilt by index.
  - **Gemini:** `streamGenerateContent?alt=sse`; parts are kept exactly as received, so signatures are preserved, and the last usage totals win.
- **Streaming is off by default per adapter** (`WithStreaming`, `WithStreamLimits`). It's turned on for a provider (in `auto` and so the CLI) only after it has been seen working live against that provider.
- **Anthropic streaming follows in its own change.** It can only be checked against the docs until a key is available.

## Consequences
- A stall mid-reply fails in about a minute instead of up to 30. A server that never starts answering fails in 30 seconds.
- A model that hangs **before** its first token is still bounded only by the call deadline. The docs say so plainly instead of claiming otherwise.
- This is the base for real streaming (showing text as it arrives), a later M2 item. The events are already parsed.

## Measurement
- **`httpx` stream tests** (short timings) cover:
  - parsing (multi-line data, comments, CRLF, `[DONE]`, a final event without a blank line);
  - a late start, and a stall mid-stream;
  - no false stall while thinking, with keep-alives, or on a long healthy reply;
  - caller cancellation and deadlines, handler errors, the size limit.
- **Adapter tests** cover:
  - text, reasoning and usage assembled from chunks;
  - tool calls arriving in pieces, interleaved and out of order;
  - signatures surviving the next turn;
  - error statuses, errors mid-stream, malformed events, blocked prompts, truncation, stalls.
- **Mutation checks:** 24/24.
- **Live, Ollama (llama3.2, 2026-12-26):** the live conformance tests pass with streaming on (`ARDVANE_LIVE_STREAM=1`): a plain reply with usage reported (Ollama honours `include_usage`), a full tool loop across two turns, and the unknown-model error. Streaming is now on for Ollama in `auto`, and so in the CLI.
- **Live, Gemini:** pending the free-tier quota; streaming stays off for Gemini in `auto` until it passes.

## Revisit when
- A provider sends nothing during long thinking **and** offers a keep-alive option: turn it on, and bound the thinking phase too.
- Live runs show the 60 s idle default is too tight for some provider: make it per provider.
