# 0018. Images and PDFs as one media part, refused up front where the provider can't take them

- **Status:** Accepted
- **Date:** 2026-12-27

## Context
Agents get screenshots, photos of damaged goods, invoices and contracts. M2 asks for image and PDF inputs. Every provider takes them, each in its own shape:

| Provider | Image | PDF | By URL |
|---|---|---|---|
| Anthropic | `image` block with a `base64` or `url` source | `document` block, same sources | yes, both |
| Gemini | `inlineData` part (`mimeType`, base64 `data`) | the same | only files uploaded to Google (`fileData`), not web URLs |
| OpenAI Responses | `input_image` (data URL or URL) | `input_file` (`filename`, data URL) | images; PDFs not verified |
| Chat Completions | `image_url` part (data URL or URL) | `file` part, on OpenAI only | images |
| Groq | images on vision models (Qwen 3.8, through both APIs) | refused on both APIs | images |

The Groq rows were checked live on 2026-12-27.

Image formats are the same everywhere: PNG, JPEG, GIF and WebP.

## Options
1. **Separate image and document part types.** Two types to validate and encode for what is, to every adapter, a file with a MIME type.
2. **Provider file uploads (the Files APIs).** Smaller requests in long conversations, but a different API per provider, files to clean up, and state that lives outside the checkpoint. Worth adding later as an option.
3. **One `media` part, holding bytes or a URL, sent inline (chosen).**

## Decision
- **The type:** `llm.Media` holds `MIMEType` (one of `llm.MediaTypes()`) plus either `Data` (bytes, base64 in JSON) or an http(s) `URL`, and an optional `Name`. It sits in a `PartMedia` part.
  - Helpers: `llm.ImagePart`, `llm.PDFPart`, `llm.MediaPart`.
  - Media is allowed in user messages only, for now.
  - Validation rejects unknown types, both or neither source, and non-http URLs. The message schema has the same rules.
- **Each adapter sends media in its provider's shape** (the table above), keeping the part order of the message.
- **What a provider can't take is refused before sending,** as `ErrInvalidRequest`, with a message that says what to do instead. A clear message up front beats an opaque provider 400 after the bytes are uploaded:
  - **Gemini:** URLs. Download the file and pass the bytes.
  - **Chat Completions:** PDFs on servers without `Preset.PDFInput` (on for OpenAI only), and PDFs by URL.
  - **Responses:** PDFs with `WithPDFInput(false)` (pass that for Groq), and PDFs by URL.
- **Not gated on model capability.** `ModelInfo.Capabilities` has `ImageInput` and `PDFInput`, but most providers don't report them. A model without vision gets the provider's own error, as Groq's gpt-oss would.

## Consequences
- An agent can be given a screenshot or a contract with one line, on every provider, and the same message works after a model switch (ADR-0016) wherever the new provider takes it.
- Bytes are stored in checkpoints and journals and sent again on every call of a run, so long conversations with large files grow. A Files API option is the fix when that bites.
- Tool results can't carry images yet: a screenshot tool, needed by the browser profile, will need media in tool results.

## Measurement
- **Tests:**
  - validation of every rule, the base64 round trip and the schema fixtures;
  - each adapter's exact encoding of text, image bytes, image URL and PDF, in order;
  - every up-front refusal;
  - an engine run passing an image to the model and saving it in a file-store checkpoint byte for byte;
  - a mutation pass: 24 of 24 caught, after it exposed one missing test (a non-http URL with a host).
- **Live (`TestLiveMedia`, 2026-12-27):** a generated red square and a generated one-page PDF with a code word.

  | Provider and path | Image ("what colour?") | PDF ("what code word?") |
  |---|---|---|
  | Gemini flash-lite | "Red" | "PELICAN" |
  | Groq Qwen 3.8 27B, Chat Completions | "red" | refused up front (no `PDFInput`) |
  | Groq Qwen 3.8 27B, Responses | "Red" | refused up front with `WithPDFInput(false)`; without it, Groq's own 400 ("unsupported content types") |

- **Not verified live:** Anthropic and OpenAI (no keys yet), and URL sources on any provider.

## Revisit when
- Requests get large in long runs with files: add provider Files API uploads as an option.
- A tool needs to return a screenshot: allow media in tool results.
- Providers report vision support reliably: refuse media for models without it before sending.
