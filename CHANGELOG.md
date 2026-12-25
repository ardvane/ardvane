# Changelog

All notable changes are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/) (pre-1.0: minor versions may break the API).

## [Unreleased]

### Fixed
- Adapters no longer pass malformed tool calls from a provider to the agent: a missing or repeated call ID gets a fresh one, arguments that are not a JSON object are kept in `RawArguments` (the model is told and can retry), and a call without a name is rejected as a retryable server error. Found by fuzzing.
- Gemini: an empty `anyOf` in a tool schema is dropped instead of being sent as `null`, which Gemini rejects. Found by fuzzing.

### Added
- Repository foundation: MIT license, module `github.com/harnesscore/harnesscore`, CI (race tests on Go 1.27 and stable, vet, staticcheck, govulncheck, gitleaks), `make check`.
- Boundary checks as tests: no host-product names or imports, and a per-package allowlist for third-party dependencies.
- ADR-0001: build our own harness, borrow ideas and test cases from existing ones.
- `llm`: provider-neutral message, request and response types (text, tool calls, tool results, thinking with signatures), request validation, typed provider errors with retry classification.
- `llm/llmtest`: `Scripted`, a test client that plays scripted replies in order, records requests and fails when the script runs out.
- `schema`: embedded JSON Schemas; first schema `message.v1.json` with golden fixtures that the schema and the Go types must both accept (and both reject when invalid).
- Boundary checks: separate allowlist for test-only dependencies (`github.com/santhosh-tekuri/jsonschema/v6`).
- Provider adapters on plain `net/http`: `llm/anthropic` (Messages API), `llm/openaicompat` (Chat Completions; presets for OpenAI, DeepSeek, Qwen, Ollama) and `llm/gemini` (generateContent, with tool-schema cleaning and thought-signature round trips). Each lists models and maps provider errors to typed kinds. Anthropic always sends thinking blocks back with their text field, even when empty (the default display on current models); DeepSeek gets its reasoning back as `reasoning_content`, which it requires in thinking mode with tools; spend-limit and credit errors sent as 429 map to `ErrQuota`.
- `llm.PreferredModel` and `llm.ProbeModel` (one tiny real call with a timeout), and `llm.PriceTable` (passed in per use, never global; no prices shipped).
- `ToolCall.RawArguments` keeps a model's broken tool arguments so the agent can report them; `ErrQuota` separates exhausted quota/credit from retryable rate limits; `Request.Validate` rejects duplicate tool call IDs.
- `tools`: tool sources (`Source`, Go function tools via `Func`/`Typed`, `Static`, `Set` that rejects name clashes), risk levels that fail closed (unset or unknown means destructive), interceptors, and an `Executor` that runs consecutive read-only calls in parallel and everything else alone and in order, enforces per-tool timeouts even on tools that ignore their context, recovers panics, refuses tools that weren't offered and keeps internal error detail out of what the model sees.
- `tools/mcp`: MCP tools as a `tools.Source` over stdio, streamable HTTP or any SDK transport, on the official MCP Go SDK (ADR-0002); credentials travel in `_meta`, tools are destructive unless the host says otherwise, and the client advertises no capabilities.
- Engine core (ADR-0003): `harnesscore.Engine` runs the model ↔ tools loop with `Run`, `Resume` and `Cancel`. It saves a versioned checkpoint after every step and journals every model and tool call before its result is used, so a resumed run never repeats a finished call; a resumed run that no longer matches its journal fails instead of reusing results. Failed runs log and store their error. Truncated final replies, refusals and unknown stop reasons fail the run.
- Model-call retries with jittered exponential backoff, `Retry-After` support and a per-run retry budget; a per-tenant `Limiter` for runs, model calls and tool calls; costs from an engine-level `llm.PriceTable`.
- Events that double as the trace (spans with tokens, cost and duration; no message content), with `NewJSONLSink`, `MultiSink` and `SinkFunc`; `bus`, an in-process event bus that closes slow subscribers instead of blocking runs.
- `store/memstore` (in-memory checkpoints and journal) and `harnesstest`, conformance suites that any host store must pass.
- Schemas `checkpoint.v1.json`, `journal_entry.v1.json` and `event.v1.json`, with golden fixtures and a test that the engine's real output matches them.
- Boundary check: no exported package-level variables except sentinel errors (no global mutable state).
- Approvals and in-doubt calls (ADR-0004): destructive calls (and tools of unknown risk) need an `Approver`, which approves or rejects inline or suspends the run until `Engine.Decide`; decisions are stored with the run. Every tool call gets an idempotency key (`{run_id}-{seq}`, also sent to MCP servers in `_meta`). Write and destructive calls are journaled as started before they run, so a call cut off by a crash is noticed on resume: it runs again only if it is a read or its tool is `Idempotent`, otherwise the model is told its outcome is unknown.
- The default agent (ADR-0005): optional plan and report stages (`RunSpec.PlanPrompt`, `RunSpec.ReportPrompt`) and a `Validator` that sends a rejected answer back with feedback, up to `WithMaxFixes`. Budgets for tokens, cost, wall time and tool calls (`RunSpec.Budget`, `WithBudget`), summed over the whole run; wall time counts only time spent running and stops calls in progress, and a cost budget without a price is refused. Stuck detection (`WithStuckPolicy`): a model repeating the same calls with the same results is warned, then the run fails. New fail kinds `budget`, `stuck` and `validation`; events `stage_started`, `validated` and `stuck_warning`.
- Fuzz tests for every adapter's reply parsing (arbitrary status and body through the real `Chat` path) and for the Gemini schema cleaner; `make fuzz`. Dependabot for Go modules and GitHub Actions.
- Minimum Go is 1.27.5, so harnesscore can't be built with a Go that lacks the current standard-library security fixes (1.27.5 fixes GO-2026-7038, -7049, -7051 and -7052 in `encoding/json` and `net/http`).
- Opt-in live tests (`go test -tags=live ./llm/`), skipped unless a provider key is set or Ollama is running.
