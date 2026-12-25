# Changelog

All notable changes are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/) (pre-1.0: minor versions may break the API).

## [Unreleased]

### Added
- Contribution flow: branches named `feature/`, `bugfix/`, `fix/`, `docs/`, `chore/` or `release/` (checked by a `branch-name` workflow), a pull request template, and a "Branches and pull requests" guide in CONTRIBUTING.

## [0.1.0] - 2026-12-25

The first public release.

### Changed
- The project is renamed from harnesscore to **Ardvane** (ADR-0009): module `github.com/ardvane/ardvane`, command `ardvane`, project folder `.ardvane/`, environment variables `ARDVANE_*`. Nothing was released under the old name.
- A model call that still fails after its retries with a temporary error (rate limit, overload, timeout, server or network error) no longer fails the run: the run is saved and `Run`/`Resume` return `ErrProviderUnavailable`, so it can be resumed when the provider is back (ADR-0008). Errors waiting won't fix (bad key, no credit, unknown model) still fail it. Found by live testing on Gemini's free tier, where a 58-second rate-limit wait cost a whole session.

### Fixed
- Adapters no longer pass malformed tool calls from a provider to the agent: a missing or repeated call ID gets a fresh one, arguments that are not a JSON object are kept in `RawArguments` (the model is told and can retry), and a call without a name is rejected as a retryable server error. Found by fuzzing.
- Gemini: an empty `anyOf` in a tool schema is dropped instead of being sent as `null`, which Gemini rejects. Found by fuzzing.

### Added
- Repository foundation: MIT license, module `github.com/ardvane/ardvane`, CI (race tests on Go 1.27 and stable, vet, staticcheck, govulncheck, gitleaks), `make check`.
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
- Engine core (ADR-0003): `ardvane.Engine` runs the model ↔ tools loop with `Run`, `Resume` and `Cancel`. It saves a versioned checkpoint after every step and journals every model and tool call before its result is used, so a resumed run never repeats a finished call; a resumed run that no longer matches its journal fails instead of reusing results. Failed runs log and store their error. Truncated final replies, refusals and unknown stop reasons fail the run.
- Model-call retries with jittered exponential backoff, `Retry-After` support and a per-run retry budget; a per-tenant `Limiter` for runs, model calls and tool calls; costs from an engine-level `llm.PriceTable`.
- Events that double as the trace (spans with tokens, cost and duration; no message content), with `NewJSONLSink`, `MultiSink` and `SinkFunc`; `bus`, an in-process event bus that closes slow subscribers instead of blocking runs.
- `store/memstore` (in-memory checkpoints and journal) and `harnesstest`, conformance suites that any host store must pass.
- Schemas `checkpoint.v1.json`, `journal_entry.v1.json` and `event.v1.json`, with golden fixtures and a test that the engine's real output matches them.
- Boundary check: no exported package-level variables except sentinel errors (no global mutable state).
- Approvals and in-doubt calls (ADR-0004): destructive calls (and tools of unknown risk) need an `Approver`, which approves or rejects inline or suspends the run until `Engine.Decide`; decisions are stored with the run. Every tool call gets an idempotency key (`{run_id}-{seq}`, also sent to MCP servers in `_meta`). Write and destructive calls are journaled as started before they run, so a call cut off by a crash is noticed on resume: it runs again only if it is a read or its tool is `Idempotent`, otherwise the model is told its outcome is unknown.
- The default agent (ADR-0005): optional plan and report stages (`RunSpec.PlanPrompt`, `RunSpec.ReportPrompt`) and a `Validator` that sends a rejected answer back with feedback, up to `WithMaxFixes`. Budgets for tokens, cost, wall time and tool calls (`RunSpec.Budget`, `WithBudget`), summed over the whole run; wall time counts only time spent running and stops calls in progress, and a cost budget without a price is refused. Stuck detection (`WithStuckPolicy`): a model repeating the same calls with the same results is warned, then the run fails. New fail kinds `budget`, `stuck` and `validation`; events `stage_started`, `validated` and `stuck_warning`.
- `store/filestore` (ADR-0006): checkpoints and journals in files, one directory per run. Checkpoints are replaced atomically; journal entries are appended and synced before they count; a partial last line left by a crash is ignored and cut off, and any other damage fails closed. File locks make it safe for several processes, `Lock` gives one process exclusive use of a run, run IDs can't escape the directory, and files are private (0600/0700). It refuses to run on platforms without file locks.
- `WithModelTimeout` (default 10 minutes): every provider call is bounded, so a provider that stops answering can't hang a run; running out of time is retried like any timeout.
- Fault-injection tests against the real OpenAI-compatible adapter (rate limits with `Retry-After`, server errors, stalls, dropped connections, garbage replies, malformed tool calls), and a test that kills the harness process mid-run again and again and checks that no write ever takes effect twice.
- `ardvane` command (experimental, ADR-0007): `run "task"` on the project in the working directory with the read-only file tools, sessions in `.ardvane/sessions` (git-ignored, private), `--continue`/`--resume` to resume an interrupted session or follow up on a finished one, `sessions` to list them, approvals asked in the terminal (rejected without one), and safe default limits (30 turns, 1M tokens, 30 minutes, 200 tool calls). Ctrl-C saves the run so it can be resumed. Rate-limit waits of up to 90 seconds are waited out and shown; a provider still unavailable after that exits with code 4 and a resume hint. The project's `AGENTS.md` and top-level listing go into the system prompt.
- Live tests run on any provider (`ARDVANE_LIVE_PROVIDER`, default Ollama), each with a spending cap; verified on Gemini.
- `examples/support-agent`: a customer support agent for an invented shop, showing the parts working together: read tools, a refund that needs approval and is paid once per idempotency key, an email that needs approval, refund rules enforced by the tools, a reply policy checked by a validator, the report stage and a budget. Verified live on Gemini with four tickets (a valid refund, one past the refund window, a greedy and nosy customer, a refund the operator declines), checking what was actually paid.
- `examples/minimal`: the smallest ardvane program, run in CI with only an API key against a fake provider.
- `llm/auto`: pick a provider and a working model from the environment alone (one API key, or a running Ollama). Models come from the provider's live list, matched against preferences that are only hints, and every pick is probed with one tiny call (up to three models are tried); embedding, audio and image models are never picked, and neither are Ollama models served from the cloud.
- `tools/fstools`: read-only `read_file`, `list_dir` and `search_text`, confined to one folder with `os.Root` (paths and links that lead outside are refused). The harness's own `.ardvane` folder, `.git`, and files that typically hold secrets (`.env`, private keys, credential files, `.ssh`/`.aws` and similar) are off limits, and search never looks inside them. Whole numbers sent as strings (`"400"`), as small models do, are accepted.
- Fuzz tests for every adapter's reply parsing (arbitrary status and body through the real `Chat` path) and for the Gemini schema cleaner; `make fuzz`. Dependabot for Go modules and GitHub Actions.
- Minimum Go is 1.27.5, so ardvane can't be built with a Go that lacks the current standard-library security fixes (1.27.5 fixes GO-2026-7038, -7049, -7051 and -7052 in `encoding/json` and `net/http`).
- Opt-in live tests (`go test -tags=live ./llm/`), skipped unless a provider key is set or Ollama is running.
