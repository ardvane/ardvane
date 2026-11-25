# Instructions for coding agents working on harnesscore

harnesscore is a standalone, provider-agnostic Go agent harness. Read [README.md](README.md) and [CONTRIBUTING.md](CONTRIBUTING.md) first; the rules there apply to you.

## Hard rules

- Never name, import or copy code from a host product. `boundary_test.go` enforces this; do not weaken it to make a change pass.
- Never add a third-party dependency without adding it to `allowedDeps` in `boundary_test.go`, scoped to the narrowest package, and saying why.
- Fail closed. Never add a fallback that skips a guardrail, an approval or the sandbox.
- No package-level mutable state; configuration goes on the engine, agent or run options.
- Secrets never go into prompts, tool arguments, events, traces, journals or logs.
- No real API keys in tests or CI. Live tests use the `live` build tag and run locally only.
- Run `make check` before calling work done, and report failures honestly.

## Layout

- `docs/adr/` decision records (`NNNN-title.md`); `docs/learn/` study notes per topic
- `schema/` versioned JSON Schemas (language-neutral contracts), each with golden tests
- packages arrive milestone by milestone; don't create empty packages ahead of time

## Style

- Idiomatic Go: small interfaces, explicit errors, `context.Context` first, table-driven tests.
- Errors returned to the model must say what was expected, so it can correct itself.
- Commit messages: one line, imperative mood.
