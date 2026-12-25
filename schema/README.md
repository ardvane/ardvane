# Schemas

Versioned JSON Schemas for everything that crosses a process or version boundary: run state and checkpoints, events, journal entries, tool definitions, approval decisions, agent configs and memory items. They are the language-neutral contract: the Python and TypeScript SDKs and any non-Go host are built against them, not against Go types.

## Conventions

- JSON Schema **draft 2020-12**. One schema per file: `schema/<name>.v<major>.json`, e.g. `event.v1.json`.
- `$id` is `https://github.com/ardvane/ardvane/schema/<name>.v<major>.json` (an identifier; it does not have to resolve).
- Every document carries a `schema_version` field.
- **Additive changes only** within a major version (new optional fields). Removing or renaming a field, or changing its meaning, means a new major version and a migration note in `CHANGELOG.md`.
- Readers must ignore unknown fields; writers must never emit fields that aren't in the schema.
- Each schema ships with **golden fixtures** under `schema/testdata/<name>/` that are validated against it in tests, and the Go type round-trips them byte-for-byte.

## Status

Each schema lands in the same change as its Go type, so the two never drift:

| Schema | Lands in |
|---|---|
| `message` (holds tool calls and results) | F1 (done) |
| `tool_def` | F4 |
| `checkpoint` (holds the run state), `journal_entry`, `event` | F3 (done) |
| `decision` | F4 |
| `agent_config`, `session` | F6 |
| `scenario` (eval tasks) | M1 (done) |
| `memory_item` | M5 |
