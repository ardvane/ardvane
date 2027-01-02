# Architecture decision records

One file per decision: `NNNN-short-title.md`, numbered in order, never renumbered. A superseded ADR stays in place with its status changed and a link to the one that replaces it.

| ADR | Title | Status |
|---|---|---|
| [0001](0001-build-vs-reuse.md) | Build our own harness; borrow, don't depend | Accepted |
| [0002](0002-mcp-official-go-sdk.md) | Use the official MCP Go SDK for MCP clients | Accepted |
| [0003](0003-engine-core.md) | Engine core: checkpoints, a write-once journal, events as the trace | Accepted |
| [0004](0004-approvals-and-in-doubt-calls.md) | Approvals, idempotency keys and in-doubt tool calls | Accepted |
| [0005](0005-stages-budgets-and-stuck-detection.md) | The default agent: optional stages, budgets and stuck detection | Accepted |
| [0006](0006-file-store-and-fault-hardening.md) | A file store for local runs, and hardening against faults | Accepted |
| [0007](0007-experimental-cli-and-sessions.md) | An experimental CLI with sessions in the working directory | Accepted |
| [0008](0008-temporary-provider-errors-leave-runs-resumable.md) | Temporary provider errors leave a run resumable | Accepted (amends 0003) |
| [0009](0009-rename-to-ardvane.md) | Rename the project to Ardvane | Accepted |
| [0010](0010-evals.md) | Evals: scenarios, trajectory checks, pass^k and replay | Accepted |
| [0011](0011-provider-native-vs-portable.md) | Provider-native vs portable features, starting with structured output | Accepted |
| [0012](0012-streaming-for-stall-detection.md) | Stream under the hood to detect stalled providers | Accepted |
| [0013](0013-retry-temporary-tool-errors.md) | The harness retries temporary tool errors when repeating is safe | Accepted |
| [0014](0014-portable-reasoning-effort.md) | One portable reasoning level, sent in each provider's own field | Accepted |
| [0015](0015-openai-responses-adapter.md) | A Responses API adapter for OpenAI, stateless, sending reasoning items back unchanged | Accepted |
| [0016](0016-fallback-chain.md) | A fallback chain behind one client, with each reply tagged with who wrote it | Accepted |
| [0017](0017-cascade.md) | A cascade that escalates on checks it can verify, never on the model's confidence | Accepted |
| [0018](0018-image-and-pdf-inputs.md) | Images and PDFs as one media part, refused up front where the provider can't take them | Accepted |
| [0019](0019-injection-evals.md) | An injection eval suite, measured before any defence is built | Accepted |
| [0020](0020-guard-rules.md) | Permission rules where the strictest match wins, and hooks that can only tighten | Accepted |

## Template

```markdown
# NNNN. Title

- **Status:** Proposed | Accepted | Superseded by NNNN
- **Date:** YYYY-MM-DD

## Context
What problem, what forces, what we learned (link docs/learn notes and primary sources).

## Options
Each option with its real trade-offs.

## Decision
What we chose, stated plainly.

## Consequences
What gets easier, what gets harder, what we must now do.

## Measurement
Eval numbers before/after (capability ADRs), or "n/a" for process decisions.

## Revisit when
Concrete triggers that would reopen this decision.
```
