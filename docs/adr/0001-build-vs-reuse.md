# 0001. Build our own harness; borrow, don't depend

- **Status:** Accepted
- **Date:** 2026-11-25

## Context

We need a Go agent harness that:

1. works with **any provider** from a single API key, including local models and cloud platforms;
2. is **safe for multi-tenant hosts**: no global mutable state, per-tenant limits, secrets kept out of model context;
3. is **durable**: every model and tool call journaled, so a crash never repeats a side effect;
4. **sandboxes execution** at the OS level, and fails closed when it can't;
5. offers **zero-config local use** with sessions stored in the working directory;
6. exposes **language-neutral contracts** (JSON Schemas, later an HTTP API) so non-Go projects can use it;
7. is a **learning project**: understanding each subsystem in depth is an explicit goal.

Our first host is an existing multi-tenant SaaS with a proven, hand-rolled Go agent engine. That engine is a reference for lessons and edge cases only; nothing is copied from it.

Several mature options exist, so building our own needs a reason.

## Options

### A. Adopt Google ADK for Go (v2, GA June 2026)
Code-first Go toolkit: agents, tools, a graph-based workflow engine with dynamic nodes, human-in-the-loop, sessions, evaluation (CLI + dev UI), A2A via `adka2a`.
- **For:** maintained by Google, Go-native, broad feature set, A2A built in.
- **Against:** its own opinions on sessions, events and workflows, and their storage formats changed incompatibly between 1.x and 2.0, so a host would be coupled to Google's release cadence for its persisted state. Gemini-first ecosystem. No OS-level sandbox, journal-based replay safety, multi-tenant limits or workdir sessions in the shape we need. Using it would mean learning ADK rather than learning harnesses.

### B. Adopt CloudWeGo Eino (ByteDance)
Go LLM application framework: components, graph composition, `ChatModelAgent` ReAct loop, interrupt/resume with checkpoints, DeepAgent, callbacks.
- **For:** Go-native, production use at scale, good composition model, interrupt/resume exists.
- **Against:** still pre-1.0 (v0.8.x in 2026) with a large surface; framework-shaped (graphs/components) rather than harness-shaped (context budget, guard pipeline, sandbox, journal). Same coupling and learning concerns as A.

### C. Embed a Rust core (OpenAI Codex `codex-core`, Block's Goose)
Both are serious, open-source harnesses with real sandboxes (Codex: Landlock + seccomp, Seatbelt).
- **For:** battle-tested execution and sandbox code.
- **Against:** Rust, and coding-agent-shaped. Embedding them in Go hosts means FFI or a sidecar process, which defeats the in-process library use and complicates distribution.

### D. Wrap Anthropic's sandbox runtime (`srt`) for execution
- **For:** proven design (bubblewrap/Seatbelt plus a filtering proxy), also sandboxes MCP servers.
- **Against:** an npm package (adds Node as a runtime dependency of a Go binary). On Linux it relies on bubblewrap with network namespaces, which fails on stock Ubuntu 24.04+ because unprivileged user namespaces are restricted (verified on a 6.8 kernel: `setting up uid map: Permission denied`). Our Linux default must work there.

### E. Build our own, small and interface-first
- **For:** exactly the contracts we need (journal, guard pipeline, sandbox capabilities, tenant limits, schemas); no inherited storage formats; Go-only distribution as one static binary; the learning goal is met by construction.
- **Against:** more work and more risk of reinventing badly; we must keep up with fast-moving specs (MCP, A2A, OTel GenAI) ourselves.

## Decision

**Option E: build our own**, and **borrow deliberately**:

| Borrow from | What |
|---|---|
| Google ADK-Go | A2A integration approach (`adka2a`), eval dataset shape and dev-loop ideas; consider using the official A2A Go SDK in M8 rather than hand-rolling wire types |
| Eino | interrupt/resume API ergonomics; callback/hook placement |
| Codex CLI | Linux sandbox design (Landlock + seccomp default, read-only `.git`), Seatbelt profiles, command-chain parsing cases |
| Anthropic `srt` | proxy-based network filtering design, MCP-server sandboxing, its test cases as escape-suite inputs |
| Goose | provider adapter edge cases, MCP client behaviour |

We use well-maintained **libraries** where a subsystem is a solved, stable problem and keep them behind our interfaces in sub-packages: the official MCP Go SDK (`tools/mcp`), OpenTelemetry Go (`trace/otel`), `golang.org/x/sync` in core. Each is added to the boundary allowlist explicitly.

## Consequences

- We own the core loop, journal, guard pipeline, context policy and sandbox orchestration. Those are where the harness's value and the learning live.
- Every subsystem's milestone starts with a short re-check: *does a mature library now do this well enough to wrap?* If yes, wrap it behind our interface instead of building.
- Sandbox: the Linux default is our own `sandbox-init` helper (Landlock + seccomp, no user namespaces); bubblewrap is an optional upgrade; `srt` is a reference, not a dependency.
- Spec churn (MCP, A2A, OTel GenAI) is our cost: adapters stay isolated in sub-packages with pinned spec versions.

## Measurement

n/a (process decision). Each capability milestone records its own eval numbers.

## Revisit when

- A Go framework offers a stable (v1+), storage-format-stable core with journaled replay safety and OS sandboxing, *and* maintaining ours costs more than it teaches.
- A host needs an ADK- or Eino-only feature that would take longer to build than to integrate behind our interfaces.

## Sources

- ADK Go 2.0: [announcement](https://developers.googleblog.com/en/announcing-adk-go-20/) · [ADK 2.0 docs](https://adk.dev/2.0/) · [releases](https://github.com/google/adk-go/releases)
- Eino: [overview](https://www.cloudwego.io/docs/eino/overview/) · [repository](https://github.com/cloudwego/eino)
- Codex: [codex-rs architecture](https://codex.danielvaughan.com/2026/03/28/codex-rs-rust-rewrite-architecture/) · [sandbox internals](https://codex.danielvaughan.com/2026/05/03/codex-cli-sandbox-internals-seatbelt-bubblewrap-landlock-windows-dacl/)
- Goose: [repository README](https://raw.githubusercontent.com/aaif-goose/goose/main/README.md)
- Anthropic sandbox runtime: [repository](https://github.com/anthropic-experimental/sandbox-runtime) · [Claude Code sandboxing](https://anthropic.com/engineering/claude-code-sandboxing)
