# Ardvane

**A provider-agnostic agent harness in Go.** The model decides the next step. ardvane owns everything else: the loop, the context, the tools, the limits, the sandbox and the approval gates.

> **Status: v0.1, early.** The engine, tools, file store and an experimental CLI work and are tested, live on a real model too. APIs may still change before 1.0; see the [CHANGELOG](CHANGELOG.md).

## What it is for

Agent = model + harness. ardvane aims to be a complete, modern harness that lets an agent act autonomously *with* guardrails:

- **Any provider, one key to start.** Anthropic, OpenAI, Gemini, DeepSeek, Qwen, local models via Ollama, and cloud platforms (Bedrock, Vertex AI, Azure OpenAI). Export one API key and run.
- **Safe by default.** Permissions where the most restrictive rule wins, approvals for risky actions, prompt-injection defences, secrets that never enter the model's context, and command execution only inside an OS-level sandbox. If something can't be done safely, it isn't done.
- **Durable.** Every model and tool call is journaled, so a crashed run resumes without repeating side effects.
- **Context and memory.** Token budgets, cache-friendly prompts, compaction, memory and retrieval.
- **Measurable.** Record/replay evals and consistency metrics (pass^k). No capability counts as done without numbers.
- **Usable from anywhere.** A Go library, a CLI, and (later) a server with Python and TypeScript SDKs.

## Ways to use it (planned)

| Way | For | How |
|---|---|---|
| Go library | Go projects | `go get github.com/ardvane/ardvane` |
| CLI | people, scripts, CI | `ardvane run "do X"` in any folder |
| Server + SDKs | any language | `ardvane serve` + `pip install ardvane` / `npm install ardvane` |

## Design principles (short version)

1. The harness owns the loop; the model owns judgement.
2. Fail closed: unknown risk counts as destructive, no sandbox means no execution.
3. Secrets stay out of model context.
4. No product opinions in the core, and no global mutable state (safe for multi-tenant hosts).
5. Every capability is opt-in, measurable and removable.
6. Language-neutral contracts: versioned JSON Schemas in [`schema/`](schema/).

Decisions are recorded as ADRs in [`docs/adr/`](docs/adr/), and what we learn while building each part goes in [`docs/learn/`](docs/learn/).

## Try it (experimental)

```sh
export GEMINI_API_KEY=...            # or ANTHROPIC_, OPENAI_, DEEPSEEK_ or DASHSCOPE_API_KEY, or run Ollama
go install github.com/ardvane/ardvane/cmd/ardvane@latest
cd your-project
ardvane run "What does this project do?"
ardvane run --continue "Where is the config loaded?"
ardvane sessions
ardvane eval                          # measure the model on the built-in eval suite (mock tools, nothing real touched)
```

The agent can read the project's files (not `.env` files, keys, `.git` or `.ardvane`); it can't change files or run commands yet. Sessions are kept in `.ardvane/sessions`, which is git-ignored. The library's smallest use is [`examples/minimal`](examples/minimal/main.go); [`examples/support-agent`](examples/support-agent/main.go) is a fuller agent (approvals, refunds that can't be paid twice, a reply policy). `ardvane eval` runs 15 support scenarios (approvals granted and declined, policy, prompt injection, privacy, recovery, honesty and more) three times each and reports success, pass^k, turns, tokens and cost per capability; pass your own scenario files or folders to measure your own tasks (format: [`schema/scenario.v1.json`](schema/scenario.v1.json)).

## Development

Requires Go 1.27.5 or newer (the oldest Go with every known standard-library security fix). With the default `GOTOOLCHAIN=auto`, an older Go downloads it automatically.

```sh
make tools   # one-time: staticcheck + govulncheck
make check   # gofmt, vet, staticcheck, race tests (incl. boundary checks), govulncheck
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE) © 2026 The Ardvane Authors
