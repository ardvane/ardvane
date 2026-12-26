# Contributing

Thank you for helping with Ardvane. Bug reports, ideas and pull requests are welcome.

## Before you start

- **Bigger changes: open an issue first**, so we can agree on the approach before you spend time on it. Small fixes can go straight to a pull request.
- **Security issues: don't open a public issue.** See [SECURITY.md](SECURITY.md).
- **Sign the CLA once.** Ardvane uses a [Contributor License Agreement](CLA.md). Authors keep the copyright to their contributions (see [AUTHORS](AUTHORS)), and the CLA lets the project keep its licensing options open. You sign by posting one comment on your first pull request (see [CLA.md](CLA.md#how-to-sign)); a maintainer confirms it before merging.
- **Add yourself to [AUTHORS](AUTHORS)** in your first pull request if you like.

## Branches and pull requests

`main` is protected: every change reaches it through a pull request whose checks pass, and is squash-merged, so each pull request becomes one commit on `main`.

1. **Branch from `main`**, named after the kind of change:

   | Prefix | For |
   |---|---|
   | `feature/` | new functionality |
   | `bugfix/` or `fix/` | bug fixes |
   | `docs/` | documentation only |
   | `chore/` | tooling, CI, dependencies, refactors without behaviour change |
   | `release/` | release preparation |

   After the slash use lowercase letters, digits, `.`, `_` or `-`, for example `feature/mcp-config` or `bugfix/journal-torn-line`. The `branch-name` check enforces this.
2. **Run `make check`** before pushing.
3. **Open a pull request** and fill in the template. Its **title becomes the commit message** on `main`: one line, imperative ("Add MCP servers from config").
4. **Checks that must pass:** tests on the oldest and latest supported Go, lint/vulnerabilities/secrets, and the branch name. First-time contributors also sign the [CLA](CLA.md). Keep the branch up to date with `main`, and resolve every review conversation.

## Working rules

- **Run `make check` before every push.** It mirrors CI: gofmt, vet, staticcheck, race tests and govulncheck.
- **Boundary checks are tests.** `boundary_test.go` fails if code names or imports a host product, or imports a third-party package that isn't listed in `allowedDeps`. Adding a dependency is a deliberate decision: core stays on the standard library plus `golang.org/x/sync`, and heavier dependencies live in sub-packages.
- **Dependencies are rare and deliberate.** ardvane does not build on any agent framework. A third-party package must be official or clearly well-supported (spec owner, vendor, Go team, a foundation, or a widely used project with several active maintainers), actively maintained, MIT/BSD/Apache/ISC licensed, `govulncheck` clean, preferably pure Go, and not replaceable by the standard library or a small amount of our own code. Record it in `allowedDeps`, scoped to the narrowest package, and explain why in the change.
- **Fail closed.** Unknown risk is destructive; a missing approver, guardrail or sandbox stops the run instead of skipping the check.
- **No global mutable state.** Settings live on the engine, agent or run options, never in package-level variables.
- **Secrets never enter model context**, events, traces or logs.
- **Tests come with the code.** Unit tests for behaviour, golden tests for anything serialised, conformance suites for interfaces, fault-injection tests for failure paths.
- **Fake secrets in tests must not look like real provider tokens.** Use obviously fake values such as `test-key-not-real`.
- **Live tests are opt-in.** They use the `live` build tag and a key from the environment, and never run in CI.
- **Decisions get an ADR** in `docs/adr/`; study notes go in `docs/learn/`.
- **Commits** are one line, in the imperative ("Add journal replay test").
