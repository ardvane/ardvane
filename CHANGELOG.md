# Changelog

All notable changes are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/) (pre-1.0: minor versions may break the API).

## [Unreleased]

### Added
- Repository foundation: MIT license, module `github.com/harnesscore/harnesscore`, CI (race tests on Go 1.26 and stable, vet, staticcheck, govulncheck, gitleaks), `make check`.
- Boundary checks as tests: no host-product names or imports, and a per-package allowlist for third-party dependencies.
- ADR-0001: build our own harness, borrow ideas and test cases from existing ones.
- `llm`: provider-neutral message, request and response types (text, tool calls, tool results, thinking with signatures), request validation, typed provider errors with retry classification.
- `llm/llmtest`: `Scripted`, a test client that plays scripted replies in order, records requests and fails when the script runs out.
- `schema`: embedded JSON Schemas; first schema `message.v1.json` with golden fixtures that the schema and the Go types must both accept (and both reject when invalid).
- Boundary checks: separate allowlist for test-only dependencies (`github.com/santhosh-tekuri/jsonschema/v6`).
