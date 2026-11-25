# Changelog

All notable changes are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/) (pre-1.0: minor versions may break the API).

## [Unreleased]

### Added
- Repository foundation: MIT license, module `github.com/harnesscore/harnesscore`, CI (race tests on Go 1.26 and stable, vet, staticcheck, govulncheck, gitleaks), `make check`.
- Boundary checks as tests: no host-product names or imports, and a per-package allowlist for third-party dependencies.
- ADR-0001: build our own harness, borrow ideas and test cases from existing ones.
