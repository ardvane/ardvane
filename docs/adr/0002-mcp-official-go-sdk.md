# 0002. Use the official MCP Go SDK for MCP clients

- **Status:** Accepted
- **Date:** 2026-11-26

## Context
F2 needs an MCP client: connect to servers over stdio and streamable HTTP (plus in-memory for tests), list their tools, call them and pass `_meta`. MCP is a moving protocol: the SDK we checked (v1.8.0, September 2026) already speaks protocol version 2026-07-28 and handles multi-round-trip results, cancellation, pagination and session management. That's a lot of protocol surface to keep current, and getting it subtly wrong breaks interoperability with real servers.

ADR-0001 says to wrap a mature library behind our own interface when one does a subsystem well.

## Options
1. **Write our own MCP client.** Full control, no dependency. We'd have to follow every spec revision (transports, session IDs, resumable streams, auth) ourselves. That's a lot of protocol work, and none of it is what the harness is about.
2. **Official SDK, `github.com/modelcontextprotocol/go-sdk`.** Maintained by the MCP project together with Google. It's stable (v1), tracks the spec closely, and is licensed Apache-2.0/MIT. Its dependencies are small and permissively licensed (jsonschema-go and segmentio/encoding are MIT; uritemplate and x/oauth2 are BSD). The cost is about eight modules in our dependency graph.
3. **Community SDK (`mark3labs/mcp-go`).** Popular and capable, but not the reference implementation, and it lags spec changes by its own schedule.

## Decision
Option 2. The SDK is used **only** in `tools/mcp` (enforced by `allowedDeps` in `boundary_test.go`). Everything outside that package sees our own `tools.Source`, `tools.Def` and `tools.Result`, so the SDK can be replaced without touching the rest of the harness.

Defaults chosen on our side, not the SDK's:
- the client advertises no capabilities (no roots, sampling or elicitation);
- every MCP tool is destructive unless the host sets its risk or explicitly trusts the server's annotations;
- credentials go in `_meta`, never in arguments;
- the host can restrict which tools a server exposes.

## Consequences
- Easier: stdio, streamable HTTP and in-memory transports work now, with real protocol behaviour in tests (the tests run real SDK servers).
- Harder: the SDK's dependency graph is ours to watch. govulncheck covers it in CI, and updating it is a deliberate change.
- To do: stdio servers run unsandboxed until M6 wraps the command. MCP depth (OAuth, elicitation, structured output and tool pinning) comes in M3 and M7, on top of this package.

## Measurement
n/a (infrastructure decision).
