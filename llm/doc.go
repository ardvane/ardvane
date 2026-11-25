// Package llm defines harnesscore's provider-neutral model interface: the
// message, request and response types every provider adapter translates to and
// from, the Client interface, and typed errors.
//
// Provider adapters live in sub-packages and use plain net/http. Nothing in
// this package talks to the network.
//
// Wire format: these types serialise to the JSON described by
// schema/message.v1.json (messages and their parts). Field names are
// snake_case and stable within a schema major version.
package llm
