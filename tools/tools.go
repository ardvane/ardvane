// Package tools defines how an agent finds and calls tools: tool sources,
// risk levels, call interceptors and an executor with per-tool timeouts and
// parallel read-only calls.
//
// A tool source can be a Go function (Func, Typed), an MCP server
// (package tools/mcp) or anything that implements Source.
package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"time"

	"github.com/ardvane/ardvane/llm"
)

// Risk says how much harm a tool call can do. The zero value (and any
// unknown value) counts as RiskDestructive: a tool is only treated as safe
// when someone said so.
type Risk string

const (
	// RiskRead tools only read. Only these run in parallel.
	RiskRead Risk = "read"
	// RiskWrite tools change something that can be undone or corrected.
	RiskWrite Risk = "write"
	// RiskDestructive tools can delete data, spend money or act irreversibly.
	RiskDestructive Risk = "destructive"
)

// Effective returns the risk to enforce: RiskDestructive unless r is a
// known lower risk.
func (r Risk) Effective() Risk {
	switch r {
	case RiskRead, RiskWrite:
		return r
	default:
		return RiskDestructive
	}
}

// Def describes a tool.
type Def struct {
	// Name must match NamePattern, which every supported provider accepts.
	Name        string
	Description string
	// InputSchema is a JSON Schema object for the arguments. Empty means the
	// tool takes no arguments.
	InputSchema json.RawMessage
	Risk        Risk
	// Timeout bounds one call. Zero uses the executor's default.
	Timeout time.Duration
	// Idempotent means repeating a call with the same
	// Request.IdempotencyKey has no extra effect (the tool, or the API
	// behind it, deduplicates by the key). A resumed run may then repeat a
	// write that was cut off by a crash; otherwise it won't.
	Idempotent bool
}

// namePattern is the tool-name format accepted by all supported providers
// (the strictest is Gemini: it must start with a letter or underscore).
var namePattern = regexp.MustCompile(`^[a-zA-Z_][a-zA-Z0-9_-]{0,63}$`)

// ValidateName reports whether name is usable as a tool name with every
// supported provider.
func ValidateName(name string) error {
	if !namePattern.MatchString(name) {
		return fmt.Errorf("tool name %q must start with a letter or underscore and use only letters, digits, _ and - (at most 64)", name)
	}
	return nil
}

// LLM returns the definition in the form sent to models.
func (d Def) LLM() llm.Tool {
	schema := d.InputSchema
	if len(schema) == 0 {
		schema = json.RawMessage(`{"type":"object","properties":{}}`)
	}
	return llm.Tool{Name: d.Name, Description: d.Description, InputSchema: schema}
}

// Request is one tool call as it reaches a source.
type Request struct {
	// Call is the model's call. Arguments are a JSON object.
	Call llm.ToolCall
	// Meta carries values for the tool that the model never sees, such as
	// credentials (sent as MCP _meta). Interceptors fill it in.
	Meta map[string]any
	// IdempotencyKey identifies this call within its run. It stays the
	// same when the call is retried or its run resumes, so a tool can pass
	// it on to APIs that deduplicate (such as an Idempotency-Key header).
	// Empty when the call isn't run by an Engine.
	IdempotencyKey string
}

// Result is what a tool returns.
type Result struct {
	// Content is the text the model sees.
	Content string
	// IsError marks a failure the model should see and may correct (bad
	// arguments, a not-found record). Infrastructure failures are returned
	// as errors from Call instead.
	IsError bool
	// Temporary marks an IsError result as a failure that may go away if
	// the same call is made again: a timeout, a busy or briefly unreachable
	// backend, a rate limit. The engine then retries the call itself, but
	// only when repeating it is safe: the tool is RiskRead or Idempotent
	// (see ardvane.ToolRetryPolicy). Otherwise the model sees the error and
	// decides.
	Temporary bool
}

// Errorf returns an IsError result. Say what was expected, so the model
// can correct itself.
func Errorf(format string, args ...any) Result {
	return Result{Content: fmt.Sprintf(format, args...), IsError: true}
}

// Temporaryf returns an IsError result marked Temporary, for a failure
// that may go away on its own (see Result.Temporary). Say what failed, so
// the model can explain it if retries run out.
func Temporaryf(format string, args ...any) Result {
	return Result{Content: fmt.Sprintf(format, args...), IsError: true, Temporary: true}
}

// Source provides tools.
type Source interface {
	// List returns the tools currently offered.
	List(ctx context.Context) ([]Def, error)
	// Call runs one call. An error means the call could not be made at all
	// (lost connection, crash); a tool-level failure is a Result with
	// IsError set.
	Call(ctx context.Context, req Request) (Result, error)
}

// CallFunc runs one tool call.
type CallFunc func(ctx context.Context, req Request) (Result, error)

// Interceptor wraps every call: to log, inject credentials, check
// permissions or rewrite arguments. It must call next to run the tool, or
// return its own result to block it.
type Interceptor func(next CallFunc) CallFunc
