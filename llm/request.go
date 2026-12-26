package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
)

// Client sends one request to a model and returns its complete reply.
// Implementations must be safe for concurrent use and must not keep state
// between calls (all per-call state is in Request).
type Client interface {
	Chat(ctx context.Context, req Request) (Response, error)
}

// Tool describes a tool to the model.
type Tool struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	// InputSchema is a JSON Schema object for the arguments. Adapters may
	// rewrite it for providers that reject some keywords.
	InputSchema json.RawMessage `json:"input_schema"`
}

// Request is one call to a model.
type Request struct {
	Model    string    `json:"model"`
	System   string    `json:"system,omitempty"`
	Messages []Message `json:"messages"`
	Tools    []Tool    `json:"tools,omitempty"`
	// MaxTokens caps output tokens. Zero means the adapter's default.
	MaxTokens int `json:"max_tokens,omitempty"`
	// Temperature is nil to use the provider default. Many current models
	// (newer Claude models, OpenAI reasoning models) reject any value.
	Temperature *float64 `json:"temperature,omitempty"`
	// Output asks the provider to constrain the reply to one JSON value
	// matching a schema (structured output). Only adapters reporting
	// NativeOutput support for the model accept it; the others refuse the
	// request. Use package llm/structured, which works on every provider
	// and validates the reply either way.
	Output *OutputFormat `json:"output,omitempty"`
	// Effort sets how much the model reasons before and while answering.
	// Empty leaves the provider's default for the model.
	Effort Effort `json:"effort,omitempty"`
}

// Effort is a portable reasoning level. Each adapter sends it in its
// provider's own field: Anthropic output_config.effort, Gemini
// thinkingLevel (thinkingBudget on Gemini 2.5), OpenAI-compatible
// reasoning_effort. Models support different levels, and a provider may
// refuse one (ErrInvalidRequest): many models can't stop reasoning, and
// some have no EffortMax.
type Effort string

const (
	// EffortNone asks for no reasoning phase, or the least the model
	// allows.
	EffortNone   Effort = "none"
	EffortLow    Effort = "low"
	EffortMedium Effort = "medium"
	EffortHigh   Effort = "high"
	// EffortMax asks for the most reasoning the model offers. Give it room:
	// reasoning counts against MaxTokens.
	EffortMax Effort = "max"
)

// Efforts lists the valid Effort values, lowest first.
func Efforts() []Effort {
	return []Effort{EffortNone, EffortLow, EffortMedium, EffortHigh, EffortMax}
}

// Valid reports whether e is empty (the provider's default) or one of
// Efforts.
func (e Effort) Valid() bool {
	return e == "" || slices.Contains(Efforts(), e)
}

// OutputFormat is a JSON Schema the reply must follow.
type OutputFormat struct {
	// Name identifies the format to providers that want one: letters,
	// digits, "_" and "-", at most 64.
	Name string `json:"name"`
	// Schema is a JSON Schema object.
	Schema json.RawMessage `json:"schema"`
}

// NativeOutput is implemented by adapters that can send Request.Output to
// the provider, which then constrains decoding to the schema. It reports
// what the adapter believes; a provider can still refuse a schema or a
// model (ErrInvalidRequest), which llm/structured answers by falling back
// to its portable mode.
type NativeOutput interface {
	NativeOutput(model string) bool
}

// StopReason says why the model stopped.
type StopReason string

const (
	StopEndTurn   StopReason = "end_turn"   // finished its reply
	StopToolUse   StopReason = "tool_use"   // wants tool results
	StopMaxTokens StopReason = "max_tokens" // output cap reached; reply is truncated
	StopRefusal   StopReason = "refusal"    // declined, or blocked by provider safety filters
	StopOther     StopReason = "other"      // anything else the provider reported
)

// Usage counts tokens for one call. Counts the provider doesn't report are 0.
type Usage struct {
	// InputTokens excludes cache reads and writes.
	InputTokens      int `json:"input_tokens"`
	OutputTokens     int `json:"output_tokens"`
	CacheReadTokens  int `json:"cache_read_tokens,omitempty"`
	CacheWriteTokens int `json:"cache_write_tokens,omitempty"`
	// ThinkingTokens is the part of OutputTokens spent on reasoning, when the
	// provider reports it.
	ThinkingTokens int `json:"thinking_tokens,omitempty"`
}

// Add returns the sum of two usages.
func (u Usage) Add(o Usage) Usage {
	return Usage{
		InputTokens:      u.InputTokens + o.InputTokens,
		OutputTokens:     u.OutputTokens + o.OutputTokens,
		CacheReadTokens:  u.CacheReadTokens + o.CacheReadTokens,
		CacheWriteTokens: u.CacheWriteTokens + o.CacheWriteTokens,
		ThinkingTokens:   u.ThinkingTokens + o.ThinkingTokens,
	}
}

// Response is a model's complete reply.
type Response struct {
	// Message is always RoleAssistant.
	Message    Message    `json:"message"`
	StopReason StopReason `json:"stop_reason"`
	Usage      Usage      `json:"usage"`
	// Model is the model that actually answered, which can differ from the
	// requested alias.
	Model string `json:"model"`
}

// Validate checks a request before it is sent. It catches harness bugs early,
// with a clear message, instead of an opaque provider 400.
func (r Request) Validate() error {
	if r.Model == "" {
		return fmt.Errorf("request has no model")
	}
	if len(r.Messages) == 0 {
		return fmt.Errorf("request has no messages")
	}
	if r.MaxTokens < 0 {
		return fmt.Errorf("max_tokens must not be negative")
	}
	if !r.Effort.Valid() {
		return fmt.Errorf("effort %q must be one of %v, or empty", r.Effort, Efforts())
	}
	if o := r.Output; o != nil {
		if !validOutputName(o.Name) {
			return fmt.Errorf("output name %q must be 1 to 64 letters, digits, '_' or '-'", o.Name)
		}
		if !isJSONObject(o.Schema) {
			return fmt.Errorf("output schema must be a JSON object")
		}
		if len(r.Tools) > 0 {
			// Providers differ on mixing the two; refuse it until a
			// portable meaning is defined.
			return fmt.Errorf("a request can't have both tools and an output format")
		}
	}
	seen := make(map[string]bool, len(r.Tools))
	for _, t := range r.Tools {
		if t.Name == "" {
			return fmt.Errorf("tool with empty name")
		}
		if seen[t.Name] {
			return fmt.Errorf("duplicate tool %q", t.Name)
		}
		seen[t.Name] = true
		if !isJSONObject(t.InputSchema) {
			return fmt.Errorf("tool %q input_schema must be a JSON object", t.Name)
		}
	}

	// Every tool result must answer a call made earlier in the conversation.
	calls := make(map[string]bool)
	for i, m := range r.Messages {
		if err := m.Validate(); err != nil {
			return fmt.Errorf("message %d: %w", i, err)
		}
		for _, p := range m.Parts {
			switch p.Type {
			case PartToolCall:
				if calls[p.ToolCall.ID] {
					return fmt.Errorf("message %d: duplicate tool call id %q", i, p.ToolCall.ID)
				}
				calls[p.ToolCall.ID] = true
			case PartToolResult:
				if !calls[p.ToolResult.CallID] {
					return fmt.Errorf("message %d: tool result for unknown call %q", i, p.ToolResult.CallID)
				}
			}
		}
	}
	if r.Messages[0].Role != RoleUser {
		return fmt.Errorf("first message must be from the user, got %s", r.Messages[0].Role)
	}
	return nil
}

func validOutputName(s string) bool {
	if s == "" || len(s) > 64 {
		return false
	}
	for _, c := range s {
		if !(c == '_' || c == '-' || c >= '0' && c <= '9' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z') {
			return false
		}
	}
	return true
}
