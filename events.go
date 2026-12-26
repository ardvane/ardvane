package ardvane

import (
	"encoding/json"
	"io"
	"sync"
	"time"

	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/tools"
)

// EventSchemaVersion is the schema_version of events this package emits.
const EventSchemaVersion = 1

// EventType says what happened.
type EventType string

const (
	EventRunStarted   EventType = "run_started"
	EventRunResumed   EventType = "run_resumed"
	EventLLMCall      EventType = "llm_call"  // a model call ended (Span, LLM)
	EventToolCall     EventType = "tool_call" // a tool call ended (Span, Tool)
	EventRunCompleted EventType = "run_completed"
	EventRunFailed    EventType = "run_failed"
	EventRunCancelled EventType = "run_cancelled"
	EventRunSuspended EventType = "run_suspended" // waiting for approval decisions

	EventApprovalRequested EventType = "approval_requested" // a call was sent to the Approver (Approval)
	EventApprovalDecided   EventType = "approval_decided"   // a call was approved or rejected (Approval)

	EventStageStarted EventType = "stage_started" // the run moved to another stage (Stage)
	EventValidated    EventType = "validated"     // the Validator checked an answer (Validation)
	EventStuckWarning EventType = "stuck_warning" // the model was told it is repeating itself (Stuck)
)

// Event is one thing that happened in a run (schema event.v1.json).
//
// Events double as the run's trace: model and tool calls carry a Span, and
// run-ending events carry the span of the whole Run or Resume call. They
// hold no message content, tool arguments or results, so they are safe to
// log and ship to monitoring.
type Event struct {
	SchemaVersion int       `json:"schema_version"`
	Type          EventType `json:"type"`
	RunID         string    `json:"run_id"`
	Tenant        string    `json:"tenant,omitempty"`
	Time          time.Time `json:"time"`
	Span          *Span     `json:"span,omitempty"`
	LLM           *LLMInfo  `json:"llm,omitempty"`
	Tool          *ToolInfo `json:"tool,omitempty"`
	// Approval is set on approval events.
	Approval *ApprovalInfo `json:"approval,omitempty"`
	// Stage is set on stage_started.
	Stage Stage `json:"stage,omitempty"`
	// Validation is set on validated.
	Validation *ValidationInfo `json:"validation,omitempty"`
	// Stuck is set on stuck_warning.
	Stuck *StuckInfo `json:"stuck,omitempty"`
	// Run is set on run-ending events.
	Run   *RunInfo  `json:"run,omitempty"`
	Error *RunError `json:"error,omitempty"`
}

// Span is a timed piece of work. A run's span ID is its run ID; model and
// tool calls are its children, with IDs "llm-<seq>" and "tool-<seq>".
type Span struct {
	ID         string    `json:"id"`
	ParentID   string    `json:"parent_id,omitempty"`
	Start      time.Time `json:"start"`
	DurationMS int64     `json:"duration_ms"`
}

// LLMInfo describes a model call.
type LLMInfo struct {
	Seq   int    `json:"seq"`
	Model string `json:"model"`
	// Origin is who answered when several models can (the fallback entry,
	// from the reply's Message.Origin); empty otherwise.
	Origin     string         `json:"origin,omitempty"`
	StopReason llm.StopReason `json:"stop_reason,omitempty"`
	Usage      llm.Usage      `json:"usage"`
	// CostUSD is nil when the model has no price.
	CostUSD *float64 `json:"cost_usd,omitempty"`
	// Attempts counts provider calls, including retries (0 when Replayed).
	Attempts int `json:"attempts"`
	// Replayed means the reply came from the journal, not the provider.
	Replayed bool   `json:"replayed,omitempty"`
	Error    string `json:"error,omitempty"`
}

// ToolInfo describes a tool call.
type ToolInfo struct {
	Seq      int        `json:"seq"`
	CallID   string     `json:"call_id"`
	Name     string     `json:"name"`
	Risk     tools.Risk `json:"risk,omitempty"`
	IsError  bool       `json:"is_error,omitempty"`
	Replayed bool       `json:"replayed,omitempty"`
	// InDoubt means the call was cut off by a crash and not run again.
	InDoubt bool `json:"in_doubt,omitempty"`
	// Attempts is how many times the call was tried, when the engine
	// retried a temporary failure (see ToolRetryPolicy); unset means once.
	Attempts int `json:"attempts,omitempty"`
	// Error is set when the call failed outside the tool's own logic
	// (timeout, panic, source failure); see tools.Outcome.
	Error string `json:"error,omitempty"`
}

// ApprovalInfo describes an approval request or decision.
type ApprovalInfo struct {
	CallID  string     `json:"call_id"`
	Name    string     `json:"name,omitempty"`
	Risk    tools.Risk `json:"risk,omitempty"`
	Verdict Verdict    `json:"verdict,omitempty"`
	By      string     `json:"by,omitempty"`
}

// ValidationInfo describes a Validator's verdict.
type ValidationInfo struct {
	OK bool `json:"ok"`
	// Fixes is how many answers were sent back before this one.
	Fixes int `json:"fixes"`
}

// StuckInfo describes a repeated turn.
type StuckInfo struct {
	// Repeats is how many identical turns in a row the model made.
	Repeats int `json:"repeats"`
}

// RunInfo sums up a run at its end.
type RunInfo struct {
	Status      Status    `json:"status"`
	Turns       int       `json:"turns"`
	Usage       llm.Usage `json:"usage"`
	CostUSD     float64   `json:"cost_usd"`
	CostUnknown bool      `json:"cost_unknown,omitempty"`
	ToolCalls   int       `json:"tool_calls,omitempty"`
}

// EventSink receives a run's events. Publish is called synchronously from
// the run, possibly from several runs at once: it must be safe for
// concurrent use and return quickly.
type EventSink interface {
	Publish(Event)
}

// SinkFunc adapts a function to an EventSink.
type SinkFunc func(Event)

// Publish calls f(e).
func (f SinkFunc) Publish(e Event) { f(e) }

// MultiSink publishes every event to each sink in order.
func MultiSink(sinks ...EventSink) EventSink {
	return SinkFunc(func(e Event) {
		for _, s := range sinks {
			s.Publish(e)
		}
	})
}

type nopSink struct{}

func (nopSink) Publish(Event) {}

// JSONLSink writes each event as one line of JSON, such as an events.jsonl
// file. A failed write is kept in Err and later events are dropped.
type JSONLSink struct {
	mu  sync.Mutex
	enc *json.Encoder
	err error
}

// NewJSONLSink returns a sink that writes to w.
func NewJSONLSink(w io.Writer) *JSONLSink { return &JSONLSink{enc: json.NewEncoder(w)} }

// Publish writes e.
func (s *JSONLSink) Publish(e Event) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.err == nil {
		s.err = s.enc.Encode(e)
	}
}

// Err returns the first write error.
func (s *JSONLSink) Err() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.err
}
