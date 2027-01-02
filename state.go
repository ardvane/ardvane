package ardvane

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/ardvane/ardvane/llm"
)

// Status is where a run is in its life.
type Status string

const (
	StatusRunning   Status = "running"   // in progress, or interrupted by a crash (Resume continues it)
	StatusCompleted Status = "completed" // the model finished; Output holds its answer
	StatusFailed    Status = "failed"    // stopped by an error; Error says why
	StatusCancelled Status = "cancelled" // stopped by the host; Resume continues it
	StatusSuspended Status = "suspended" // waiting for approval decisions (Engine.Decide, then Resume)
)

// Done reports whether the run has finished for good: completed or failed.
// Running, cancelled and suspended runs can be resumed.
func (s Status) Done() bool { return s == StatusCompleted || s == StatusFailed }

// FailKind says why a run failed.
type FailKind string

const (
	FailMaxTurns        FailKind = "max_turns"        // hit the turn limit
	FailTruncated       FailKind = "truncated"        // the final reply was cut off at max_tokens
	FailRefusal         FailKind = "refusal"          // the model declined or was filtered
	FailUnexpectedStop  FailKind = "unexpected_stop"  // the model stopped for a reason the engine doesn't trust
	FailModel           FailKind = "model_error"      // the provider call failed; ModelErrorKind says how
	FailInvalidResponse FailKind = "invalid_response" // the provider returned a malformed reply
	FailTools           FailKind = "tools"            // the tools could not be listed
	FailJournalMismatch FailKind = "journal_mismatch" // resumed run no longer matches its journal
	FailStore           FailKind = "store"            // the journal could not be written
	FailNoApprover      FailKind = "no_approver"      // a call needs approval and the Engine has no Approver
	FailApproval        FailKind = "approval"         // the Approver failed or returned no valid verdict
	FailBudget          FailKind = "budget"           // the run used up a Budget limit
	FailStuck           FailKind = "stuck"            // the model kept repeating the same tool calls (StuckPolicy)
	FailValidation      FailKind = "validation"       // the Validator kept rejecting the answer, or failed
	FailGuard           FailKind = "guard"            // a guard hook failed, so no decision could be made
)

// RunError is why a run failed. It is stored in the run's state and
// returned by Run and Resume.
type RunError struct {
	Kind FailKind `json:"kind"`
	// ModelErrorKind is set when Kind is FailModel.
	ModelErrorKind llm.ErrorKind `json:"model_error_kind,omitempty"`
	Message        string        `json:"message"`
}

func (e *RunError) Error() string { return fmt.Sprintf("run failed (%s): %s", e.Kind, e.Message) }

// State is everything needed to continue a run. It is plain JSON (schema
// checkpoint.v1.json), so any process, in any language, can read it.
type State struct {
	RunID string `json:"run_id"`
	// Tenant is the host's key for fairness limits (see Limiter).
	Tenant    string        `json:"tenant,omitempty"`
	Status    Status        `json:"status"`
	Model     string        `json:"model"`
	System    string        `json:"system,omitempty"`
	Messages  []llm.Message `json:"messages"`
	MaxTurns  int           `json:"max_turns"`
	MaxTokens int           `json:"max_tokens,omitempty"`
	// Effort is the reasoning level sent on every model call.
	Effort llm.Effort `json:"effort,omitempty"`
	// Turns counts model calls.
	Turns int `json:"turns"`
	// Seq counts every model and tool call so far; it is the journal
	// position of the next call.
	Seq int `json:"seq"`
	// RetriesUsed counts model-call retries against the run's retry budget.
	RetriesUsed int `json:"retries_used,omitempty"`
	// ToolRetriesUsed counts tool-call retries against the run's tool
	// retry budget (see ToolRetryPolicy).
	ToolRetriesUsed int       `json:"tool_retries_used,omitempty"`
	Usage           llm.Usage `json:"usage"`
	CostUSD         float64   `json:"cost_usd"`
	// CostUnknown is true when some call's model had no price, so CostUSD
	// is too low.
	CostUnknown bool      `json:"cost_unknown,omitempty"`
	Output      string    `json:"output,omitempty"`
	Error       *RunError `json:"error,omitempty"`
	// Approvals holds every approval decision of the run, by tool call ID.
	Approvals map[string]Decision `json:"approvals,omitempty"`
	// Budget is the run's spending limits.
	Budget Budget `json:"budget,omitzero"`
	// ToolCalls counts tool calls the model made, rejected ones included.
	ToolCalls int `json:"tool_calls,omitempty"`
	// ActiveMS is the time spent running, summed over Run and Resume calls.
	ActiveMS int64 `json:"active_ms,omitempty"`
	// Stage is the stage the run is in (empty is StageAct).
	Stage Stage `json:"stage,omitempty"`
	// Plan is the model's plan, if the run had a plan stage.
	Plan string `json:"plan,omitempty"`
	// ReportPrompt is the report-stage instruction, if the run has one.
	ReportPrompt string `json:"report_prompt,omitempty"`
	// Fixes counts answers the Validator sent back.
	Fixes     int       `json:"fixes,omitempty"`
	CreatedAt time.Time `json:"created_at"`
	UpdatedAt time.Time `json:"updated_at"`
}

// CheckpointSchemaVersion is the schema_version of checkpoints this package
// writes.
const CheckpointSchemaVersion = 1

// Checkpoint is a saved State.
type Checkpoint struct {
	SchemaVersion int `json:"schema_version"`
	// Version is 1 for a run's first save and goes up by one with each
	// save. A Checkpointer refuses any other number, so two processes that
	// resume the same run can't overwrite each other's progress.
	Version int   `json:"version"`
	State   State `json:"state"`
}

var (
	// ErrNotFound means there is no checkpoint for the run.
	ErrNotFound = errors.New("ardvane: run not found")
	// ErrConflict means a checkpoint's Version is not the stored version
	// plus one: someone else saved the run, or the run ID is taken.
	ErrConflict = errors.New("ardvane: checkpoint version conflict")
)

// Checkpointer stores the latest checkpoint of each run.
//
// Implementations must be safe for concurrent use, must store a copy (later
// changes to the caller's State must not affect it) and must make Save
// atomic: of two Saves with the same Version, exactly one succeeds.
// harnesstest.TestCheckpointer checks all of this.
type Checkpointer interface {
	// Save stores cp if cp.Version is the stored version plus one (1 for a
	// new run). Otherwise it returns ErrConflict.
	Save(ctx context.Context, cp Checkpoint) error
	// Load returns the latest checkpoint, or ErrNotFound.
	Load(ctx context.Context, runID string) (Checkpoint, error)
}
