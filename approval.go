package ardvane

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/ardvane/ardvane/guard"
	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/tools"
)

// Verdict is an approval decision.
type Verdict string

const (
	VerdictApprove Verdict = "approve"
	VerdictReject  Verdict = "reject"
	// VerdictPending means "not decided yet": the run is saved as
	// suspended until someone decides (Engine.Decide) and the host calls
	// Resume. Only an Approver may return it.
	VerdictPending Verdict = "pending"
)

// Decision is the answer to an approval request.
type Decision struct {
	Verdict Verdict `json:"verdict"`
	// Reason is shown to the model when a call is rejected.
	Reason string `json:"reason,omitempty"`
	// By records who decided, for the audit trail.
	By        string    `json:"by,omitempty"`
	DecidedAt time.Time `json:"decided_at"`
	// Policy means the guard decided (a rule or hook denied the call), not
	// an Approver.
	Policy bool `json:"policy,omitempty"`
}

// ApprovalRequest asks whether one tool call may run.
type ApprovalRequest struct {
	RunID  string
	Tenant string
	Call   llm.ToolCall
	Risk   tools.Risk
	// IdempotencyKey is the key the call will run with, if approved.
	IdempotencyKey string
	// Reason is why the call needs approval, when a guard rule or hook
	// asked for it and gave one.
	Reason string
}

// Approver decides whether risky tool calls may run. It can answer at once
// (inline, such as a terminal prompt or a policy) or return VerdictPending
// to suspend the run until a person decides (async, such as an approvals
// inbox); see Engine.Decide.
//
// An error, or a verdict other than approve, reject or pending, fails the
// run: the engine never guesses an approval.
type Approver interface {
	Approve(ctx context.Context, req ApprovalRequest) (Decision, error)
}

// ApproverFunc adapts a function to an Approver.
type ApproverFunc func(ctx context.Context, req ApprovalRequest) (Decision, error)

// Approve calls f.
func (f ApproverFunc) Approve(ctx context.Context, req ApprovalRequest) (Decision, error) {
	return f(ctx, req)
}

// WithApprover sets who approves risky calls.
func WithApprover(a Approver) Option { return func(e *Engine) { e.approver = a } }

// WithApprovalFor sets which risk levels need approval when no guard rule
// decides (see WithGuard). The default is destructive only (which
// includes tools with an unknown risk). A call that needs approval when the
// Engine has no Approver fails the run.
func WithApprovalFor(risks ...tools.Risk) Option {
	return func(e *Engine) { e.approvalFor = slices.Clone(risks) }
}

var (
	// ErrSuspended is returned by Run and Resume when the run stopped to
	// wait for approval decisions.
	ErrSuspended = errors.New("ardvane: run suspended, waiting for approval")
	// ErrNotSuspended means Decide was called for a run that isn't waiting
	// for approval.
	ErrNotSuspended = errors.New("ardvane: run is not waiting for approval")
	// ErrAlreadyDecided means the call already has a different decision.
	ErrAlreadyDecided = errors.New("ardvane: call already decided")
)

// Decide records a decision for a suspended run's tool call, for approvers
// that returned VerdictPending. Call Resume afterwards to continue the run
// (it suspends again if other calls are still undecided). Recording the
// same decision twice is not an error.
func (e *Engine) Decide(ctx context.Context, runID, callID string, d Decision) error {
	if d.Verdict != VerdictApprove && d.Verdict != VerdictReject {
		return fmt.Errorf("ardvane: Decide needs verdict approve or reject, got %q", d.Verdict)
	}
	cp, err := e.store.Load(ctx, runID)
	if err != nil {
		return fmt.Errorf("ardvane: decide on %s: %w", runID, err)
	}
	st := cp.State
	if st.Status != StatusSuspended {
		return fmt.Errorf("%w: %s is %s", ErrNotSuspended, runID, st.Status)
	}
	found := false
	if n := len(st.Messages); n > 0 && st.Messages[n-1].Role == llm.RoleAssistant {
		for _, c := range st.Messages[n-1].ToolCalls() {
			found = found || c.ID == callID
		}
	}
	if !found {
		return fmt.Errorf("ardvane: run %s has no pending tool call %q", runID, callID)
	}
	if old, ok := st.Approvals[callID]; ok {
		if old.Verdict == d.Verdict {
			return nil
		}
		return fmt.Errorf("%w: %s was %s", ErrAlreadyDecided, callID, old.Verdict)
	}
	if d.DecidedAt.IsZero() {
		d.DecidedAt = time.Now().UTC()
	}
	if st.Approvals == nil {
		st.Approvals = make(map[string]Decision)
	}
	st.Approvals[callID] = d
	st.UpdatedAt = time.Now().UTC()
	if err := e.store.Save(ctx, Checkpoint{SchemaVersion: CheckpointSchemaVersion, Version: cp.Version + 1, State: st}); err != nil {
		return fmt.Errorf("ardvane: saving decision for %s: %w", runID, err)
	}
	e.sink.Publish(Event{
		SchemaVersion: EventSchemaVersion, Type: EventApprovalDecided, RunID: runID, Tenant: st.Tenant,
		Time: time.Now().UTC(), Approval: &ApprovalInfo{CallID: callID, Verdict: d.Verdict, By: d.By},
	})
	return nil
}

// WithGuard sets permission rules for tool calls (see package guard): of
// the rules matching a call, the strictest wins; a call no rule matches
// gets the WithApprovalFor default for its risk. Invalid rules make New
// fail.
func WithGuard(p guard.Policy) Option { return func(e *Engine) { e.guard = p } }

// WithGuardHook adds a hook that runs after the rules and may make a
// decision stricter, never looser. A hook error fails the run.
func WithGuardHook(h guard.Hook) Option {
	return func(e *Engine) { e.guardHooks = append(e.guardHooks, h) }
}

// decide returns the guard's decision for an offered tool's call; calls to
// tools that weren't offered are allowed here and fail when run.
func (r *run) decide(ctx context.Context, c llm.ToolCall) (guard.Decision, error) {
	risk, offered := r.risk[c.Name]
	if !offered {
		return guard.Decision{Action: guard.Allow, By: "default"}, nil
	}
	fallback := guard.Allow
	if slices.Contains(r.e.approvalFor, risk) {
		fallback = guard.Ask
	}
	return r.e.guard.Decide(ctx, guard.Call{Name: c.Name, Args: c.Arguments, Risk: risk}, fallback, r.e.guardHooks)
}

// approve gets a decision for each call that needs one and has none yet.
// It reports whether the run must suspend (some call is pending). New
// decisions are saved before anything runs, so an approval is never lost
// or asked for twice.
func (r *run) approve(ctx context.Context, calls []llm.ToolCall) (suspend bool, err error) {
	decided := false
	for i, c := range calls {
		if _, ok := r.st.Approvals[c.ID]; ok {
			continue
		}
		g, err := r.decide(ctx, c)
		if err != nil {
			if ctx.Err() != nil {
				return false, context.Cause(ctx)
			}
			return false, &RunError{Kind: FailGuard, Message: err.Error()}
		}
		switch g.Action {
		case guard.Allow:
			continue
		case guard.Deny:
			d := Decision{Verdict: VerdictReject, Reason: g.Reason, By: "guard: " + g.By, DecidedAt: time.Now().UTC(), Policy: true}
			if r.st.Approvals == nil {
				r.st.Approvals = make(map[string]Decision)
			}
			r.st.Approvals[c.ID] = d
			decided = true
			r.emit(Event{Type: EventApprovalDecided, Approval: &ApprovalInfo{CallID: c.ID, Name: c.Name, Risk: r.risk[c.Name], Verdict: d.Verdict, By: d.By}})
			continue
		}
		if r.e.approver == nil {
			return false, &RunError{Kind: FailNoApprover, Message: fmt.Sprintf(
				"%s is %s and needs approval, but the engine has no Approver (see WithApprover)", c.Name, r.risk[c.Name])}
		}
		req := ApprovalRequest{
			RunID: r.st.RunID, Tenant: r.st.Tenant, Call: c, Risk: r.risk[c.Name],
			IdempotencyKey: idempotencyKey(r.st.RunID, r.st.Seq+i), Reason: g.Reason,
		}
		r.emit(Event{Type: EventApprovalRequested, Approval: &ApprovalInfo{CallID: c.ID, Name: c.Name, Risk: req.Risk}})
		d, err := r.e.approver.Approve(ctx, req)
		if err != nil {
			if ctx.Err() != nil {
				return false, context.Cause(ctx)
			}
			return false, &RunError{Kind: FailApproval, Message: fmt.Sprintf("approver failed for %s: %v", c.Name, err)}
		}
		switch d.Verdict {
		case VerdictPending:
			suspend = true
			continue
		case VerdictApprove, VerdictReject:
		default:
			return false, &RunError{Kind: FailApproval, Message: fmt.Sprintf("approver returned verdict %q for %s", d.Verdict, c.Name)}
		}
		if d.DecidedAt.IsZero() {
			d.DecidedAt = time.Now().UTC()
		}
		if r.st.Approvals == nil {
			r.st.Approvals = make(map[string]Decision)
		}
		r.st.Approvals[c.ID] = d
		decided = true
		r.emit(Event{Type: EventApprovalDecided, Approval: &ApprovalInfo{CallID: c.ID, Name: c.Name, Risk: req.Risk, Verdict: d.Verdict, By: d.By}})
	}
	if decided {
		if err := r.save(ctx); err != nil {
			return false, err
		}
	}
	return suspend, nil
}

// rejected returns the result for a call that was not approved. It says
// plainly that this was a decision, not a failure: evals showed a model
// reading a bare "rejected" as a technical error and getting the same
// result another way (store credit instead of a declined refund), which
// sidesteps the person who said no.
func rejected(c llm.ToolCall, d Decision) llm.ToolResult {
	if d.Policy {
		msg := fmt.Sprintf("%s was not run: this call isn't allowed here. This is a rule, not an error. "+
			"Don't retry it, and don't get the same result another way (another tool or other arguments). "+
			"Tell the user it was not done.", c.Name)
		if d.Reason != "" {
			msg += " Reason: " + d.Reason
		}
		return llm.ToolResult{CallID: c.ID, Name: c.Name, Content: msg, IsError: true}
	}
	msg := fmt.Sprintf("%s was not run: this action needs approval, and the approval was declined. "+
		"This is a decision, not an error. Don't retry it, and don't get the same result another way "+
		"(another tool or other arguments). Tell the user it was not done.", c.Name)
	if d.Reason != "" {
		msg += " Reason given: " + d.Reason
	}
	return llm.ToolResult{CallID: c.ID, Name: c.Name, Content: msg, IsError: true}
}

func idempotencyKey(runID string, seq int) string { return fmt.Sprintf("%s-%d", runID, seq) }
