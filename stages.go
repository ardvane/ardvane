package harnesscore

import (
	"context"
	"fmt"
	"slices"

	"github.com/harnesscore/harnesscore/llm"
)

// Stage is the part of the run the model is working on. A run always acts;
// planning, reporting and validation are optional:
//
//	plan (RunSpec.PlanPrompt) → act → report (RunSpec.ReportPrompt) → validate (WithValidator)
//
// The stages are steps of one conversation, not separate agents: the engine
// adds an instruction as a user message and the model carries on. Each
// stage's model calls count as turns. Tools are offered in every stage, so
// a model that calls a tool while planning simply starts acting.
type Stage string

const (
	StagePlan   Stage = "plan"   // the model writes a plan before using tools
	StageAct    Stage = "act"    // the model works, with tools
	StageReport Stage = "report" // the model writes its final answer for the user
)

// DefaultPlanPrompt is a plan-stage instruction for RunSpec.PlanPrompt.
const DefaultPlanPrompt = "Before you start, write a short numbered plan of the steps you will take, in plain words. Don't carry out the steps yet: you will do that next."

// actPrompt moves the model from its plan to the work.
const actPrompt = "Now carry out your plan, using the tools as needed. Adjust the plan if you learn something that changes it."

// ValidationRequest asks whether a run's final answer is acceptable.
type ValidationRequest struct {
	RunID  string
	Tenant string
	// Output is the final answer to check.
	Output string
	// Messages is the conversation that led to it (a copy).
	Messages []llm.Message
	// Fixes is how many times the answer has already been sent back.
	Fixes int
}

// Validation is a Validator's verdict.
type Validation struct {
	OK bool
	// Feedback tells the model what is wrong, when OK is false. Say what
	// was expected, so it can correct itself.
	Feedback string
}

// Validator checks a run's final answer before the run completes, for
// example against a schema, a test or a second model. A rejected answer is
// sent back to the model with the feedback, up to the engine's fix limit
// (WithMaxFixes); after that the run fails with FailValidation.
//
// The check may run again for the same answer if the process stops before
// the verdict is saved, so it must not have side effects. An error fails
// the run: an answer is never accepted because its check broke.
type Validator interface {
	Validate(ctx context.Context, req ValidationRequest) (Validation, error)
}

// ValidatorFunc adapts a function to a Validator.
type ValidatorFunc func(ctx context.Context, req ValidationRequest) (Validation, error)

// Validate calls f.
func (f ValidatorFunc) Validate(ctx context.Context, req ValidationRequest) (Validation, error) {
	return f(ctx, req)
}

// DefaultMaxFixes is how many times a rejected answer is sent back to the
// model before the run fails.
const DefaultMaxFixes = 2

// WithValidator checks every run's final answer (see Validator).
func WithValidator(v Validator) Option { return func(e *Engine) { e.validator = v } }

// WithMaxFixes sets how many times a rejected answer is sent back to the
// model before the run fails (default DefaultMaxFixes; 0 fails at the
// first rejection).
func WithMaxFixes(n int) Option { return func(e *Engine) { e.maxFixes = n } }

// advance handles a finished reply (end_turn, no tool calls). It moves the
// run to its next stage and reports true, or reports false if text is the
// run's accepted final answer.
func (r *run) advance(ctx context.Context, text string) (bool, error) {
	switch r.st.Stage {
	case StagePlan:
		r.st.Plan = text
		r.into(StageAct, actPrompt)
		return true, nil
	case StageReport:
	default:
		if r.st.ReportPrompt != "" {
			r.into(StageReport, r.st.ReportPrompt)
			return true, nil
		}
	}
	if r.e.validator == nil {
		return false, nil
	}
	v, err := r.e.validator.Validate(ctx, ValidationRequest{
		RunID: r.st.RunID, Tenant: r.st.Tenant, Output: text,
		Messages: slices.Clone(r.st.Messages), Fixes: r.st.Fixes,
	})
	if err != nil {
		if ctx.Err() != nil {
			return false, context.Cause(ctx)
		}
		return false, &RunError{Kind: FailValidation, Message: fmt.Sprintf("validator failed: %v", err)}
	}
	r.emit(Event{Type: EventValidated, Validation: &ValidationInfo{OK: v.OK, Fixes: r.st.Fixes}})
	if v.OK {
		return false, nil
	}
	if r.st.Fixes >= r.e.maxFixes {
		return false, &RunError{Kind: FailValidation, Message: fmt.Sprintf(
			"the answer was rejected %d times; last feedback: %s", r.st.Fixes+1, v.Feedback)}
	}
	r.st.Fixes++
	r.into(StageAct, fixPrompt(v.Feedback))
	return true, nil
}

// into moves the run to stage s, telling the model with a user message.
func (r *run) into(s Stage, instruction string) {
	r.st.Stage = s
	r.st.Messages = append(r.st.Messages, llm.UserText(instruction))
	r.emit(Event{Type: EventStageStarted, Stage: s})
}

func fixPrompt(feedback string) string {
	msg := "Your answer did not pass validation, so it was not accepted."
	if feedback != "" {
		msg += " Feedback: " + feedback
	}
	return msg + " Fix the problem, then give your full answer again."
}
