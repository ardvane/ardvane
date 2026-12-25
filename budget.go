package harnesscore

import (
	"encoding/json"
	"errors"
	"fmt"
	"time"
)

// Budget caps what a run may spend, summed over all its Run and Resume
// calls. A zero field means no limit. A run that reaches a limit fails with
// FailBudget.
//
// Tokens and cost are checked before each model call and each batch of
// tool calls, so a run can go over by at most the model call that crossed
// the line. Tool calls are checked before a batch runs: a batch that would
// go over fails the run before any of its calls run. Wall time also bounds calls in progress: when it runs
// out, the call in progress is stopped.
type Budget struct {
	// Tokens caps all tokens of all model calls: input, output and cache.
	Tokens int
	// CostUSD caps the run's cost. It needs a price for the run's model
	// (WithPricing): a run whose cost can't be measured fails rather than
	// spending without a limit.
	CostUSD float64
	// WallTime caps the time spent running. Time suspended for approval,
	// cancelled or crashed doesn't count.
	WallTime time.Duration
	// ToolCalls caps how many tool calls the model may make, rejected ones
	// included.
	ToolCalls int
}

type budgetJSON struct {
	Tokens     int     `json:"tokens,omitempty"`
	CostUSD    float64 `json:"cost_usd,omitempty"`
	WallTimeMS int64   `json:"wall_time_ms,omitempty"`
	ToolCalls  int     `json:"tool_calls,omitempty"`
}

// MarshalJSON writes WallTime as wall_time_ms.
func (b Budget) MarshalJSON() ([]byte, error) {
	return json.Marshal(budgetJSON{Tokens: b.Tokens, CostUSD: b.CostUSD, WallTimeMS: b.WallTime.Milliseconds(), ToolCalls: b.ToolCalls})
}

// UnmarshalJSON reads what MarshalJSON writes.
func (b *Budget) UnmarshalJSON(data []byte) error {
	var w budgetJSON
	if err := json.Unmarshal(data, &w); err != nil {
		return err
	}
	*b = Budget{Tokens: w.Tokens, CostUSD: w.CostUSD, WallTime: time.Duration(w.WallTimeMS) * time.Millisecond, ToolCalls: w.ToolCalls}
	return nil
}

// IsZero reports whether b sets no limit.
func (b Budget) IsZero() bool { return b == Budget{} }

func (b Budget) validate() error {
	if b.Tokens < 0 || b.CostUSD < 0 || b.WallTime < 0 || b.ToolCalls < 0 {
		return errors.New("budget limits must not be negative")
	}
	return nil
}

// or fills b's unset limits from d.
func (b Budget) or(d Budget) Budget {
	if b.Tokens == 0 {
		b.Tokens = d.Tokens
	}
	if b.CostUSD == 0 {
		b.CostUSD = d.CostUSD
	}
	if b.WallTime == 0 {
		b.WallTime = d.WallTime
	}
	if b.ToolCalls == 0 {
		b.ToolCalls = d.ToolCalls
	}
	return b
}

// WithBudget sets the default budget for runs. A RunSpec's Budget
// overrides it field by field.
func WithBudget(b Budget) Option { return func(e *Engine) { e.budget = b } }

// errWallTime is the cancellation cause when a run's wall-time budget runs
// out. It never changes after init.
var errWallTime = errors.New("harnesscore: wall-time budget used up")

// activeTime is the run's time spent running so far.
func (r *run) activeTime() time.Duration {
	return time.Duration(r.baseActiveMS)*time.Millisecond + time.Since(r.started)
}

// overBudget returns a FailBudget error if the run has used up a limit.
func (r *run) overBudget() *RunError {
	b := r.st.Budget
	switch {
	case b.Tokens > 0 && totalTokens(r.st) >= b.Tokens:
		return budgetErr("used %d tokens of a budget of %d", totalTokens(r.st), b.Tokens)
	case b.CostUSD > 0 && r.st.CostUnknown:
		return budgetErr("the run has a cost budget, but the cost of its model calls is unknown (no price for the model; see WithPricing)")
	case b.CostUSD > 0 && r.st.CostUSD >= b.CostUSD:
		return budgetErr("spent $%.4f of a budget of $%.4f", r.st.CostUSD, b.CostUSD)
	case b.WallTime > 0 && r.activeTime() >= b.WallTime:
		return wallTimeErr(b.WallTime)
	}
	return nil
}

// overToolBudget returns a FailBudget error if running n more tool calls
// would exceed the run's limit.
func (r *run) overToolBudget(n int) *RunError {
	if b := r.st.Budget.ToolCalls; b > 0 && r.st.ToolCalls+n > b {
		return budgetErr("the model asked for %d more tool calls, but %d of a budget of %d are used", n, r.st.ToolCalls, b)
	}
	return nil
}

func totalTokens(st State) int {
	u := st.Usage
	return u.InputTokens + u.OutputTokens + u.CacheReadTokens + u.CacheWriteTokens
}

func wallTimeErr(d time.Duration) *RunError {
	return budgetErr("ran for the whole wall-time budget of %s", d)
}

func budgetErr(format string, args ...any) *RunError {
	return &RunError{Kind: FailBudget, Message: fmt.Sprintf(format, args...)}
}
