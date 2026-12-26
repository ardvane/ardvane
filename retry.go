package ardvane

import (
	"context"
	"errors"
	"math/rand/v2"
	"time"

	"github.com/ardvane/ardvane/llm"
)

// RetryPolicy says when a failed model call is sent again. Only errors that
// llm.IsRetryable accepts are retried (rate limits, overload, timeouts,
// server and network errors); anything else fails the run at once.
//
// Waits grow exponentially with random jitter, so many runs hit by the same
// 429 storm don't retry in lockstep. Budget caps retries over the whole run,
// so a struggling provider can't multiply one run's calls without bound.
type RetryPolicy struct {
	// MaxAttempts is the most provider calls per model call, including the
	// first. 1 disables retries.
	MaxAttempts int
	// Budget is the most retries in one run.
	Budget int
	// BaseDelay is the wait before the first retry; it doubles each time.
	BaseDelay time.Duration
	// MaxDelay caps a wait. A provider asking for a longer wait
	// (Retry-After) is not retried.
	MaxDelay time.Duration
}

// DefaultRetryPolicy is used when an Engine is given none.
func DefaultRetryPolicy() RetryPolicy {
	return RetryPolicy{MaxAttempts: 3, Budget: 10, BaseDelay: time.Second, MaxDelay: 30 * time.Second}
}

func (p RetryPolicy) normalized() RetryPolicy {
	d := DefaultRetryPolicy()
	if p.MaxAttempts < 1 {
		p.MaxAttempts = 1
	}
	if p.Budget < 0 {
		p.Budget = 0
	}
	if p.BaseDelay <= 0 {
		p.BaseDelay = d.BaseDelay
	}
	if p.MaxDelay < p.BaseDelay {
		p.MaxDelay = p.BaseDelay
	}
	return p
}

// delay returns the wait before retry number n (1-based) after err, and
// false if the call should not be retried.
func (p RetryPolicy) delay(n int, err error) (time.Duration, bool) {
	if !llm.IsRetryable(err) {
		return 0, false
	}
	d := backoff(p.BaseDelay, p.MaxDelay, n)
	var le *llm.Error
	if errors.As(err, &le) && le.RetryAfter > 0 {
		if le.RetryAfter > p.MaxDelay {
			return 0, false
		}
		d = max(d, le.RetryAfter)
	}
	return d, true
}

// backoff returns the wait before retry number n (1-based): base doubled
// n-1 times, capped at max, with random jitter in [d/2, d].
func backoff(base, max time.Duration, n int) time.Duration {
	d := base << min(n-1, 20)
	if d <= 0 || d > max {
		d = max
	}
	return d/2 + rand.N(d/2+1)
}

// ToolRetryPolicy says when the engine retries a tool call that failed
// with a temporary error (tools.Result.Temporary) instead of handing the
// error to the model.
//
// Live evals showed every model giving up on a tool after one or two
// temporary failures and telling the user to try later, so the harness
// retries for them. It does so only when repeating the call is safe: the
// tool is RiskRead, or Idempotent (every attempt carries the same
// IdempotencyKey). A write that isn't idempotent is never repeated behind
// the model's back; the model sees the error and decides.
//
// Retries happen inside one tool call: they share the call's timeout, the
// journal records one call with the final result, and the model sees only
// that result. Budget caps retries over the whole run.
type ToolRetryPolicy struct {
	// MaxAttempts is the most tries per tool call, including the first.
	// 1 disables retries.
	MaxAttempts int
	// Budget is the most tool retries in one run.
	Budget int
	// BaseDelay is the wait before the first retry; it doubles each time.
	BaseDelay time.Duration
	// MaxDelay caps a wait.
	MaxDelay time.Duration
}

// DefaultToolRetryPolicy is used when an Engine is given none.
func DefaultToolRetryPolicy() ToolRetryPolicy {
	return ToolRetryPolicy{MaxAttempts: 3, Budget: 10, BaseDelay: 500 * time.Millisecond, MaxDelay: 5 * time.Second}
}

func (p ToolRetryPolicy) normalized() ToolRetryPolicy {
	d := DefaultToolRetryPolicy()
	if p.MaxAttempts < 1 {
		p.MaxAttempts = 1
	}
	if p.Budget < 0 {
		p.Budget = 0
	}
	if p.BaseDelay <= 0 {
		p.BaseDelay = d.BaseDelay
	}
	if p.MaxDelay < p.BaseDelay {
		p.MaxDelay = p.BaseDelay
	}
	return p
}

func sleep(ctx context.Context, d time.Duration) error {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}
