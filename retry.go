package harnesscore

import (
	"context"
	"errors"
	"math/rand/v2"
	"time"

	"github.com/harnesscore/harnesscore/llm"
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
	d := p.BaseDelay << min(n-1, 20)
	if d <= 0 || d > p.MaxDelay {
		d = p.MaxDelay
	}
	d = d/2 + rand.N(d/2+1) // jitter in [d/2, d]
	var le *llm.Error
	if errors.As(err, &le) && le.RetryAfter > 0 {
		if le.RetryAfter > p.MaxDelay {
			return 0, false
		}
		d = max(d, le.RetryAfter)
	}
	return d, true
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
