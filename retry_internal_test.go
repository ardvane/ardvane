package ardvane

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/ardvane/ardvane/llm"
)

func TestRetryDelay(t *testing.T) {
	p := RetryPolicy{MaxAttempts: 5, Budget: 5, BaseDelay: 100 * time.Millisecond, MaxDelay: time.Second}.normalized()
	rate := &llm.Error{Kind: llm.ErrRateLimit}
	for n, full := range map[int]time.Duration{1: 100 * time.Millisecond, 2: 200 * time.Millisecond, 3: 400 * time.Millisecond, 5: time.Second, 60: time.Second} {
		for range 50 {
			d, ok := p.delay(n, rate)
			if !ok || d < full/2 || d > full {
				t.Fatalf("retry %d: delay %v (ok %v), want jitter in [%v, %v]", n, d, ok, full/2, full)
			}
		}
	}
	if _, ok := p.delay(1, &llm.Error{Kind: llm.ErrAuth}); ok {
		t.Error("auth error retried")
	}
	if _, ok := p.delay(1, errors.New("unknown")); ok {
		t.Error("unknown error retried")
	}
	if d, ok := p.delay(1, &llm.Error{Kind: llm.ErrRateLimit, RetryAfter: 700 * time.Millisecond}); !ok || d != 700*time.Millisecond {
		t.Errorf("Retry-After ignored: %v %v", d, ok)
	}
	if _, ok := p.delay(1, &llm.Error{Kind: llm.ErrRateLimit, RetryAfter: 2 * time.Second}); ok {
		t.Error("retried although the provider asked for a wait longer than MaxDelay")
	}
}

func TestRetryPolicyNormalized(t *testing.T) {
	p := RetryPolicy{MaxAttempts: 0, Budget: -1, BaseDelay: 0, MaxDelay: 0}.normalized()
	if p.MaxAttempts != 1 || p.Budget != 0 || p.BaseDelay != time.Second || p.MaxDelay != time.Second {
		t.Errorf("normalized = %+v", p)
	}
	if d := DefaultRetryPolicy(); d.MaxAttempts != 3 || d.Budget != 10 {
		t.Errorf("default = %+v", d)
	}
}

func TestToolRetryPolicyNormalized(t *testing.T) {
	p := ToolRetryPolicy{MaxAttempts: 0, Budget: -1, BaseDelay: 0, MaxDelay: 0}.normalized()
	if p.MaxAttempts != 1 || p.Budget != 0 || p.BaseDelay != 500*time.Millisecond || p.MaxDelay != 500*time.Millisecond {
		t.Errorf("normalized = %+v", p)
	}
	if d := DefaultToolRetryPolicy(); d.MaxAttempts != 3 || d.Budget != 10 || d.BaseDelay != 500*time.Millisecond || d.MaxDelay != 5*time.Second {
		t.Errorf("default = %+v", d)
	}
	if p := (ToolRetryPolicy{MaxAttempts: 5, Budget: 2, BaseDelay: time.Second, MaxDelay: time.Minute}).normalized(); p.MaxAttempts != 5 || p.Budget != 2 || p.MaxDelay != time.Minute {
		t.Errorf("a valid policy changed: %+v", p)
	}
}

func TestBackoffGrowsAndIsCapped(t *testing.T) {
	for range 50 {
		if d := backoff(100*time.Millisecond, time.Second, 1); d < 50*time.Millisecond || d > 100*time.Millisecond {
			t.Fatalf("first wait %s, want 50-100ms", d)
		}
		if d := backoff(100*time.Millisecond, time.Second, 3); d < 200*time.Millisecond || d > 400*time.Millisecond {
			t.Fatalf("third wait %s, want 200-400ms", d)
		}
		if d := backoff(100*time.Millisecond, time.Second, 40); d < 500*time.Millisecond || d > time.Second {
			t.Fatalf("capped wait %s, want 0.5-1s", d)
		}
	}
}

func TestSleepStopsOnCancel(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	start := time.Now()
	if err := sleep(ctx, time.Hour); err == nil || time.Since(start) > time.Second {
		t.Error("sleep ignored cancellation")
	}
	if err := sleep(context.Background(), time.Millisecond); err != nil {
		t.Error(err)
	}
}
