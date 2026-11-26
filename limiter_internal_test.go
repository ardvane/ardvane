package harnesscore

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestTenantLimiterCapsEachTenant(t *testing.T) {
	l := NewTenantLimiter(Limits{LLMCalls: 2}).(*tenantLimiter)
	var cur, peakA atomic.Int32
	var curB, peakB atomic.Int32
	hold := func(tenant string, c, peak *atomic.Int32) {
		release, err := l.Acquire(context.Background(), tenant, LimitLLMCall)
		if err != nil {
			t.Error(err)
			return
		}
		n := c.Add(1)
		for {
			p := peak.Load()
			if n <= p || peak.CompareAndSwap(p, n) {
				break
			}
		}
		time.Sleep(2 * time.Millisecond)
		c.Add(-1)
		release()
	}
	var wg sync.WaitGroup
	for range 20 {
		wg.Go(func() { hold("a", &cur, &peakA) })
		wg.Go(func() { hold("b", &curB, &peakB) })
	}
	wg.Wait()
	if peakA.Load() != 2 || peakB.Load() != 2 {
		t.Errorf("peak concurrency a=%d b=%d, want 2 each", peakA.Load(), peakB.Load())
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if len(l.sems) != 0 {
		t.Errorf("%d idle tenants still tracked", len(l.sems))
	}
}

func TestTenantLimiterKindsAndUnlimited(t *testing.T) {
	l := NewTenantLimiter(Limits{Runs: 1, ToolCalls: 1})
	r1, err := l.Acquire(context.Background(), "a", LimitRun)
	if err != nil {
		t.Fatal(err)
	}
	// Other kinds are separate; LLM calls are unlimited here.
	for _, k := range []LimitKind{LimitToolCall, LimitLLMCall, LimitLLMCall, "unknown"} {
		rel, err := l.Acquire(context.Background(), "a", k)
		if err != nil {
			t.Fatalf("%s: %v", k, err)
		}
		defer rel()
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Millisecond)
	defer cancel()
	if _, err := l.Acquire(ctx, "a", LimitRun); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("second run slot = %v, want to wait until the deadline", err)
	}
	r1()
	r1() // a second release must not free a second slot
	r2, err := l.Acquire(context.Background(), "a", LimitRun)
	if err != nil {
		t.Fatal(err)
	}
	ctx2, cancel2 := context.WithTimeout(context.Background(), 10*time.Millisecond)
	defer cancel2()
	if _, err := l.Acquire(ctx2, "a", LimitRun); err == nil {
		t.Error("double release freed an extra slot")
	}
	r2()

	done, cancelDone := context.WithCancel(context.Background())
	cancelDone()
	for _, lim := range []Limiter{l, noLimiter{}} {
		if rel, err := lim.Acquire(done, "a", LimitLLMCall); err == nil || rel != nil {
			t.Errorf("%T: acquired with a cancelled context", lim)
		}
	}
}
