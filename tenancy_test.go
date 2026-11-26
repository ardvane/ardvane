package harnesscore_test

// Principle 16: many tenants share one process. Configuration lives on each
// Engine, and one tenant can't starve another.

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/harnesscore/harnesscore"
	"github.com/harnesscore/harnesscore/llm"
	"github.com/harnesscore/harnesscore/store/memstore"
)

type funcClient func(ctx context.Context, req llm.Request) (llm.Response, error)

func (f funcClient) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	return f(ctx, req)
}

func answer(model string) llm.Response {
	return llm.Response{
		Message:    llm.Message{Role: llm.RoleAssistant, Parts: []llm.Part{llm.TextPart("ok")}},
		StopReason: llm.StopEndTurn, Model: model, Usage: llm.Usage{InputTokens: 1, OutputTokens: 1},
	}
}

// Two differently configured Engines run side by side (under -race) and
// never see each other's settings.
func TestTwoEnginesRunConcurrently(t *testing.T) {
	client := funcClient(func(_ context.Context, req llm.Request) (llm.Response, error) { return answer(req.Model), nil })
	a := newEngine(t, client, memstore.New(), harnesscore.WithPricing(llm.PriceTable{"m": {InputPerMTok: 1e6, OutputPerMTok: 1e6}}))
	b := newEngine(t, client, memstore.New(), harnesscore.WithPricing(llm.PriceTable{"m": {InputPerMTok: 5e6, OutputPerMTok: 5e6}}),
		harnesscore.WithLimiter(harnesscore.NewTenantLimiter(harnesscore.Limits{Runs: 2, LLMCalls: 1})))

	var wg sync.WaitGroup
	errs := make(chan error, 100)
	for i := range 25 {
		for _, c := range []struct {
			e    *harnesscore.Engine
			cost float64
		}{{a, 2}, {b, 10}} {
			wg.Go(func() {
				st, err := c.e.Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x", Tenant: fmt.Sprint("t", i%3)})
				if err != nil {
					errs <- err
				} else if st.CostUSD != c.cost {
					errs <- fmt.Errorf("cost %v, want %v: engines shared pricing", st.CostUSD, c.cost)
				}
			})
		}
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
}

// Noisy neighbour: tenant A floods a provider that answers 429 when more
// than four calls are in flight. With per-tenant limits, tenant B's runs
// still get through quickly, and nobody sees a 429.
func TestNoisyNeighbour(t *testing.T) {
	const capacity = 4
	var inFlight, rejected atomic.Int32
	provider := funcClient(func(ctx context.Context, req llm.Request) (llm.Response, error) {
		if inFlight.Add(1) > capacity {
			inFlight.Add(-1)
			rejected.Add(1)
			return llm.Response{}, &llm.Error{Provider: "fake", Kind: llm.ErrRateLimit, Status: 429}
		}
		defer inFlight.Add(-1)
		select {
		case <-time.After(20 * time.Millisecond):
		case <-ctx.Done():
			return llm.Response{}, ctx.Err()
		}
		return answer(req.Model), nil
	})
	e := newEngine(t, provider, memstore.New(),
		harnesscore.WithLimiter(harnesscore.NewTenantLimiter(harnesscore.Limits{LLMCalls: capacity / 2})))

	var wg sync.WaitGroup
	var aFailed atomic.Int32
	for range 100 {
		wg.Go(func() {
			if _, err := e.Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x", Tenant: "noisy"}); err != nil {
				aFailed.Add(1)
			}
		})
	}
	time.Sleep(30 * time.Millisecond) // let the flood build up

	var slowest time.Duration
	for range 5 {
		start := time.Now()
		if _, err := e.Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x", Tenant: "quiet"}); err != nil {
			t.Errorf("quiet tenant's run failed: %v", err)
		}
		slowest = max(slowest, time.Since(start))
	}
	wg.Wait()
	// The flood alone takes about 100/2 × 20ms = 1s; a quiet run needs ~20ms.
	if slowest > 400*time.Millisecond {
		t.Errorf("quiet tenant's slowest run took %v: starved by the noisy one", slowest)
	}
	if n := rejected.Load(); n != 0 {
		t.Errorf("provider rejected %d calls: limits didn't keep load under its capacity", n)
	}
	if n := aFailed.Load(); n != 0 {
		t.Errorf("%d of the noisy tenant's runs failed", n)
	}
}

// A 429 storm can't multiply calls: every run makes at most MaxAttempts
// calls per model call, then fails.
func TestRetryStormIsBounded(t *testing.T) {
	var calls atomic.Int32
	provider := funcClient(func(context.Context, llm.Request) (llm.Response, error) {
		calls.Add(1)
		return llm.Response{}, &llm.Error{Provider: "fake", Kind: llm.ErrRateLimit, Status: 429}
	})
	e := newEngine(t, provider, memstore.New())
	var wg sync.WaitGroup
	for range 20 {
		wg.Go(func() { _, _ = e.Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x"}) })
	}
	wg.Wait()
	if got := calls.Load(); got != 20*3 {
		t.Errorf("%d provider calls for 20 runs, want %d", got, 20*3)
	}
}
