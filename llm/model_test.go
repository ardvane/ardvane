package llm

import (
	"context"
	"errors"
	"math"
	"strings"
	"testing"
	"time"
)

func TestPreferredModel(t *testing.T) {
	models := []ModelInfo{{ID: "gemini-3.5-flash"}, {ID: "gemini-flash-lite-latest"}, {ID: "gemini-3.5-flash-lite"}, {ID: "gemini-pro"}}
	cases := []struct {
		name  string
		prefs []string
		want  string
		ok    bool
	}{
		{"exact match wins over earlier substring", []string{"flash", "gemini-flash-lite-latest"}, "gemini-flash-lite-latest", true},
		{"first exact preference", []string{"gemini-pro", "gemini-3.5-flash"}, "gemini-pro", true},
		{"substring follows list order", []string{"flash-lite"}, "gemini-flash-lite-latest", true},
		{"substring fallback in preference order", []string{"missing", "pro"}, "gemini-pro", true},
		{"empty preference is ignored", []string{"", "pro"}, "gemini-pro", true},
		{"no match", []string{"claude"}, "", false},
		{"no preferences", nil, "", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := PreferredModel(models, tc.prefs)
			if got != tc.want || ok != tc.ok {
				t.Errorf("got %q,%v want %q,%v", got, ok, tc.want, tc.ok)
			}
		})
	}
}

// stubClient lets model tests control replies without importing llmtest
// (which imports this package).
type stubClient func(ctx context.Context, req Request) (Response, error)

func (f stubClient) Chat(ctx context.Context, req Request) (Response, error) { return f(ctx, req) }

func TestProbeModel(t *testing.T) {
	var seen Request
	ok := stubClient(func(_ context.Context, r Request) (Response, error) {
		seen = r
		return Response{StopReason: StopMaxTokens}, nil // a truncated reply still proves it works
	})
	if err := ProbeModel(context.Background(), ok, "m", time.Second); err != nil {
		t.Fatal(err)
	}
	if seen.Model != "m" || seen.MaxTokens <= 0 || seen.MaxTokens > 100 || len(seen.Messages) != 1 {
		t.Errorf("probe request = %+v, want a tiny request", seen)
	}

	fail := stubClient(func(context.Context, Request) (Response, error) {
		return Response{}, &Error{Provider: "p", Kind: ErrModelNotFound, Message: "retired"}
	})
	err := ProbeModel(context.Background(), fail, "old", time.Second)
	if KindOf(err) != ErrModelNotFound || !strings.Contains(err.Error(), "probe old") {
		t.Errorf("err = %v", err)
	}
}

// Lesson: a stalled model must fail in seconds, not after minutes of retries.
func TestProbeModelFailsFastOnStall(t *testing.T) {
	stall := stubClient(func(ctx context.Context, _ Request) (Response, error) {
		<-ctx.Done()
		return Response{}, ctx.Err()
	})
	start := time.Now()
	err := ProbeModel(context.Background(), stall, "slow", 50*time.Millisecond)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v, want deadline exceeded", err)
	}
	if time.Since(start) > time.Second {
		t.Error("probe did not respect its timeout")
	}

	// Zero timeout means the default, not "no timeout".
	var deadline time.Time
	check := stubClient(func(ctx context.Context, _ Request) (Response, error) {
		deadline, _ = ctx.Deadline()
		return Response{}, nil
	})
	_ = ProbeModel(context.Background(), check, "m", 0)
	if d := time.Until(deadline); d <= 0 || d > DefaultProbeTimeout {
		t.Errorf("default deadline in %s, want within %s", d, DefaultProbeTimeout)
	}
}

func TestPriceTableCost(t *testing.T) {
	table := PriceTable{
		"model-a":         {InputPerMTok: 1, OutputPerMTok: 4, CacheReadPerMTok: 0.1, CacheWritePerMTok: 1.25},
		"model-b":         {InputPerMTok: 2, OutputPerMTok: 8},
		"model-b-special": {InputPerMTok: 3, OutputPerMTok: 9},
	}
	u := Usage{InputTokens: 1_000_000, OutputTokens: 500_000, CacheReadTokens: 2_000_000, CacheWriteTokens: 400_000}

	cases := []struct {
		model string
		want  float64
		ok    bool
	}{
		{"model-a", 1 + 2 + 0.2 + 0.5, true},
		// Missing cache prices fall back to the input price (overestimate).
		{"model-b", 2 + 4 + 4 + 0.8, true},
		// Dated variant priced by prefix; the longest prefix wins.
		{"model-b-special-2026-01", 3 + 4.5 + 6 + 1.2, true},
		{"model-b-2026-01", 2 + 4 + 4 + 0.8, true},
		{"unknown", 0, false},
	}
	for _, c := range cases {
		got, ok := table.Cost(c.model, u)
		if ok != c.ok || math.Abs(got-c.want) > 1e-9 {
			t.Errorf("Cost(%q) = %v,%v want %v,%v", c.model, got, ok, c.want, c.ok)
		}
	}
	if got, ok := (PriceTable(nil)).Cost("model-a", u); ok || got != 0 {
		t.Error("nil table priced a model")
	}
}
