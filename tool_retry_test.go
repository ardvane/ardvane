package ardvane_test

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ardvane/ardvane"
	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/llm/llmtest"
	"github.com/ardvane/ardvane/store/memstore"
	"github.com/ardvane/ardvane/tools"
)

// flakySource offers tools that fail with a temporary error for their first
// failures[name] calls, then succeed. It records every call's request.
type flakySource struct {
	defs     []tools.Def
	failures map[string]int
	// permanent makes a tool's failures plain errors, not temporary ones.
	permanent map[string]bool

	mu    sync.Mutex
	calls []tools.Request
}

func (s *flakySource) List(context.Context) ([]tools.Def, error) { return s.defs, nil }

func (s *flakySource) Call(_ context.Context, req tools.Request) (tools.Result, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.calls = append(s.calls, req)
	name := req.Call.Name
	if s.failures[name] > 0 {
		s.failures[name]--
		if s.permanent[name] {
			return tools.Errorf("%s: no such order", name), nil
		}
		return tools.Temporaryf("%s is temporarily unavailable.", name), nil
	}
	return tools.Result{Content: name + " ok"}, nil
}

func (s *flakySource) count(name string) int {
	s.mu.Lock()
	defer s.mu.Unlock()
	n := 0
	for _, c := range s.calls {
		if c.Call.Name == name {
			n++
		}
	}
	return n
}

func fastToolRetry() ardvane.ToolRetryPolicy {
	return ardvane.ToolRetryPolicy{MaxAttempts: 3, Budget: 10, BaseDelay: time.Millisecond, MaxDelay: 2 * time.Millisecond}
}

// runOneCall runs a model that calls tool once and then answers, and returns
// the final state and the result the model saw.
func runOneCall(t *testing.T, src tools.Source, tool string, opts ...ardvane.Option) (ardvane.State, *llm.ToolResult, *recorder, *memstore.Store) {
	t.Helper()
	store := memstore.New()
	rec := &recorder{}
	client := llmtest.NewScripted(llmtest.Reply(call("c1", tool, `{"order_id":42}`)), text("done"))
	opts = append([]ardvane.Option{ardvane.WithToolRetry(fastToolRetry()), ardvane.WithEvents(rec)}, opts...)
	e := newEngine(t, client, store, opts...)
	st, err := e.Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "go", Tools: src})
	if err != nil {
		t.Fatal(err)
	}
	return st, st.Messages[2].Parts[0].ToolResult, rec, store
}

func TestTemporaryFailuresOfAReadAreRetried(t *testing.T) {
	src := &flakySource{defs: []tools.Def{{Name: "get_order", Risk: tools.RiskRead}}, failures: map[string]int{"get_order": 2}}
	st, seen, rec, store := runOneCall(t, src, "get_order")
	if src.count("get_order") != 3 || seen.IsError || seen.Content != "get_order ok" {
		t.Fatalf("%d calls, model saw %+v", src.count("get_order"), seen)
	}
	if st.ToolRetriesUsed != 2 || st.ToolCalls != 1 || st.Turns != 2 {
		t.Errorf("tool retries %d, tool calls %d, turns %d", st.ToolRetriesUsed, st.ToolCalls, st.Turns)
	}
	ev := rec.of(ardvane.EventToolCall)
	if len(ev) != 1 || ev[0].Tool.Attempts != 3 || ev[0].Tool.IsError {
		t.Errorf("tool events = %+v", ev)
	}
	// One journal entry, holding the final result.
	if ent, _, _ := store.Get(context.Background(), st.RunID, 1); ent.Tool == nil || ent.Tool.IsError || ent.Tool.Content != "get_order ok" {
		t.Errorf("journal entry = %+v", ent.Tool)
	}
}

func TestIdempotentWritesAreRetriedWithTheSameKey(t *testing.T) {
	src := &flakySource{defs: []tools.Def{{Name: "charge", Risk: tools.RiskWrite, Idempotent: true}}, failures: map[string]int{"charge": 1}}
	_, seen, _, _ := runOneCall(t, src, "charge")
	if len(src.calls) != 2 || seen.IsError {
		t.Fatalf("%d calls, model saw %+v", len(src.calls), seen)
	}
	if k := src.calls[0].IdempotencyKey; k == "" || src.calls[1].IdempotencyKey != k {
		t.Errorf("keys %q and %q, want the same non-empty key", k, src.calls[1].IdempotencyKey)
	}
}

func TestWritesThatArentIdempotentAreNotRetried(t *testing.T) {
	for _, risk := range []tools.Risk{tools.RiskWrite, tools.RiskDestructive, ""} {
		src := &flakySource{defs: []tools.Def{{Name: "charge", Risk: risk}}, failures: map[string]int{"charge": 1}}
		opts := []ardvane.Option{ardvane.WithApprovalFor()} // no approvals, so destructive tools run
		st, seen, rec, _ := runOneCall(t, src, "charge", opts...)
		if len(src.calls) != 1 || !seen.IsError || strings.Contains(seen.Content, "tried") || st.ToolRetriesUsed != 0 {
			t.Errorf("risk %q: %d calls, model saw %+v", risk, len(src.calls), seen)
		}
		if ev := rec.of(ardvane.EventToolCall); len(ev) != 1 || ev[0].Tool.Attempts != 0 {
			t.Errorf("risk %q: tool events = %+v", risk, ev)
		}
	}
}

func TestPermanentErrorsAreNotRetried(t *testing.T) {
	src := &flakySource{defs: []tools.Def{{Name: "get_order", Risk: tools.RiskRead}},
		failures: map[string]int{"get_order": 1}, permanent: map[string]bool{"get_order": true}}
	_, seen, _, _ := runOneCall(t, src, "get_order")
	if len(src.calls) != 1 || !seen.IsError {
		t.Errorf("%d calls, model saw %+v", len(src.calls), seen)
	}
}

func TestRetriesThatRunOutSayHowManyTries(t *testing.T) {
	src := &flakySource{defs: []tools.Def{{Name: "get_order", Risk: tools.RiskRead}}, failures: map[string]int{"get_order": 10}}
	st, seen, rec, _ := runOneCall(t, src, "get_order")
	if len(src.calls) != 3 || !seen.IsError || !strings.Contains(seen.Content, "tried 3 times") {
		t.Errorf("%d calls, model saw %+v", len(src.calls), seen)
	}
	if st.ToolRetriesUsed != 2 {
		t.Errorf("tool retries %d", st.ToolRetriesUsed)
	}
	if ev := rec.of(ardvane.EventToolCall); len(ev) != 1 || ev[0].Tool.Attempts != 3 || !ev[0].Tool.IsError {
		t.Errorf("tool events = %+v", ev)
	}
}

func TestToolRetryCanBeTurnedOff(t *testing.T) {
	src := &flakySource{defs: []tools.Def{{Name: "get_order", Risk: tools.RiskRead}}, failures: map[string]int{"get_order": 1}}
	_, seen, _, _ := runOneCall(t, src, "get_order", ardvane.WithToolRetry(ardvane.ToolRetryPolicy{MaxAttempts: 1}))
	if len(src.calls) != 1 || !seen.IsError || strings.Contains(seen.Content, "tried") {
		t.Errorf("%d calls, model saw %+v", len(src.calls), seen)
	}
}

func TestToolRetryBudgetCoversTheWholeRun(t *testing.T) {
	src := &flakySource{defs: []tools.Def{{Name: "get_order", Risk: tools.RiskRead}, {Name: "get_user", Risk: tools.RiskRead}},
		failures: map[string]int{"get_order": 1, "get_user": 1}}
	client := llmtest.NewScripted(
		llmtest.Reply(call("c1", "get_order", `{}`)),
		llmtest.Reply(call("c2", "get_user", `{}`)),
		text("done"),
	)
	p := fastToolRetry()
	p.Budget = 1
	e := newEngine(t, client, memstore.New(), ardvane.WithToolRetry(p))
	st, err := e.Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "go", Tools: src})
	if err != nil {
		t.Fatal(err)
	}
	// The first call used the only retry; the second got its error.
	if src.count("get_order") != 2 || src.count("get_user") != 1 || st.ToolRetriesUsed != 1 {
		t.Errorf("calls %d/%d, retries %d", src.count("get_order"), src.count("get_user"), st.ToolRetriesUsed)
	}
	if !st.Messages[4].Parts[0].ToolResult.IsError {
		t.Errorf("second call result = %+v", st.Messages[4].Parts[0].ToolResult)
	}
}

func TestParallelReadsShareTheRetryBudgetSafely(t *testing.T) {
	src := &flakySource{defs: []tools.Def{{Name: "a", Risk: tools.RiskRead}, {Name: "b", Risk: tools.RiskRead}, {Name: "c", Risk: tools.RiskRead}},
		failures: map[string]int{"a": 1, "b": 1, "c": 1}}
	client := llmtest.NewScripted(llmtest.Reply(call("1", "a", `{}`), call("2", "b", `{}`), call("3", "c", `{}`)), text("done"))
	e := newEngine(t, client, memstore.New(), ardvane.WithToolRetry(fastToolRetry()))
	st, err := e.Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "go", Tools: src})
	if err != nil {
		t.Fatal(err)
	}
	if len(src.calls) != 6 || st.ToolRetriesUsed != 3 {
		t.Errorf("%d calls, %d retries", len(src.calls), st.ToolRetriesUsed)
	}
}

func TestCancellingDuringARetryWaitStopsTheRun(t *testing.T) {
	src := &flakySource{defs: []tools.Def{{Name: "get_order", Risk: tools.RiskRead}}, failures: map[string]int{"get_order": 10}}
	client := llmtest.NewScripted(llmtest.Reply(call("c1", "get_order", `{}`)), text("done"))
	slow := ardvane.ToolRetryPolicy{MaxAttempts: 3, Budget: 10, BaseDelay: time.Hour, MaxDelay: time.Hour}
	e := newEngine(t, client, memstore.New(), ardvane.WithToolRetry(slow))
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	start := time.Now()
	st, _ := e.Run(ctx, ardvane.RunSpec{Model: "m", Input: "go", Tools: src})
	if time.Since(start) > 5*time.Second || len(src.calls) != 1 || st.Status == ardvane.StatusCompleted {
		t.Errorf("took %s, %d calls, status %s", time.Since(start), len(src.calls), st.Status)
	}
}

// errorSource fails every call with both a temporary-looking result and an
// error: the call could not be made, so it's reported, not retried.
type errorSource struct{ flakySource }

func (s *errorSource) Call(ctx context.Context, req tools.Request) (tools.Result, error) {
	s.mu.Lock()
	s.calls = append(s.calls, req)
	s.mu.Unlock()
	return tools.Temporaryf("unreachable"), errors.New("connection refused")
}

func TestSourceErrorsAreNotRetried(t *testing.T) {
	src := &errorSource{flakySource{defs: []tools.Def{{Name: "get_order", Risk: tools.RiskRead}}}}
	_, seen, _, _ := runOneCall(t, src, "get_order")
	if len(src.calls) != 1 || !seen.IsError {
		t.Errorf("%d calls, model saw %+v", len(src.calls), seen)
	}
}

func TestToolRetryPolicyIsNormalized(t *testing.T) {
	// MaxDelay below BaseDelay is raised to it, so the wait isn't zero.
	src := &flakySource{defs: []tools.Def{{Name: "get_order", Risk: tools.RiskRead}}, failures: map[string]int{"get_order": 1}}
	p := ardvane.ToolRetryPolicy{MaxAttempts: 2, Budget: 1, BaseDelay: 40 * time.Millisecond}
	start := time.Now()
	_, seen, _, _ := runOneCall(t, src, "get_order", ardvane.WithToolRetry(p))
	if len(src.calls) != 2 || seen.IsError || time.Since(start) < 20*time.Millisecond {
		t.Errorf("%d calls in %s, model saw %+v", len(src.calls), time.Since(start), seen)
	}
}
