//go:build live

// Live end-to-end check of the engine on a real model (local Ollama, so no
// key and no data leaves the machine): a tool loop, then a crash right after
// the tool ran and a resume in a new engine. The tool must run exactly once.
//
//	go test -tags=live -v -run Live .
package harnesscore_test

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/harnesscore/harnesscore"
	"github.com/harnesscore/harnesscore/llm/openaicompat"
	"github.com/harnesscore/harnesscore/store/memstore"
	"github.com/harnesscore/harnesscore/tools"
)

func TestLiveEngineCrashAndResume(t *testing.T) {
	if resp, err := http.Get("http://localhost:11434/api/tags"); err != nil {
		t.Skip("Ollama is not running")
	} else {
		resp.Body.Close()
	}
	model := os.Getenv("HARNESSCORE_OLLAMA_MODEL")
	if model == "" {
		model = "llama3.2:latest"
	}
	client, err := openaicompat.New(openaicompat.Ollama(), "")
	if err != nil {
		t.Fatal(err)
	}

	var runs atomic.Int32
	type in struct {
		City string `json:"city"`
	}
	src, err := tools.NewStatic(tools.Typed(tools.Def{
		Name:        "get_weather",
		Description: "Get today's weather for a city.",
		InputSchema: []byte(`{"type":"object","properties":{"city":{"type":"string","description":"the city name"}},"required":["city"]}`),
		Risk:        tools.RiskWrite, // treated as a side effect: it must never run twice
	}, func(_ context.Context, a in) (tools.Result, error) {
		runs.Add(1)
		return tools.Result{Content: a.City + ": sunny, 31 degrees"}, nil
	}))
	if err != nil {
		t.Fatal(err)
	}

	// Checkpoint 3 (after the tool ran) is lost, as if the process died.
	store := &crashingStore{Store: memstore.New(), failAt: 3}
	rec := &recorder{}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	spec := harnesscore.RunSpec{
		Model: model, MaxTurns: 6,
		System: "Use the get_weather tool to answer weather questions. Never guess.",
		Input:  "What is the weather in Lahore today?",
		Tools:  src,
	}
	first, err := harnesscore.New(client, store, harnesscore.WithEvents(rec))
	if err != nil {
		t.Fatal(err)
	}
	st, err := first.Run(ctx, spec)
	t.Logf("first run: status=%s turns=%d err=%v", st.Status, st.Turns, err)
	if st.Status == harnesscore.StatusCompleted {
		t.Skipf("the model answered without calling the tool: %q", st.Output)
	}
	if err == nil || !strings.Contains(err.Error(), "simulated crash") || runs.Load() != 1 {
		t.Fatalf("expected a crash after one tool run; runs=%d err=%v", runs.Load(), err)
	}

	store.failAt = 0
	second, err := harnesscore.New(client, store, harnesscore.WithEvents(rec))
	if err != nil {
		t.Fatal(err)
	}
	st, err = second.Resume(ctx, st.RunID, src)
	if err != nil {
		t.Fatalf("resume: %v", err)
	}
	for _, ev := range rec.all() {
		switch {
		case ev.LLM != nil:
			t.Logf("%-13s %s model=%s tokens=%d/%d replayed=%v %dms", ev.Type, ev.Span.ID, ev.LLM.Model, ev.LLM.Usage.InputTokens, ev.LLM.Usage.OutputTokens, ev.LLM.Replayed, ev.Span.DurationMS)
		case ev.Tool != nil:
			t.Logf("%-13s %s %s replayed=%v", ev.Type, ev.Span.ID, ev.Tool.Name, ev.Tool.Replayed)
		default:
			t.Logf("%s", ev.Type)
		}
	}
	t.Logf("final answer after resume: %q (turns=%d, tokens in/out %d/%d)", st.Output, st.Turns, st.Usage.InputTokens, st.Usage.OutputTokens)
	if n := runs.Load(); n != 1 {
		t.Errorf("tool ran %d times across crash and resume, want exactly 1", n)
	}
	if !strings.Contains(strings.ToLower(st.Output), "sunny") && !strings.Contains(st.Output, "31") {
		t.Errorf("answer ignores the tool result: %q", st.Output)
	}
}

// Live: a destructive refund needs approval; the process dies during the
// refund; on resume the refund is not repeated and the real model is told
// its outcome is unknown.
func TestLiveApprovalAndInDoubtRefund(t *testing.T) {
	if resp, err := http.Get("http://localhost:11434/api/tags"); err != nil {
		t.Skip("Ollama is not running")
	} else {
		resp.Body.Close()
	}
	model := os.Getenv("HARNESSCORE_OLLAMA_MODEL")
	if model == "" {
		model = "llama3.2:latest"
	}
	client, err := openaicompat.New(openaicompat.Ollama(), "")
	if err != nil {
		t.Fatal(err)
	}
	var refunds, asked atomic.Int32
	// No arguments: small local models fill argument schemas unreliably,
	// and this test is about approval and crash handling, not formatting.
	src, err := tools.NewStatic(tools.Func(tools.Def{
		Name:        "refund_latest_order",
		Description: "Refund the customer's latest order in full.",
		Risk:        tools.RiskDestructive,
	}, func(context.Context, json.RawMessage) (tools.Result, error) {
		refunds.Add(1)
		return tools.Result{Content: "refunded order 7"}, nil
	}))
	if err != nil {
		t.Fatal(err)
	}
	approver := harnesscore.ApproverFunc(func(_ context.Context, req harnesscore.ApprovalRequest) (harnesscore.Decision, error) {
		asked.Add(1)
		t.Logf("approval asked: %s %s (risk %s, key %s) -> approve", req.Call.Name, req.Call.Arguments, req.Risk, req.IdempotencyKey)
		return harnesscore.Decision{Verdict: harnesscore.VerdictApprove, By: "live-test"}, nil
	})

	store := &crashDuringCall{Store: memstore.New()}
	rec := &recorder{}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	spec := harnesscore.RunSpec{
		Model: model, MaxTurns: 6,
		System: "You handle refunds with the refund_latest_order tool. Always call it when asked for a refund.",
		Input:  "Please refund my latest order.",
		Tools:  src,
	}
	first, _ := harnesscore.New(client, store, harnesscore.WithApprover(approver), harnesscore.WithEvents(rec))
	st, err := first.Run(ctx, spec)
	if st.Status == harnesscore.StatusCompleted {
		t.Skipf("the model answered without calling the tool: %q", st.Output)
	}
	if refunds.Load() != 1 || asked.Load() != 1 {
		t.Fatalf("first run: refunds %d, approvals %d, err %v", refunds.Load(), asked.Load(), err)
	}
	t.Logf("first run stopped as if the process died during the refund: %v", err)

	second, _ := harnesscore.New(client, store, harnesscore.WithApprover(approver), harnesscore.WithEvents(rec))
	st, err = second.Resume(ctx, st.RunID, src)
	if err != nil {
		t.Fatalf("resume: %v", err)
	}
	for _, ev := range rec.all() {
		if ev.Tool != nil {
			t.Logf("%s %s in_doubt=%v replayed=%v", ev.Type, ev.Tool.Name, ev.Tool.InDoubt, ev.Tool.Replayed)
		} else {
			t.Logf("%s", ev.Type)
		}
	}
	t.Logf("model was told: %q", st.Messages[2].Parts[0].ToolResult.Content)
	t.Logf("final answer: %q", st.Output)
	if refunds.Load() != 1 {
		t.Errorf("refund ran %d times across the crash, want exactly 1", refunds.Load())
	}
	if asked.Load() != 1 {
		t.Errorf("approver asked %d times, want 1", asked.Load())
	}
	if !strings.Contains(st.Messages[2].Parts[0].ToolResult.Content, "unknown") {
		t.Error("the model was not told the outcome is unknown")
	}
}

// TestLiveStagesAndBudgets runs the full plan → act → report → validate
// path on a real model, then checks that a token budget stops a run.
func TestLiveStagesAndBudgets(t *testing.T) {
	if resp, err := http.Get("http://localhost:11434/api/tags"); err != nil {
		t.Skip("Ollama is not running")
	} else {
		resp.Body.Close()
	}
	model := os.Getenv("HARNESSCORE_OLLAMA_MODEL")
	if model == "" {
		model = "llama3.2:latest"
	}
	client, err := openaicompat.New(openaicompat.Ollama(), "")
	if err != nil {
		t.Fatal(err)
	}
	var lookups atomic.Int32
	src, err := tools.NewStatic(tools.Func(tools.Def{
		Name:        "get_order_status",
		Description: "Get the status of the customer's latest order. Takes no arguments.",
		Risk:        tools.RiskRead,
	}, func(context.Context, json.RawMessage) (tools.Result, error) {
		lookups.Add(1)
		return tools.Result{Content: "order 42: shipped on 3 March, arriving 6 March"}, nil
	}))
	if err != nil {
		t.Fatal(err)
	}
	var checks atomic.Int32
	v := harnesscore.ValidatorFunc(func(_ context.Context, req harnesscore.ValidationRequest) (harnesscore.Validation, error) {
		checks.Add(1)
		t.Logf("validating (fixes %d): %q", req.Fixes, req.Output)
		// Grounded: the answer must come from a lookup, and the feedback
		// must not give the answer away.
		looked := false
		for _, m := range req.Messages {
			for _, p := range m.Parts {
				looked = looked || (p.ToolResult != nil && p.ToolResult.Name == "get_order_status")
			}
		}
		if !looked {
			return harnesscore.Validation{Feedback: "you have not looked up the order; call the get_order_status tool, then answer from its result"}, nil
		}
		if !mentionsArrival(req.Output) {
			return harnesscore.Validation{Feedback: "the answer must give the arrival date from the order status"}, nil
		}
		return harnesscore.Validation{OK: true}, nil
	})
	rec := &recorder{}
	e, err := harnesscore.New(client, memstore.New(), harnesscore.WithEvents(rec), harnesscore.WithValidator(v))
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Minute)
	defer cancel()
	st, err := e.Run(ctx, harnesscore.RunSpec{
		Model: model, MaxTurns: 16,
		System:       "You are a support assistant. Use the get_order_status tool; never guess.",
		Input:        "When will my order arrive?",
		Tools:        src,
		PlanPrompt:   harnesscore.DefaultPlanPrompt,
		ReportPrompt: "Now reply to the customer in one or two friendly sentences, giving the arrival date.",
		Budget:       harnesscore.Budget{Tokens: 50_000, WallTime: 3 * time.Minute, ToolCalls: 10},
	})
	var stages []harnesscore.Stage
	for _, ev := range rec.of(harnesscore.EventStageStarted) {
		stages = append(stages, ev.Stage)
	}
	t.Logf("status=%s turns=%d tool_calls=%d fixes=%d active=%dms stages=%v tokens=%d", st.Status, st.Turns, st.ToolCalls, st.Fixes, st.ActiveMS, stages, st.Usage.InputTokens+st.Usage.OutputTokens)
	t.Logf("plan: %q", st.Plan)
	t.Logf("output: %q", st.Output)
	if err != nil {
		t.Fatalf("run failed: %v", err)
	}
	if lookups.Load() == 0 || checks.Load() == 0 || !mentionsArrival(st.Output) || st.Stage != harnesscore.StageReport {
		t.Errorf("lookups %d, checks %d, stage %s", lookups.Load(), checks.Load(), st.Stage)
	}

	// A budget smaller than one turn stops the run after its first call.
	st, err = e.Run(ctx, harnesscore.RunSpec{
		Model: model, Input: "When will my order arrive?", Tools: src,
		Budget: harnesscore.Budget{Tokens: 50},
	})
	t.Logf("budget run: status=%s turns=%d err=%v", st.Status, st.Turns, err)
	var re *harnesscore.RunError
	if st.Status == harnesscore.StatusCompleted {
		t.Skip("the model answered in one call, so the budget had nothing to stop")
	}
	if !errors.As(err, &re) || re.Kind != harnesscore.FailBudget || st.Turns != 1 {
		t.Errorf("want a budget failure after one turn, got %v (turns %d)", err, st.Turns)
	}
}

// mentionsArrival accepts "6 March", "March 6", "March 6th" and so on.
func mentionsArrival(s string) bool {
	s = strings.ToLower(s)
	return strings.Contains(s, "march") && strings.Contains(s, "6")
}
