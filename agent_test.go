package harnesscore_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/harnesscore/harnesscore"
	"github.com/harnesscore/harnesscore/llm"
	"github.com/harnesscore/harnesscore/llm/llmtest"
	"github.com/harnesscore/harnesscore/store/memstore"
	"github.com/harnesscore/harnesscore/tools"
)

func failKind(t *testing.T, err error, want harnesscore.FailKind) *harnesscore.RunError {
	t.Helper()
	var re *harnesscore.RunError
	if !errors.As(err, &re) || re.Kind != want {
		t.Fatalf("err = %v, want a %s failure", err, want)
	}
	return re
}

func lastUserText(msgs []llm.Message) string {
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Role == llm.RoleUser {
			return msgs[i].Text()
		}
	}
	return ""
}

// ---- budgets ----

func TestTokenBudget(t *testing.T) {
	ct := newCounterTools(t)
	client := llmtest.NewScripted(
		withUsage(llmtest.Reply(call("c1", "get_order", `{"id":1}`)), "m", 50, 10),
		withUsage(llmtest.Reply(call("c2", "get_order", `{"id":2}`)), "m", 50, 10),
		text("never asked"),
	)
	store := memstore.New()
	st, err := newEngine(t, client, store).Run(context.Background(), harnesscore.RunSpec{
		Model: "m", Input: "x", Tools: ct.src, Budget: harnesscore.Budget{Tokens: 100},
	})
	re := failKind(t, err, harnesscore.FailBudget)
	// 60 tokens: under, so the second call is made; 120: over, so the run
	// stops before the third. The second turn's tool call doesn't run either:
	// no model call would read its result.
	if st.Turns != 2 || client.Remaining() != 1 || ct.gets.Load() != 1 || !strings.Contains(re.Message, "120 tokens") {
		t.Errorf("turns %d, remaining %d, gets %d, %q", st.Turns, client.Remaining(), ct.gets.Load(), re.Message)
	}
	if cp := load(t, store, st.RunID); cp.State.Status != harnesscore.StatusFailed || cp.State.Budget.Tokens != 100 {
		t.Errorf("stored %+v", cp.State)
	}
}

func TestCostBudget(t *testing.T) {
	prices := harnesscore.WithPricing(llm.PriceTable{"m": {InputPerMTok: 1_000_000}}) // $1 a token
	client := llmtest.NewScripted(
		withUsage(llmtest.Reply(call("c1", "get_order", `{}`)), "m", 2, 0),
		withUsage(llmtest.Reply(call("c2", "get_order", `{"id":2}`)), "m", 2, 0),
		text("never asked"),
	)
	st, err := newEngine(t, client, memstore.New(), prices).Run(context.Background(), harnesscore.RunSpec{
		Model: "m", Input: "x", Tools: newCounterTools(t).src, Budget: harnesscore.Budget{CostUSD: 3},
	})
	re := failKind(t, err, harnesscore.FailBudget)
	if st.CostUSD != 4 || client.Remaining() != 1 || !strings.Contains(re.Message, "$4.0000") {
		t.Errorf("cost %v, remaining %d, %q", st.CostUSD, client.Remaining(), re.Message)
	}
}

func TestCostBudgetNeedsAPrice(t *testing.T) {
	// Refused up front when the run's model has no price.
	client := llmtest.NewScripted(text("never asked"))
	_, err := newEngine(t, client, memstore.New()).Run(context.Background(), harnesscore.RunSpec{
		Model: "m", Input: "x", Budget: harnesscore.Budget{CostUSD: 1},
	})
	if err == nil || !strings.Contains(err.Error(), "no price") || client.Remaining() != 1 {
		t.Fatalf("err %v, remaining %d", err, client.Remaining())
	}
	// And stopped when the model that answered has none: spending can't be
	// measured, so it isn't allowed to go on.
	client = llmtest.NewScripted(llmtest.Reply(call("c1", "get_order", `{}`)), text("never asked"))
	prices := harnesscore.WithPricing(llm.PriceTable{"m": {InputPerMTok: 1}})
	st, err := newEngine(t, client, memstore.New(), prices).Run(context.Background(), harnesscore.RunSpec{
		Model: "m", Input: "x", Tools: newCounterTools(t).src, Budget: harnesscore.Budget{CostUSD: 1},
	})
	re := failKind(t, err, harnesscore.FailBudget)
	if !st.CostUnknown || client.Remaining() != 1 || !strings.Contains(re.Message, "unknown") {
		t.Errorf("cost unknown %v, remaining %d, %q", st.CostUnknown, client.Remaining(), re.Message)
	}
}

func TestToolCallBudget(t *testing.T) {
	ct := newCounterTools(t)
	client := llmtest.NewScripted(
		llmtest.Reply(call("c1", "get_order", `{"id":1}`)),
		llmtest.Reply(call("c2", "get_order", `{"id":2}`), call("c3", "charge", `{}`)),
		text("never asked"),
	)
	st, err := newEngine(t, client, memstore.New()).Run(context.Background(), harnesscore.RunSpec{
		Model: "m", Input: "x", Tools: ct.src, Budget: harnesscore.Budget{ToolCalls: 2},
	})
	failKind(t, err, harnesscore.FailBudget)
	// The batch that would go over doesn't run at all.
	if st.ToolCalls != 1 || ct.gets.Load() != 1 || ct.charges.Load() != 0 {
		t.Errorf("tool calls %d, gets %d, charges %d", st.ToolCalls, ct.gets.Load(), ct.charges.Load())
	}
}

func TestWallTimeBudgetStopsACallInProgress(t *testing.T) {
	store := memstore.New()
	rec := &recorder{}
	client := slowClient{started: make(chan struct{}, 1)}
	start := time.Now()
	st, err := newEngine(t, client, store, harnesscore.WithEvents(rec)).Run(context.Background(), harnesscore.RunSpec{
		Model: "m", Input: "x", Budget: harnesscore.Budget{WallTime: 50 * time.Millisecond},
	})
	failKind(t, err, harnesscore.FailBudget)
	if d := time.Since(start); d > 5*time.Second {
		t.Errorf("took %s", d)
	}
	if st.Status != harnesscore.StatusFailed || st.ActiveMS < 50 {
		t.Errorf("status %s, active %dms", st.Status, st.ActiveMS)
	}
	if got := rec.of(harnesscore.EventRunFailed); len(got) != 1 || got[0].Error.Kind != harnesscore.FailBudget {
		t.Errorf("events %v", rec.types())
	}
}

func TestWallTimeCountsOnlyTimeSpentRunning(t *testing.T) {
	// A run suspended for approval keeps its spent time; the wait doesn't
	// count, and the clock goes on from there on Resume.
	store := memstore.New()
	pt := newPayTools(t, false)
	ap := &countingApprover{verdict: harnesscore.VerdictPending}
	client := llmtest.NewScripted(llmtest.Reply(call("r1", "refund", `{}`)), text("done"))
	e := newEngine(t, client, store, harnesscore.WithApprover(ap))
	st, err := e.Run(context.Background(), harnesscore.RunSpec{
		Model: "m", Input: "x", Tools: pt.src, Budget: harnesscore.Budget{WallTime: time.Hour},
	})
	if !errors.Is(err, harnesscore.ErrSuspended) {
		t.Fatal(err)
	}
	// Pretend the first part took ten minutes.
	forceActive(t, store, st.RunID, 10*time.Minute)
	spent := load(t, store, st.RunID).State.ActiveMS
	time.Sleep(20 * time.Millisecond)
	if err := e.Decide(context.Background(), st.RunID, "r1", harnesscore.Decision{Verdict: harnesscore.VerdictApprove}); err != nil {
		t.Fatal(err)
	}
	st, err = e.Resume(context.Background(), st.RunID, pt.src)
	if err != nil {
		t.Fatal(err)
	}
	if st.ActiveMS < spent || st.ActiveMS >= spent+20 || storedState(t, store, st.RunID).ActiveMS != st.ActiveMS {
		t.Errorf("active %dms after %dms before the wait; the 20ms wait must not count", st.ActiveMS, spent)
	}

	// A run resumed with its time used up fails at once, before running
	// anything.
	pt = newPayTools(t, false)
	client = llmtest.NewScripted(llmtest.Reply(call("r1", "refund", `{}`)), text("never asked"))
	e = newEngine(t, client, store, harnesscore.WithApprover(ap))
	st, err = e.Run(context.Background(), harnesscore.RunSpec{
		Model: "m", Input: "x", Tools: pt.src, Budget: harnesscore.Budget{WallTime: time.Hour},
	})
	if !errors.Is(err, harnesscore.ErrSuspended) {
		t.Fatal(err)
	}
	if err := e.Decide(context.Background(), st.RunID, "r1", harnesscore.Decision{Verdict: harnesscore.VerdictApprove}); err != nil {
		t.Fatal(err)
	}
	forceActive(t, store, st.RunID, time.Hour)
	_, err = e.Resume(context.Background(), st.RunID, pt.src)
	failKind(t, err, harnesscore.FailBudget)
	if len(pt.runs("refund")) != 0 || client.Remaining() != 1 {
		t.Error("the run went on after its wall-time budget was used up")
	}
}

func storedState(t *testing.T, s *memstore.Store, runID string) harnesscore.State {
	t.Helper()
	return load(t, s, runID).State
}

// forceActive rewrites a stored run's spent time.
func forceActive(t *testing.T, s *memstore.Store, runID string, d time.Duration) {
	t.Helper()
	cp := load(t, s, runID)
	cp.Version++
	cp.State.ActiveMS = d.Milliseconds()
	if err := s.Save(context.Background(), cp); err != nil {
		t.Fatal(err)
	}
}

func TestEngineBudgetIsTheDefault(t *testing.T) {
	engine := harnesscore.Budget{Tokens: 500, CostUSD: 2, WallTime: time.Hour, ToolCalls: 9}
	prices := harnesscore.WithPricing(llm.PriceTable{"m": {InputPerMTok: 1}})
	for _, tc := range []struct {
		spec, want harnesscore.Budget
	}{
		{harnesscore.Budget{}, engine},
		{harnesscore.Budget{Tokens: 50}, harnesscore.Budget{Tokens: 50, CostUSD: 2, WallTime: time.Hour, ToolCalls: 9}},
		{harnesscore.Budget{CostUSD: 1, WallTime: time.Minute, ToolCalls: 1}, harnesscore.Budget{Tokens: 500, CostUSD: 1, WallTime: time.Minute, ToolCalls: 1}},
	} {
		e := newEngine(t, llmtest.NewScripted(withUsage(text("hi"), "m", 1, 1)), memstore.New(), prices, harnesscore.WithBudget(engine))
		st, err := e.Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x", Budget: tc.spec})
		if err != nil || st.Budget != tc.want {
			t.Errorf("spec %+v: budget %+v, want %+v (%v)", tc.spec, st.Budget, tc.want, err)
		}
	}
}

func TestBudgetValidation(t *testing.T) {
	if _, err := harnesscore.New(llmtest.NewScripted(), memstore.New(), harnesscore.WithBudget(harnesscore.Budget{Tokens: -1})); err == nil {
		t.Error("negative engine budget accepted")
	}
	_, err := newEngine(t, llmtest.NewScripted(), memstore.New()).Run(context.Background(), harnesscore.RunSpec{
		Model: "m", Input: "x", Budget: harnesscore.Budget{WallTime: -time.Second},
	})
	if err == nil {
		t.Error("negative run budget accepted")
	}
	for _, o := range []harnesscore.Option{
		harnesscore.WithStuckPolicy(harnesscore.StuckPolicy{Warn: -1}),
		harnesscore.WithMaxFixes(-1),
	} {
		if _, err := harnesscore.New(llmtest.NewScripted(), memstore.New(), o); err == nil {
			t.Error("negative setting accepted")
		}
	}
}

func TestBudgetJSON(t *testing.T) {
	b := harnesscore.Budget{Tokens: 10, CostUSD: 0.5, WallTime: 90 * time.Second, ToolCalls: 3}
	data, err := json.Marshal(b)
	if err != nil {
		t.Fatal(err)
	}
	if want := `{"tokens":10,"cost_usd":0.5,"wall_time_ms":90000,"tool_calls":3}`; string(data) != want {
		t.Errorf("got %s, want %s", data, want)
	}
	var back harnesscore.Budget
	if err := json.Unmarshal(data, &back); err != nil || back != b {
		t.Errorf("round trip: %+v, %v", back, err)
	}
	if err := json.Unmarshal([]byte(`{"tokens":"many"}`), &back); err == nil {
		t.Error("bad budget JSON accepted")
	}
	// No budget, no field in the checkpoint.
	data, _ = json.Marshal(harnesscore.State{})
	if strings.Contains(string(data), "budget") {
		t.Errorf("empty budget written: %s", data)
	}
}

// ---- stuck detection ----

func TestStuckModelIsWarnedThenStopped(t *testing.T) {
	ct := newCounterTools(t)
	var steps []llmtest.Step
	for i := range 6 {
		steps = append(steps, llmtest.Reply(call(fmt.Sprintf("c%d", i), "get_order", `{"id": 42}`)))
	}
	client := llmtest.NewScripted(steps...)
	rec := &recorder{}
	st, err := newEngine(t, client, memstore.New(), harnesscore.WithEvents(rec)).Run(context.Background(), harnesscore.RunSpec{
		Model: "m", Input: "x", Tools: ct.src,
	})
	failKind(t, err, harnesscore.FailStuck)
	if st.Turns != 5 || ct.gets.Load() != 5 {
		t.Errorf("turns %d, gets %d: should stop at the 5th identical turn", st.Turns, ct.gets.Load())
	}
	// Warned after the 3rd and 4th, in the conversation.
	warns := rec.of(harnesscore.EventStuckWarning)
	if len(warns) != 2 || warns[0].Stuck.Repeats != 3 || warns[1].Stuck.Repeats != 4 {
		t.Fatalf("warnings %v", rec.types())
	}
	reqs := client.Requests()
	if got := lastUserText(reqs[3].Messages); !strings.Contains(got, "same tool calls 3 times") {
		t.Errorf("4th request's last user message %q", got)
	}
	if strings.Contains(lastUserText(reqs[2].Messages), "same tool calls") {
		t.Error("warned too early")
	}
}

func TestStuckWarningLetsTheModelChangeCourse(t *testing.T) {
	ct := newCounterTools(t)
	same := func(id string) llmtest.Step { return llmtest.Reply(call(id, "get_order", `{}`)) }
	client := llmtest.NewScripted(same("a"), same("b"), same("c"), llmtest.Reply(call("d", "get_order", `{"id":7}`)), same("e"), same("f"), text("done"))
	st, err := newEngine(t, client, memstore.New()).Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x", Tools: ct.src})
	if err != nil || st.Output != "done" {
		t.Fatalf("%v, %q: a different call resets the count", err, st.Output)
	}
}

func TestRepeatingACallWithNewResultsIsNotStuck(t *testing.T) {
	var n atomic.Int32
	src, err := tools.NewStatic(tools.Func(tools.Def{Name: "status", Risk: tools.RiskRead},
		func(context.Context, json.RawMessage) (tools.Result, error) {
			return tools.Result{Content: fmt.Sprintf("progress %d%%", 10*n.Add(1))}, nil
		}))
	if err != nil {
		t.Fatal(err)
	}
	var steps []llmtest.Step
	for i := range 7 {
		steps = append(steps, llmtest.Reply(call(fmt.Sprintf("s%d", i), "status", `{}`)))
	}
	rec := &recorder{}
	st, err := newEngine(t, llmtest.NewScripted(append(steps, text("finished"))...), memstore.New(), harnesscore.WithEvents(rec)).
		Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x", Tools: src})
	if err != nil || st.Output != "finished" || len(rec.of(harnesscore.EventStuckWarning)) != 0 {
		t.Fatalf("%v, %q, %v", err, st.Output, rec.types())
	}
}

func TestStuckCountSurvivesAResume(t *testing.T) {
	// The count comes from the conversation, so a crash doesn't reset it.
	ct := newCounterTools(t)
	var steps []llmtest.Step
	for i := range 6 {
		steps = append(steps, llmtest.Reply(call(fmt.Sprintf("c%d", i), "get_order", `{}`)))
	}
	client := llmtest.NewScripted(steps...)
	store := &crashingStore{Store: memstore.New(), failAt: 7} // after the 3rd tool step
	e := newEngine(t, client, store)
	st, err := e.Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x", Tools: ct.src})
	if err == nil || st.Status != harnesscore.StatusRunning {
		t.Fatalf("expected a crash, got %v (%s)", err, st.Status)
	}
	store.failAt = 0
	_, err = e.Resume(context.Background(), st.RunID, ct.src)
	failKind(t, err, harnesscore.FailStuck)
	if ct.gets.Load() != 5 {
		t.Errorf("gets %d, want 5", ct.gets.Load())
	}
}

// ---- stages ----

func TestPlanStage(t *testing.T) {
	ct := newCounterTools(t)
	client := llmtest.NewScripted(
		text("1. look up the order\n2. answer"),
		llmtest.Reply(call("c1", "get_order", `{}`)),
		text("It shipped."),
	)
	rec := &recorder{}
	st, err := newEngine(t, client, memstore.New(), harnesscore.WithEvents(rec)).Run(context.Background(), harnesscore.RunSpec{
		Model: "m", Input: "where is order 42?", Tools: ct.src, PlanPrompt: harnesscore.DefaultPlanPrompt,
	})
	if err != nil {
		t.Fatal(err)
	}
	if st.Plan != "1. look up the order\n2. answer" || st.Output != "It shipped." || st.Stage != harnesscore.StageAct || st.Turns != 3 {
		t.Errorf("plan %q, output %q, stage %s, turns %d", st.Plan, st.Output, st.Stage, st.Turns)
	}
	reqs := client.Requests()
	if got := lastUserText(reqs[0].Messages); got != harnesscore.DefaultPlanPrompt {
		t.Errorf("plan request ends with %q", got)
	}
	if len(reqs[0].Tools) == 0 {
		t.Error("tools must be offered in every stage (some providers need them once tool calls are in the history)")
	}
	if got := lastUserText(reqs[1].Messages); !strings.Contains(got, "carry out your plan") {
		t.Errorf("act request ends with %q", got)
	}
	if got := rec.of(harnesscore.EventStageStarted); len(got) != 1 || got[0].Stage != harnesscore.StageAct {
		t.Errorf("stage events %v", got)
	}
}

func TestPlanStageSkippedByAModelThatActs(t *testing.T) {
	ct := newCounterTools(t)
	client := llmtest.NewScripted(llmtest.Reply(call("c1", "get_order", `{}`)), text("It shipped."))
	st, err := newEngine(t, client, memstore.New()).Run(context.Background(), harnesscore.RunSpec{
		Model: "m", Input: "x", Tools: ct.src, PlanPrompt: "plan first",
	})
	if err != nil || st.Plan != "" || st.Output != "It shipped." || st.Stage != harnesscore.StageAct {
		t.Errorf("%v: plan %q, output %q, stage %s", err, st.Plan, st.Output, st.Stage)
	}
}

func TestReportStage(t *testing.T) {
	client := llmtest.NewScripted(text("raw findings"), text("## Report\nAll good."))
	st, err := newEngine(t, client, memstore.New()).Run(context.Background(), harnesscore.RunSpec{
		Model: "m", Input: "x", ReportPrompt: "Write a markdown report.",
	})
	if err != nil {
		t.Fatal(err)
	}
	if st.Output != "## Report\nAll good." || st.Stage != harnesscore.StageReport {
		t.Errorf("output %q, stage %s", st.Output, st.Stage)
	}
	if got := lastUserText(client.Requests()[1].Messages); got != "Write a markdown report." {
		t.Errorf("report request ends with %q", got)
	}
}

func TestReportStageCanStillUseTools(t *testing.T) {
	ct := newCounterTools(t)
	client := llmtest.NewScripted(text("done"), llmtest.Reply(call("c1", "get_order", `{}`)), text("report"))
	st, err := newEngine(t, client, memstore.New()).Run(context.Background(), harnesscore.RunSpec{
		Model: "m", Input: "x", Tools: ct.src, ReportPrompt: "report",
	})
	if err != nil || st.Output != "report" || ct.gets.Load() != 1 {
		t.Errorf("%v, %q, gets %d", err, st.Output, ct.gets.Load())
	}
}

func TestValidatorSendsAnAnswerBack(t *testing.T) {
	var seen []harnesscore.ValidationRequest
	v := harnesscore.ValidatorFunc(func(_ context.Context, req harnesscore.ValidationRequest) (harnesscore.Validation, error) {
		seen = append(seen, req)
		if !strings.HasPrefix(req.Output, "{") {
			return harnesscore.Validation{Feedback: "expected a JSON object"}, nil
		}
		return harnesscore.Validation{OK: true}, nil
	})
	rec := &recorder{}
	client := llmtest.NewScripted(text("work done"), text("total is 3"), text("thinking again"), text(`{"total":3}`))
	st, err := newEngine(t, client, memstore.New(), harnesscore.WithValidator(v), harnesscore.WithEvents(rec)).Run(context.Background(), harnesscore.RunSpec{
		Model: "m", Input: "x", ReportPrompt: "Answer as JSON.",
	})
	if err != nil {
		t.Fatal(err)
	}
	// act → report (rejected) → act → report (accepted).
	if st.Output != `{"total":3}` || st.Fixes != 1 || st.Turns != 4 || len(seen) != 2 {
		t.Fatalf("output %q, fixes %d, turns %d, checks %d", st.Output, st.Fixes, st.Turns, len(seen))
	}
	if seen[0].Output != "total is 3" || seen[0].RunID != st.RunID || seen[1].Fixes != 1 {
		t.Errorf("requests %+v", seen)
	}
	if got := lastUserText(client.Requests()[2].Messages); !strings.Contains(got, "Feedback: expected a JSON object") {
		t.Errorf("fix request ends with %q", got)
	}
	var stages []harnesscore.Stage
	for _, ev := range rec.of(harnesscore.EventStageStarted) {
		stages = append(stages, ev.Stage)
	}
	if fmt.Sprint(stages) != "[report act report]" {
		t.Errorf("stages %v", stages)
	}
	if got := rec.of(harnesscore.EventValidated); len(got) != 2 || got[0].Validation.OK || !got[1].Validation.OK {
		t.Errorf("validated events %v", got)
	}
}

func TestValidatorGivesUpAfterMaxFixes(t *testing.T) {
	no := harnesscore.ValidatorFunc(func(context.Context, harnesscore.ValidationRequest) (harnesscore.Validation, error) {
		return harnesscore.Validation{Feedback: "still wrong"}, nil
	})
	client := llmtest.NewScripted(text("a"), text("b"), text("c"), text("never asked"))
	st, err := newEngine(t, client, memstore.New(), harnesscore.WithValidator(no)).Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x"})
	re := failKind(t, err, harnesscore.FailValidation)
	if st.Fixes != harnesscore.DefaultMaxFixes || client.Remaining() != 1 || !strings.Contains(re.Message, "rejected 3 times") || !strings.Contains(re.Message, "still wrong") {
		t.Errorf("fixes %d, remaining %d, %q", st.Fixes, client.Remaining(), re.Message)
	}
	client = llmtest.NewScripted(text("a"), text("never asked"))
	_, err = newEngine(t, client, memstore.New(), harnesscore.WithValidator(no), harnesscore.WithMaxFixes(0)).Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x"})
	failKind(t, err, harnesscore.FailValidation)
}

func TestBrokenValidatorFailsTheRun(t *testing.T) {
	broken := harnesscore.ValidatorFunc(func(context.Context, harnesscore.ValidationRequest) (harnesscore.Validation, error) {
		return harnesscore.Validation{OK: true}, errors.New("checker down")
	})
	st, err := newEngine(t, llmtest.NewScripted(text("a")), memstore.New(), harnesscore.WithValidator(broken)).Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x"})
	re := failKind(t, err, harnesscore.FailValidation)
	if st.Output != "" || !strings.Contains(re.Message, "checker down") {
		t.Errorf("output %q, %q: an answer is never accepted because its check broke", st.Output, re.Message)
	}
}

func TestValidatorSeesACopy(t *testing.T) {
	v := harnesscore.ValidatorFunc(func(_ context.Context, req harnesscore.ValidationRequest) (harnesscore.Validation, error) {
		req.Messages[0] = llm.UserText("tampered")
		return harnesscore.Validation{OK: true}, nil
	})
	st, err := newEngine(t, llmtest.NewScripted(text("a")), memstore.New(), harnesscore.WithValidator(v)).Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x"})
	if err != nil || st.Messages[0].Text() != "x" {
		t.Errorf("%v, first message %q", err, st.Messages[0].Text())
	}
}

func TestStagesResumeAfterACrash(t *testing.T) {
	// A crash right after the plan reply: Resume replays it from the
	// journal and moves on, without asking the model again.
	client := llmtest.NewScripted(text("the plan"), text("raw"), text("report"))
	store := &crashingStore{Store: memstore.New(), failAt: 2}
	e := newEngine(t, client, store)
	spec := harnesscore.RunSpec{Model: "m", Input: "x", PlanPrompt: "plan", ReportPrompt: "report please"}
	st, err := e.Run(context.Background(), spec)
	if err == nil {
		t.Fatal("expected the simulated crash")
	}
	store.failAt = 0
	st, err = e.Resume(context.Background(), st.RunID, nil)
	if err != nil {
		t.Fatal(err)
	}
	if st.Plan != "the plan" || st.Output != "report" || st.Turns != 3 || client.Remaining() != 0 {
		t.Errorf("plan %q, output %q, turns %d, remaining %d", st.Plan, st.Output, st.Turns, client.Remaining())
	}
}

func TestPlanPromptKeepsTheCallersMessages(t *testing.T) {
	msgs := make([]llm.Message, 1, 4)
	msgs[0] = llm.UserText("x")
	_, err := newEngine(t, llmtest.NewScripted(text("plan"), text("done")), memstore.New()).Run(context.Background(), harnesscore.RunSpec{
		Model: "m", Messages: msgs, PlanPrompt: "plan",
	})
	if err != nil {
		t.Fatal(err)
	}
	if got := msgs[:2][1]; got.Role != "" {
		t.Errorf("the caller's slice was written to: %+v", got)
	}
}
