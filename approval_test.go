package harnesscore_test

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/harnesscore/harnesscore"
	"github.com/harnesscore/harnesscore/llm"
	"github.com/harnesscore/harnesscore/llm/llmtest"
	"github.com/harnesscore/harnesscore/store/memstore"
	"github.com/harnesscore/harnesscore/tools"
)

// payTools offers a destructive "refund" tool and an optionally idempotent
// write "pay" tool; both record every idempotency key they run with.
type payTools struct {
	mu   sync.Mutex
	keys map[string][]string
	src  *tools.Static
}

func newPayTools(t *testing.T, payIdempotent bool) *payTools {
	t.Helper()
	p := &payTools{keys: map[string][]string{}}
	record := func(name string) tools.CallFunc {
		return func(_ context.Context, req tools.Request) (tools.Result, error) {
			p.mu.Lock()
			p.keys[name] = append(p.keys[name], req.IdempotencyKey)
			p.mu.Unlock()
			return tools.Result{Content: name + " done"}, nil
		}
	}
	src, err := tools.NewStatic(
		tools.Tool{Def: tools.Def{Name: "refund", Risk: tools.RiskDestructive}, Run: record("refund")},
		tools.Tool{Def: tools.Def{Name: "pay", Risk: tools.RiskWrite, Idempotent: payIdempotent}, Run: record("pay")},
		tools.Tool{Def: tools.Def{Name: "look", Risk: tools.RiskRead}, Run: record("look")},
	)
	if err != nil {
		t.Fatal(err)
	}
	p.src = src
	return p
}

func (p *payTools) runs(name string) []string {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]string(nil), p.keys[name]...)
}

type countingApprover struct {
	asked    atomic.Int32
	verdict  harnesscore.Verdict
	reason   string
	err      error
	lastReq  harnesscore.ApprovalRequest
	lastLock sync.Mutex
}

func (a *countingApprover) Approve(_ context.Context, req harnesscore.ApprovalRequest) (harnesscore.Decision, error) {
	a.asked.Add(1)
	a.lastLock.Lock()
	a.lastReq = req
	a.lastLock.Unlock()
	return harnesscore.Decision{Verdict: a.verdict, Reason: a.reason, By: "tester"}, a.err
}

// ---- idempotency keys ----

func TestToolsGetAStableIdempotencyKey(t *testing.T) {
	p := newPayTools(t, false)
	client := llmtest.NewScripted(llmtest.Reply(call("c1", "look", `{}`), call("c2", "pay", `{}`)), text("done"))
	st, err := newEngine(t, client, memstore.New()).Run(context.Background(), harnesscore.RunSpec{RunID: "run-k", Model: "m", Input: "x", Tools: p.src})
	if err != nil {
		t.Fatal(err)
	}
	if got := p.runs("look"); len(got) != 1 || got[0] != "run-k-1" {
		t.Errorf("look keys = %v", got)
	}
	if got := p.runs("pay"); len(got) != 1 || got[0] != "run-k-2" {
		t.Errorf("pay keys = %v", got)
	}
	_ = st
}

// ---- in-doubt calls ----

// crashDuringCall loses a write's outcome and the next checkpoint, the way
// a process killed during the call would: the journal only knows the call
// started.
type crashDuringCall struct {
	*memstore.Store
	crashed, saveLost atomic.Bool
}

func (s *crashDuringCall) Put(ctx context.Context, e harnesscore.Entry) error {
	if !s.crashed.Load() && e.Kind == harnesscore.EntryToolCall && !e.Pending {
		s.crashed.Store(true)
		return errors.New("simulated crash")
	}
	return s.Store.Put(ctx, e)
}

func (s *crashDuringCall) Save(ctx context.Context, cp harnesscore.Checkpoint) error {
	if s.crashed.Load() && s.saveLost.CompareAndSwap(false, true) {
		return errors.New("simulated crash")
	}
	return s.Store.Save(ctx, cp)
}

func crashMidPay(t *testing.T, idempotent bool) (*crashDuringCall, *payTools, string) {
	t.Helper()
	store := &crashDuringCall{Store: memstore.New()}
	p := newPayTools(t, idempotent)
	client := llmtest.NewScripted(llmtest.Reply(call("c1", "pay", `{"amount":100}`)))
	st, err := newEngine(t, client, store).Run(context.Background(), harnesscore.RunSpec{RunID: "run-pay", Model: "m", Input: "pay", Tools: p.src})
	if err == nil || len(p.runs("pay")) != 1 {
		t.Fatalf("setup: err %v, pay runs %d", err, len(p.runs("pay")))
	}
	ent, found, _ := store.Get(context.Background(), st.RunID, 1)
	if !found || !ent.Pending {
		t.Fatalf("setup: journal entry 1 = %+v, want pending", ent)
	}
	return store, p, st.RunID
}

func TestInDoubtWriteIsNotRepeated(t *testing.T) {
	store, p, runID := crashMidPay(t, false)
	rec := &recorder{}
	client := llmtest.NewScripted(text("I could not confirm the payment."))
	st, err := newEngine(t, client, store, harnesscore.WithEvents(rec)).Resume(context.Background(), runID, p.src)
	if err != nil {
		t.Fatal(err)
	}
	if n := len(p.runs("pay")); n != 1 {
		t.Errorf("pay ran %d times, want 1: an in-doubt write must not be repeated", n)
	}
	res := st.Messages[2].Parts[0].ToolResult
	if !res.IsError || !strings.Contains(res.Content, "outcome of pay is unknown") {
		t.Errorf("model was told %+v", res)
	}
	if ev := rec.of(harnesscore.EventToolCall); len(ev) != 1 || !ev[0].Tool.InDoubt {
		t.Errorf("tool events = %+v", ev)
	}
	ent, _, _ := store.Get(context.Background(), runID, 1)
	if ent.Pending || !ent.Tool.InDoubt {
		t.Errorf("journal entry = %+v, want the in-doubt outcome", ent)
	}
}

func TestInDoubtIdempotentWriteRunsAgainWithTheSameKey(t *testing.T) {
	store, p, runID := crashMidPay(t, true)
	st, err := newEngine(t, llmtest.NewScripted(text("Paid.")), store).Resume(context.Background(), runID, p.src)
	if err != nil {
		t.Fatal(err)
	}
	keys := p.runs("pay")
	if len(keys) != 2 || keys[0] != keys[1] || keys[0] != "run-pay-1" {
		t.Errorf("pay keys = %v, want the same key twice", keys)
	}
	if res := st.Messages[2].Parts[0].ToolResult; res.IsError || res.Content != "pay done" {
		t.Errorf("result = %+v", res)
	}
	if ent, _, _ := store.Get(context.Background(), runID, 1); ent.Pending || ent.Tool.Content != "pay done" {
		t.Errorf("journal entry = %+v", ent)
	}
}

func TestReadsAreNotJournaledAsStarted(t *testing.T) {
	store := memstore.New()
	var sawPending atomic.Bool
	src, err := tools.NewStatic(tools.Tool{Def: tools.Def{Name: "look", Risk: tools.RiskRead}, Run: func(ctx context.Context, req tools.Request) (tools.Result, error) {
		_, found, _ := store.Get(ctx, "run-r", 1)
		sawPending.Store(found)
		return tools.Result{Content: "ok"}, nil
	}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := newEngine(t, llmtest.NewScripted(llmtest.Reply(call("c1", "look", `{}`)), text("done")), store).
		Run(context.Background(), harnesscore.RunSpec{RunID: "run-r", Model: "m", Input: "x", Tools: src}); err != nil {
		t.Fatal(err)
	}
	if sawPending.Load() {
		t.Error("a read was journaled as started before running")
	}
}

// ---- approvals ----

func TestDestructiveCallWithoutApproverFailsTheRun(t *testing.T) {
	p := newPayTools(t, false)
	_, err := newEngine(t, llmtest.NewScripted(llmtest.Reply(call("c1", "look", `{}`), call("c2", "refund", `{}`))), memstore.New()).
		Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x", Tools: p.src})
	var re *harnesscore.RunError
	if !errors.As(err, &re) || re.Kind != harnesscore.FailNoApprover || !strings.Contains(re.Message, "refund") {
		t.Fatalf("err = %v", err)
	}
	if len(p.runs("refund"))+len(p.runs("look")) != 0 {
		t.Error("a call of the batch ran although the batch needed an approval nobody could give")
	}
}

func TestInlineApproval(t *testing.T) {
	p := newPayTools(t, false)
	a := &countingApprover{verdict: harnesscore.VerdictApprove}
	rec := &recorder{}
	client := llmtest.NewScripted(llmtest.Reply(call("c1", "refund", `{"order":7}`)), text("Refunded."))
	st, err := newEngine(t, client, memstore.New(), harnesscore.WithApprover(a), harnesscore.WithEvents(rec)).
		Run(context.Background(), harnesscore.RunSpec{RunID: "run-a", Tenant: "t1", Model: "m", Input: "x", Tools: p.src})
	if err != nil {
		t.Fatal(err)
	}
	if len(p.runs("refund")) != 1 || a.asked.Load() != 1 {
		t.Errorf("refund ran %d times, approver asked %d times", len(p.runs("refund")), a.asked.Load())
	}
	req := a.lastReq
	if req.RunID != "run-a" || req.Tenant != "t1" || req.Call.Name != "refund" || req.Risk != tools.RiskDestructive || req.IdempotencyKey != "run-a-1" {
		t.Errorf("approval request = %+v", req)
	}
	if d := st.Approvals["c1"]; d.Verdict != harnesscore.VerdictApprove || d.By != "tester" || d.DecidedAt.IsZero() {
		t.Errorf("recorded decision = %+v", d)
	}
	if got := strings.Join(rec.types(), ","); got != "run_started,llm_call,approval_requested,approval_decided,tool_call,llm_call,run_completed" {
		t.Errorf("events = %s", got)
	}
}

func TestRejectedCallIsNotRun(t *testing.T) {
	p := newPayTools(t, false)
	a := &countingApprover{verdict: harnesscore.VerdictReject, reason: "refunds over $50 need a manager"}
	client := llmtest.NewScripted(llmtest.Reply(call("c1", "look", `{}`), call("c2", "refund", `{}`), call("c3", "look", `{}`)), text("I can't refund that."))
	st, err := newEngine(t, client, memstore.New(), harnesscore.WithApprover(a)).
		Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x", Tools: p.src})
	if err != nil {
		t.Fatal(err)
	}
	if len(p.runs("refund")) != 0 || len(p.runs("look")) != 2 {
		t.Errorf("refund runs %d, look runs %d", len(p.runs("refund")), len(p.runs("look")))
	}
	results := st.Messages[2].Parts
	if len(results) != 3 || results[0].ToolResult.CallID != "c1" || results[2].ToolResult.CallID != "c3" {
		t.Fatalf("results out of order: %+v", results)
	}
	if r := results[1].ToolResult; r.CallID != "c2" || !r.IsError || !strings.Contains(r.Content, "rejected") || !strings.Contains(r.Content, "need a manager") {
		t.Errorf("rejection = %+v", r)
	}
}

func TestApprovalForWrites(t *testing.T) {
	p := newPayTools(t, false)
	a := &countingApprover{verdict: harnesscore.VerdictApprove}
	client := llmtest.NewScripted(llmtest.Reply(call("c1", "look", `{}`), call("c2", "pay", `{}`)), text("ok"))
	if _, err := newEngine(t, client, memstore.New(), harnesscore.WithApprover(a), harnesscore.WithApprovalFor(tools.RiskWrite, tools.RiskDestructive)).
		Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x", Tools: p.src}); err != nil {
		t.Fatal(err)
	}
	if a.asked.Load() != 1 || a.lastReq.Call.Name != "pay" {
		t.Errorf("approver asked %d times, last for %s", a.asked.Load(), a.lastReq.Call.Name)
	}
}

func TestBadApproverFailsTheRun(t *testing.T) {
	for name, a := range map[string]*countingApprover{
		"error":         {err: errors.New("approvals service down")},
		"no verdict":    {verdict: ""},
		"wrong verdict": {verdict: "maybe"},
	} {
		p := newPayTools(t, false)
		_, err := newEngine(t, llmtest.NewScripted(llmtest.Reply(call("c1", "refund", `{}`))), memstore.New(), harnesscore.WithApprover(a)).
			Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x", Tools: p.src})
		var re *harnesscore.RunError
		if !errors.As(err, &re) || re.Kind != harnesscore.FailApproval || len(p.runs("refund")) != 0 {
			t.Errorf("%s: err = %v, refund runs %d", name, err, len(p.runs("refund")))
		}
	}
}

// Async approval: the run suspends, survives in the store, and runs the
// approved call exactly once after Decide and Resume.
func TestAsyncApprovalSuspendsAndResumes(t *testing.T) {
	store := memstore.New()
	p := newPayTools(t, false)
	pending := &countingApprover{verdict: harnesscore.VerdictPending}
	rec := &recorder{}
	e := newEngine(t, llmtest.NewScripted(llmtest.Reply(call("c1", "refund", `{}`))), store, harnesscore.WithApprover(pending), harnesscore.WithEvents(rec))
	st, err := e.Run(context.Background(), harnesscore.RunSpec{RunID: "run-s", Model: "m", Input: "refund order 7", Tools: p.src})
	if !errors.Is(err, harnesscore.ErrSuspended) || st.Status != harnesscore.StatusSuspended || len(p.runs("refund")) != 0 {
		t.Fatalf("run = %s, %v, refund runs %d", st.Status, err, len(p.runs("refund")))
	}
	if load(t, store, "run-s").State.Status != harnesscore.StatusSuspended {
		t.Error("suspension not stored")
	}
	if ev := rec.of(harnesscore.EventRunSuspended); len(ev) != 1 {
		t.Errorf("run_suspended events = %d", len(ev))
	}

	// Still undecided: resuming suspends again without running anything.
	if _, err := e.Resume(context.Background(), "run-s", p.src); !errors.Is(err, harnesscore.ErrSuspended) || len(p.runs("refund")) != 0 {
		t.Fatalf("resume while undecided = %v", err)
	}

	// A person approves, maybe in another process after a deploy.
	later := newEngine(t, llmtest.NewScripted(text("Refunded.")), store, harnesscore.WithApprover(pending), harnesscore.WithEvents(rec))
	if err := later.Decide(context.Background(), "run-s", "c1", harnesscore.Decision{Verdict: harnesscore.VerdictApprove, By: "manager"}); err != nil {
		t.Fatal(err)
	}
	// Recording the same decision again is harmless; a different one is not.
	if err := later.Decide(context.Background(), "run-s", "c1", harnesscore.Decision{Verdict: harnesscore.VerdictApprove}); err != nil {
		t.Errorf("repeated decision = %v", err)
	}
	if err := later.Decide(context.Background(), "run-s", "c1", harnesscore.Decision{Verdict: harnesscore.VerdictReject}); !errors.Is(err, harnesscore.ErrAlreadyDecided) {
		t.Errorf("conflicting decision = %v", err)
	}
	st, err = later.Resume(context.Background(), "run-s", p.src)
	if err != nil || st.Status != harnesscore.StatusCompleted || st.Output != "Refunded." {
		t.Fatalf("resumed = %s %q, %v", st.Status, st.Output, err)
	}
	if keys := p.runs("refund"); len(keys) != 1 || keys[0] != "run-s-1" {
		t.Errorf("refund keys = %v, want one run", keys)
	}
	if d := st.Approvals["c1"]; d.By != "manager" {
		t.Errorf("decision = %+v", d)
	}
	if ev := rec.of(harnesscore.EventApprovalDecided); len(ev) != 1 || ev[0].Approval.Verdict != harnesscore.VerdictApprove {
		t.Errorf("approval_decided events = %+v", ev)
	}
	if err := later.Decide(context.Background(), "run-s", "c1", harnesscore.Decision{Verdict: harnesscore.VerdictApprove}); !errors.Is(err, harnesscore.ErrNotSuspended) {
		t.Errorf("decide on a completed run = %v", err)
	}
}

func TestDecideValidates(t *testing.T) {
	store := memstore.New()
	p := newPayTools(t, false)
	e := newEngine(t, llmtest.NewScripted(llmtest.Reply(call("c1", "refund", `{}`))), store, harnesscore.WithApprover(&countingApprover{verdict: harnesscore.VerdictPending}))
	if _, err := e.Run(context.Background(), harnesscore.RunSpec{RunID: "run-v", Model: "m", Input: "x", Tools: p.src}); !errors.Is(err, harnesscore.ErrSuspended) {
		t.Fatal(err)
	}
	ok := harnesscore.Decision{Verdict: harnesscore.VerdictApprove}
	if err := e.Decide(context.Background(), "run-v", "c1", harnesscore.Decision{Verdict: harnesscore.VerdictPending}); err == nil {
		t.Error("accepted a pending decision")
	}
	if err := e.Decide(context.Background(), "run-v", "nope", ok); err == nil {
		t.Error("accepted a decision for a call that isn't pending")
	}
	if err := e.Decide(context.Background(), "missing", "c1", ok); !errors.Is(err, harnesscore.ErrNotFound) {
		t.Errorf("unknown run = %v", err)
	}
}

// Rejection after suspension: the model is told, the call never runs.
func TestAsyncRejection(t *testing.T) {
	store := memstore.New()
	p := newPayTools(t, false)
	e := newEngine(t, llmtest.NewScripted(llmtest.Reply(call("c1", "refund", `{}`)), text("Not refunded.")), store,
		harnesscore.WithApprover(&countingApprover{verdict: harnesscore.VerdictPending}))
	if _, err := e.Run(context.Background(), harnesscore.RunSpec{RunID: "run-x", Model: "m", Input: "x", Tools: p.src}); !errors.Is(err, harnesscore.ErrSuspended) {
		t.Fatal(err)
	}
	if err := e.Decide(context.Background(), "run-x", "c1", harnesscore.Decision{Verdict: harnesscore.VerdictReject, Reason: "fraud check"}); err != nil {
		t.Fatal(err)
	}
	st, err := e.Resume(context.Background(), "run-x", p.src)
	if err != nil || len(p.runs("refund")) != 0 || !strings.Contains(st.Messages[2].Parts[0].ToolResult.Content, "fraud check") {
		t.Errorf("state %+v, err %v, refund runs %d", st.Messages, err, len(p.runs("refund")))
	}
}

// An inline decision is saved before the call runs: after a crash the
// approver isn't asked again and the call isn't repeated.
func TestApprovalIsNotAskedTwiceAfterACrash(t *testing.T) {
	store := &crashAfterTools{Store: memstore.New()}
	p := newPayTools(t, false)
	a := &countingApprover{verdict: harnesscore.VerdictApprove}
	st, err := newEngine(t, llmtest.NewScripted(llmtest.Reply(call("c1", "refund", `{}`))), store, harnesscore.WithApprover(a)).
		Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x", Tools: p.src})
	if err == nil || len(p.runs("refund")) != 1 {
		t.Fatalf("setup: err %v, refund runs %d", err, len(p.runs("refund")))
	}
	if _, err := newEngine(t, llmtest.NewScripted(text("Done.")), store, harnesscore.WithApprover(a)).Resume(context.Background(), st.RunID, p.src); err != nil {
		t.Fatal(err)
	}
	if a.asked.Load() != 1 || len(p.runs("refund")) != 1 {
		t.Errorf("approver asked %d times, refund ran %d times; want 1 and 1", a.asked.Load(), len(p.runs("refund")))
	}
}

// crashAfterTools loses the first checkpoint that holds tool results, as if
// the process died right after the tools ran.
type crashAfterTools struct {
	*memstore.Store
	lost atomic.Bool
}

func (s *crashAfterTools) Save(ctx context.Context, cp harnesscore.Checkpoint) error {
	msgs := cp.State.Messages
	if len(msgs) > 0 && msgs[len(msgs)-1].Role == llm.RoleTool && s.lost.CompareAndSwap(false, true) {
		return errors.New("simulated crash")
	}
	return s.Store.Save(ctx, cp)
}

func TestApprovalUsesUnknownRiskAsDestructive(t *testing.T) {
	src, err := tools.NewStatic(tools.Func(tools.Def{Name: "mystery"}, func(context.Context, json.RawMessage) (tools.Result, error) {
		return tools.Result{Content: "did something"}, nil
	}))
	if err != nil {
		t.Fatal(err)
	}
	_, err = newEngine(t, llmtest.NewScripted(llmtest.Reply(call("c1", "mystery", `{}`))), memstore.New()).
		Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x", Tools: src})
	var re *harnesscore.RunError
	if !errors.As(err, &re) || re.Kind != harnesscore.FailNoApprover {
		t.Errorf("err = %v: a tool without a risk must need approval", err)
	}
}
