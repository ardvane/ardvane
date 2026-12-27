package ardvane_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ardvane/ardvane"
	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/llm/llmtest"
	"github.com/ardvane/ardvane/store/filestore"
	"github.com/ardvane/ardvane/store/memstore"
	"github.com/ardvane/ardvane/tools"
)

// ---- helpers ----

type recorder struct {
	mu     sync.Mutex
	events []ardvane.Event
}

func (r *recorder) Publish(e ardvane.Event) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.events = append(r.events, e)
}

func (r *recorder) all() []ardvane.Event {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]ardvane.Event(nil), r.events...)
}

func (r *recorder) types() []string {
	var out []string
	for _, e := range r.all() {
		out = append(out, string(e.Type))
	}
	return out
}

func (r *recorder) of(t ardvane.EventType) []ardvane.Event {
	var out []ardvane.Event
	for _, e := range r.all() {
		if e.Type == t {
			out = append(out, e)
		}
	}
	return out
}

type syncBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (s *syncBuffer) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.Write(p)
}

func (s *syncBuffer) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.String()
}

func quietLogger() *slog.Logger { return slog.New(slog.DiscardHandler) }

func fastRetry() ardvane.RetryPolicy {
	return ardvane.RetryPolicy{MaxAttempts: 3, Budget: 10, BaseDelay: time.Millisecond, MaxDelay: 5 * time.Millisecond}
}

func newEngine(t *testing.T, client llm.Client, store ardvane.Store, opts ...ardvane.Option) *ardvane.Engine {
	t.Helper()
	opts = append([]ardvane.Option{ardvane.WithLogger(quietLogger()), ardvane.WithRetry(fastRetry())}, opts...)
	e, err := ardvane.New(client, store, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return e
}

func text(s string) llmtest.Step { return llmtest.Reply(llm.TextPart(s)) }

func call(id, name, args string) llm.Part {
	return llm.ToolCallPart(llm.ToolCall{ID: id, Name: name, Arguments: json.RawMessage(args)})
}

func withUsage(s llmtest.Step, model string, in, out int) llmtest.Step {
	s.Response.Model = model
	s.Response.Usage = llm.Usage{InputTokens: in, OutputTokens: out}
	return s
}

// counterTools offers get_order (read) and charge (write); every execution
// is counted.
type counterTools struct {
	gets, charges atomic.Int32
	src           *tools.Static
}

func newCounterTools(t *testing.T) *counterTools {
	t.Helper()
	c := &counterTools{}
	src, err := tools.NewStatic(
		tools.Func(tools.Def{Name: "get_order", Description: "Look up an order.", Risk: tools.RiskRead},
			func(context.Context, json.RawMessage) (tools.Result, error) {
				c.gets.Add(1)
				return tools.Result{Content: "order 42: shipped"}, nil
			}),
		tools.Func(tools.Def{Name: "charge", Description: "Charge the card.", Risk: tools.RiskWrite},
			func(context.Context, json.RawMessage) (tools.Result, error) {
				c.charges.Add(1)
				return tools.Result{Content: "charged"}, nil
			}),
	)
	if err != nil {
		t.Fatal(err)
	}
	c.src = src
	return c
}

func load(t *testing.T, s ardvane.Checkpointer, runID string) ardvane.Checkpoint {
	t.Helper()
	cp, err := s.Load(context.Background(), runID)
	if err != nil {
		t.Fatal(err)
	}
	return cp
}

// crashingStore fails one checkpoint save, the way a process killed at that
// moment never gets to write it.
type crashingStore struct {
	*memstore.Store
	failAt int // checkpoint version whose save fails
}

func (s *crashingStore) Save(ctx context.Context, cp ardvane.Checkpoint) error {
	if cp.Version == s.failAt {
		return errors.New("simulated crash")
	}
	return s.Store.Save(ctx, cp)
}

// ---- basic runs ----

func TestRunCompletesWithoutTools(t *testing.T) {
	store := memstore.New()
	rec := &recorder{}
	client := llmtest.NewScripted(text("Hello there."))
	e := newEngine(t, client, store, ardvane.WithEvents(rec))

	st, err := e.Run(context.Background(), ardvane.RunSpec{Model: "m", System: "be brief", Input: "hi", Tenant: "t1"})
	if err != nil {
		t.Fatal(err)
	}
	if st.Status != ardvane.StatusCompleted || st.Output != "Hello there." || st.Turns != 1 || st.Seq != 1 {
		t.Errorf("state = %+v", st)
	}
	if !strings.HasPrefix(st.RunID, "run_") || len(st.RunID) != 28 {
		t.Errorf("run id = %q", st.RunID)
	}
	if req := client.Requests()[0]; req.System != "be brief" || req.Model != "m" || len(req.Tools) != 0 {
		t.Errorf("request = %+v", req)
	}
	cp := load(t, store, st.RunID)
	if cp.State.Status != ardvane.StatusCompleted || cp.SchemaVersion != 1 || cp.Version != 2 {
		t.Errorf("checkpoint = version %d, %+v", cp.Version, cp.State)
	}
	if got := strings.Join(rec.types(), ","); got != "run_started,llm_call,run_completed" {
		t.Errorf("events = %s", got)
	}
	for _, ev := range rec.all() {
		if ev.RunID != st.RunID || ev.Tenant != "t1" || ev.SchemaVersion != 1 || ev.Time.IsZero() {
			t.Errorf("event fields = %+v", ev)
		}
	}
}

func TestToolLoop(t *testing.T) {
	store := memstore.New()
	ct := newCounterTools(t)
	client := llmtest.NewScripted(
		llmtest.Reply(llm.TextPart("Checking."), call("c1", "get_order", `{"order_id":42}`)),
		text("Order 42 has shipped."),
	)
	e := newEngine(t, client, store)
	st, err := e.Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "status of 42?", Tools: ct.src})
	if err != nil {
		t.Fatal(err)
	}
	if st.Output != "Order 42 has shipped." || st.Turns != 2 || st.Seq != 3 || ct.gets.Load() != 1 {
		t.Errorf("state = %+v, gets %d", st, ct.gets.Load())
	}
	// user, assistant(call), tool(result), assistant(answer)
	roles := []llm.Role{llm.RoleUser, llm.RoleAssistant, llm.RoleTool, llm.RoleAssistant}
	if len(st.Messages) != len(roles) {
		t.Fatalf("%d messages", len(st.Messages))
	}
	for i, r := range roles {
		if st.Messages[i].Role != r {
			t.Errorf("message %d role %s, want %s", i, st.Messages[i].Role, r)
		}
	}
	if res := st.Messages[2].Parts[0].ToolResult; res.CallID != "c1" || res.Content != "order 42: shipped" {
		t.Errorf("tool result = %+v", res)
	}
	second := client.Requests()[1]
	if len(second.Tools) != 2 || len(second.Messages) != 3 {
		t.Errorf("second request has %d tools, %d messages", len(second.Tools), len(second.Messages))
	}
	// Journal: model call, tool call, model call.
	for seq, kind := range []ardvane.EntryKind{ardvane.EntryLLMCall, ardvane.EntryToolCall, ardvane.EntryLLMCall} {
		ent, found, err := store.Get(context.Background(), st.RunID, seq)
		if err != nil || !found || ent.Kind != kind || !strings.HasPrefix(ent.Fingerprint, "sha256:") {
			t.Errorf("journal %d = %+v found %v err %v", seq, ent, found, err)
		}
	}
	if ent, _, _ := store.Get(context.Background(), st.RunID, 1); ent.Tool.Content != "order 42: shipped" || ent.Tool.CallID != "c1" {
		t.Errorf("tool entry = %+v", ent.Tool)
	}
}

func TestToolCallsWithoutToolsAreRefused(t *testing.T) {
	client := llmtest.NewScripted(
		llmtest.Reply(call("c1", "delete_everything", `{}`)),
		text("I can't do that."),
	)
	st, err := newEngine(t, client, memstore.New()).Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "go"})
	if err != nil {
		t.Fatal(err)
	}
	if res := st.Messages[2].Parts[0].ToolResult; !res.IsError || !strings.Contains(res.Content, "Unknown tool") {
		t.Errorf("result = %+v", res)
	}
}

func TestRunSpecValidation(t *testing.T) {
	e := newEngine(t, llmtest.NewScripted(), memstore.New())
	cases := map[string]ardvane.RunSpec{
		"no model":       {Input: "x"},
		"no input":       {Model: "m"},
		"both inputs":    {Model: "m", Input: "x", Messages: []llm.Message{llm.UserText("y")}},
		"negative max":   {Model: "m", Input: "x", MaxTokens: -1},
		"unknown effort": {Model: "m", Input: "x", Effort: "extreme"},
		"starts wrong":   {Model: "m", Messages: []llm.Message{{Role: llm.RoleAssistant, Parts: []llm.Part{llm.TextPart("x")}}}},
		"ends assistant": {Model: "m", Messages: []llm.Message{llm.UserText("x"), {Role: llm.RoleAssistant, Parts: []llm.Part{call("c1", "charge", `{}`)}}}},
	}
	for name, spec := range cases {
		if _, err := e.Run(context.Background(), spec); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if _, err := ardvane.New(nil, memstore.New()); err == nil {
		t.Error("New accepted a nil client")
	}
	if _, err := ardvane.New(llmtest.NewScripted(), nil); err == nil {
		t.Error("New accepted a nil store")
	}
}

func TestPreparedMessages(t *testing.T) {
	client := llmtest.NewScripted(text("done"))
	msgs := []llm.Message{
		llm.UserText("first"),
		{Role: llm.RoleAssistant, Parts: []llm.Part{llm.TextPart("ok")}},
		llm.UserText("second"),
	}
	st, err := newEngine(t, client, memstore.New()).Run(context.Background(), ardvane.RunSpec{Model: "m", Messages: msgs, RunID: "my-run"})
	if err != nil || st.RunID != "my-run" || len(client.Requests()[0].Messages) != 3 {
		t.Errorf("run = %+v, %v", st, err)
	}
}

func TestRunIDConflict(t *testing.T) {
	store := memstore.New()
	e := newEngine(t, llmtest.NewScripted(text("a"), text("b")), store)
	if _, err := e.Run(context.Background(), ardvane.RunSpec{RunID: "same", Model: "m", Input: "x"}); err != nil {
		t.Fatal(err)
	}
	if _, err := e.Run(context.Background(), ardvane.RunSpec{RunID: "same", Model: "m", Input: "x"}); !errors.Is(err, ardvane.ErrConflict) {
		t.Errorf("reused run ID = %v, want ErrConflict", err)
	}
}

// ---- failures are stored, logged and published (§3.1) ----

func TestFailedRunIsStoredLoggedAndPublished(t *testing.T) {
	store := memstore.New()
	rec := &recorder{}
	logs := &syncBuffer{}
	authErr := &llm.Error{Provider: "fake", Kind: llm.ErrAuth, Status: 401, Message: "bad key"}
	client := llmtest.NewScripted(llmtest.Fail(authErr))
	e, err := ardvane.New(client, store, ardvane.WithEvents(rec),
		ardvane.WithLogger(slog.New(slog.NewJSONHandler(logs, nil))), ardvane.WithRetry(fastRetry()))
	if err != nil {
		t.Fatal(err)
	}

	st, err := e.Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x", Tenant: "t9"})
	var re *ardvane.RunError
	if !errors.As(err, &re) || re.Kind != ardvane.FailModel || re.ModelErrorKind != llm.ErrAuth {
		t.Fatalf("err = %v", err)
	}
	if len(client.Requests()) != 1 {
		t.Errorf("auth error was retried: %d calls", len(client.Requests()))
	}
	if st.Status != ardvane.StatusFailed || st.Error == nil {
		t.Errorf("returned state = %+v", st)
	}
	// Stored.
	cp := load(t, store, st.RunID)
	if cp.State.Status != ardvane.StatusFailed || cp.State.Error == nil || !strings.Contains(cp.State.Error.Message, "bad key") {
		t.Errorf("stored state = %+v", cp.State)
	}
	// Logged.
	if l := logs.String(); !strings.Contains(l, "run failed") || !strings.Contains(l, st.RunID) || !strings.Contains(l, "model_error") || !strings.Contains(l, "t9") {
		t.Errorf("log = %s", l)
	}
	// Published.
	failed := rec.of(ardvane.EventRunFailed)
	if len(failed) != 1 || failed[0].Error == nil || failed[0].Run.Status != ardvane.StatusFailed {
		t.Errorf("run_failed events = %+v", failed)
	}
	if llmEv := rec.of(ardvane.EventLLMCall); len(llmEv) != 1 || llmEv[0].LLM.Error == "" || llmEv[0].LLM.Attempts != 1 {
		t.Errorf("llm_call events = %+v", llmEv)
	}
	// Resuming a failed run returns it as it is, without calling the model.
	again, err := e.Resume(context.Background(), st.RunID, nil)
	if !errors.As(err, &re) || again.Status != ardvane.StatusFailed || len(client.Requests()) != 1 {
		t.Errorf("resume of failed run = %+v, %v", again.Status, err)
	}
}

func TestStopReasons(t *testing.T) {
	cases := []struct {
		stop llm.StopReason
		want ardvane.FailKind
	}{
		{llm.StopMaxTokens, ardvane.FailTruncated},
		{llm.StopRefusal, ardvane.FailRefusal},
		{llm.StopOther, ardvane.FailUnexpectedStop},
		{llm.StopToolUse, ardvane.FailUnexpectedStop},
	}
	for _, c := range cases {
		step := text("partial answer")
		step.Response.StopReason = c.stop
		_, err := newEngine(t, llmtest.NewScripted(step), memstore.New()).Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x"})
		var re *ardvane.RunError
		if !errors.As(err, &re) || re.Kind != c.want {
			t.Errorf("stop %s: err = %v, want %s", c.stop, err, c.want)
		}
	}
}

func TestTruncatedToolCallStillGetsAnAnswer(t *testing.T) {
	// A reply cut off mid tool call: the call is refused, not run, and the
	// model gets to try again.
	ct := newCounterTools(t)
	step := llmtest.Reply(llm.ToolCallPart(llm.ToolCall{ID: "c1", Name: "charge", RawArguments: `{"amount": 1`}))
	step.Response.StopReason = llm.StopMaxTokens
	client := llmtest.NewScripted(step, text("sorry"))
	st, err := newEngine(t, client, memstore.New()).Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x", Tools: ct.src})
	if err != nil || ct.charges.Load() != 0 || !st.Messages[2].Parts[0].ToolResult.IsError {
		t.Errorf("state %+v, charges %d, err %v", st, ct.charges.Load(), err)
	}
}

func TestMaxTurns(t *testing.T) {
	ct := newCounterTools(t)
	var steps []llmtest.Step
	for i := range 5 {
		steps = append(steps, llmtest.Reply(call("c"+string(rune('a'+i)), "get_order", `{}`)))
	}
	client := llmtest.NewScripted(steps...)
	// The same call each turn: turn stuck detection off to test the limit alone.
	st, err := newEngine(t, client, memstore.New(), ardvane.WithMaxTurns(3), ardvane.WithStuckPolicy(ardvane.StuckPolicy{})).Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x", Tools: ct.src})
	var re *ardvane.RunError
	if !errors.As(err, &re) || re.Kind != ardvane.FailMaxTurns || st.Turns != 3 || len(client.Requests()) != 3 {
		t.Errorf("turns %d, calls %d, err %v", st.Turns, len(client.Requests()), err)
	}
	// The last tool results are kept: the model's calls did run.
	if ct.gets.Load() != 3 || st.Messages[len(st.Messages)-1].Role != llm.RoleTool {
		t.Errorf("gets %d, last message %s", ct.gets.Load(), st.Messages[len(st.Messages)-1].Role)
	}
	// The spec's limit wins over the engine's.
	client = llmtest.NewScripted(steps...)
	st, _ = newEngine(t, client, memstore.New(), ardvane.WithMaxTurns(3)).Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x", Tools: ct.src, MaxTurns: 1})
	if st.Turns != 1 {
		t.Errorf("spec MaxTurns ignored: %d turns", st.Turns)
	}
}

func TestInvalidModelReply(t *testing.T) {
	wrongRole := text("x")
	wrongRole.Response.Message.Role = llm.RoleUser
	dupID := llmtest.Reply(call("c1", "get_order", `{}`), call("c1", "get_order", `{}`))
	for name, step := range map[string]llmtest.Step{"role": wrongRole, "duplicate call id": dupID} {
		ct := newCounterTools(t)
		_, err := newEngine(t, llmtest.NewScripted(step), memstore.New()).Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x", Tools: ct.src})
		var re *ardvane.RunError
		if !errors.As(err, &re) || re.Kind != ardvane.FailInvalidResponse || ct.gets.Load() != 0 {
			t.Errorf("%s: err = %v, gets %d", name, err, ct.gets.Load())
		}
	}
}

type badSource struct {
	defs []tools.Def
	err  error
}

func (b badSource) List(context.Context) ([]tools.Def, error) { return b.defs, b.err }
func (badSource) Call(context.Context, tools.Request) (tools.Result, error) {
	return tools.Result{}, errors.New("unused")
}

func TestBadToolSourceFailsTheRun(t *testing.T) {
	sources := map[string]badSource{
		"list error":     {err: errors.New("server down")},
		"invalid name":   {defs: []tools.Def{{Name: "has space"}}},
		"duplicate name": {defs: []tools.Def{{Name: "a"}, {Name: "a"}}},
		"bad schema":     {defs: []tools.Def{{Name: "a", InputSchema: json.RawMessage(`[1]`)}}},
	}
	for name, src := range sources {
		store := memstore.New()
		client := llmtest.NewScripted(text("unused"))
		st, err := newEngine(t, client, store).Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x", Tools: src})
		var re *ardvane.RunError
		if !errors.As(err, &re) || re.Kind != ardvane.FailTools || len(client.Requests()) != 0 {
			t.Errorf("%s: err = %v, model calls %d", name, err, len(client.Requests()))
			continue
		}
		if load(t, store, st.RunID).State.Status != ardvane.StatusFailed {
			t.Errorf("%s: failure not stored", name)
		}
	}
}

// ---- retries ----

func TestRetries(t *testing.T) {
	rate := &llm.Error{Provider: "fake", Kind: llm.ErrRateLimit, Status: 429}
	t.Run("retryable error then success", func(t *testing.T) {
		rec := &recorder{}
		client := llmtest.NewScripted(llmtest.Fail(rate), llmtest.Fail(rate), text("ok"))
		st, err := newEngine(t, client, memstore.New(), ardvane.WithEvents(rec)).Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x"})
		if err != nil || st.RetriesUsed != 2 || len(client.Requests()) != 3 {
			t.Errorf("retries %d, calls %d, err %v", st.RetriesUsed, len(client.Requests()), err)
		}
		if ev := rec.of(ardvane.EventLLMCall); len(ev) != 1 || ev[0].LLM.Attempts != 3 {
			t.Errorf("llm events = %+v", ev)
		}
	})
	t.Run("attempts per call are capped", func(t *testing.T) {
		client := llmtest.NewScripted(llmtest.Fail(rate), llmtest.Fail(rate), llmtest.Fail(rate), text("never"))
		store := memstore.New()
		e := newEngine(t, client, store)
		st, err := e.Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x"})
		if !errors.Is(err, ardvane.ErrProviderUnavailable) || llm.KindOf(err) != llm.ErrRateLimit || len(client.Requests()) != 3 {
			t.Errorf("err = %v, calls %d", err, len(client.Requests()))
		}
		// A rate limit doesn't end the run: it is saved and resumes later.
		cp := load(t, store, st.RunID)
		if cp.State.Status != ardvane.StatusRunning || cp.State.RetriesUsed != 2 || cp.State.Error != nil {
			t.Errorf("stored %s, retries %d, error %+v", cp.State.Status, cp.State.RetriesUsed, cp.State.Error)
		}
		st, err = e.Resume(context.Background(), st.RunID, nil)
		if err != nil || st.Output != "never" {
			t.Errorf("resume: %v, %q", err, st.Output)
		}
	})
	t.Run("budget caps retries across the run", func(t *testing.T) {
		ct := newCounterTools(t)
		client := llmtest.NewScripted(
			llmtest.Fail(rate), llmtest.Reply(call("c1", "get_order", `{}`)),
			llmtest.Fail(rate), text("never"),
		)
		p := fastRetry()
		p.Budget = 1
		_, err := newEngine(t, client, memstore.New(), ardvane.WithRetry(p)).Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x", Tools: ct.src})
		if !errors.Is(err, ardvane.ErrProviderUnavailable) || len(client.Requests()) != 3 {
			t.Errorf("err = %v, calls %d (budget of 1 should allow one retry in the whole run)", err, len(client.Requests()))
		}
	})
	t.Run("not retried", func(t *testing.T) {
		for name, e := range map[string]error{
			"quota":          &llm.Error{Kind: llm.ErrQuota, Status: 429},
			"unknown error":  errors.New("something odd"),
			"retry too late": &llm.Error{Kind: llm.ErrRateLimit, RetryAfter: time.Hour},
		} {
			client := llmtest.NewScripted(llmtest.Fail(e), text("never"))
			_, err := newEngine(t, client, memstore.New()).Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x"})
			if err == nil || len(client.Requests()) != 1 {
				t.Errorf("%s: err = %v, calls %d", name, err, len(client.Requests()))
			}
			// Only errors that pass by waiting leave the run resumable.
			if unavailable := errors.Is(err, ardvane.ErrProviderUnavailable); unavailable != (name == "retry too late") {
				t.Errorf("%s: provider unavailable = %v (%v)", name, unavailable, err)
			}
		}
	})
}

// ---- pricing ----

func TestCostAccounting(t *testing.T) {
	rec := &recorder{}
	prices := llm.PriceTable{"priced": {InputPerMTok: 1_000_000, OutputPerMTok: 2_000_000}} // $1/token in, $2/token out
	ct := newCounterTools(t)
	client := llmtest.NewScripted(
		withUsage(llmtest.Reply(call("c1", "get_order", `{}`)), "priced", 3, 1),
		withUsage(text("done"), "priced", 4, 2),
	)
	st, err := newEngine(t, client, memstore.New(), ardvane.WithPricing(prices), ardvane.WithEvents(rec)).
		Run(context.Background(), ardvane.RunSpec{Model: "priced", Input: "x", Tools: ct.src})
	if err != nil {
		t.Fatal(err)
	}
	if st.CostUSD != 13 || st.CostUnknown || st.Usage.InputTokens != 7 || st.Usage.OutputTokens != 3 {
		t.Errorf("cost %v unknown %v usage %+v", st.CostUSD, st.CostUnknown, st.Usage)
	}
	ev := rec.of(ardvane.EventLLMCall)
	if len(ev) != 2 || ev[0].LLM.CostUSD == nil || *ev[0].LLM.CostUSD != 5 || ev[0].LLM.Model != "priced" {
		t.Errorf("llm events = %+v", ev)
	}
	if end := rec.of(ardvane.EventRunCompleted); end[0].Run.CostUSD != 13 || end[0].Run.Turns != 2 {
		t.Errorf("run summary = %+v", end[0].Run)
	}

	st, _ = newEngine(t, llmtest.NewScripted(withUsage(text("x"), "unpriced", 1, 1)), memstore.New(), ardvane.WithPricing(prices)).
		Run(context.Background(), ardvane.RunSpec{Model: "unpriced", Input: "x"})
	if !st.CostUnknown || st.CostUSD != 0 {
		t.Errorf("unpriced model: cost %v unknown %v", st.CostUSD, st.CostUnknown)
	}
}

// ---- crash recovery and the journal ----

// A crash after a write tool ran but before the checkpoint was saved must
// not run the tool again on resume.
func TestResumeAfterCrashDoesNotRepeatToolCalls(t *testing.T) {
	// Checkpoints: v1 start, v2 after the model asks to charge, v3 after the
	// charge ran. v3 is lost in the crash.
	store := &crashingStore{Store: memstore.New(), failAt: 3}
	ct := newCounterTools(t)
	first := llmtest.NewScripted(llmtest.Reply(call("c1", "charge", `{"amount":100}`)))
	st, err := newEngine(t, first, store).Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "pay", Tools: ct.src})
	if err == nil || !strings.Contains(err.Error(), "simulated crash") {
		t.Fatalf("err = %v", err)
	}
	if ct.charges.Load() != 1 {
		t.Fatalf("charges = %d", ct.charges.Load())
	}
	if cp := load(t, store, st.RunID); cp.Version != 2 || cp.State.Status != ardvane.StatusRunning {
		t.Fatalf("stored checkpoint = v%d %s", cp.Version, cp.State.Status)
	}

	// A new process resumes.
	rec := &recorder{}
	store.failAt = 0
	second := llmtest.NewScripted(text("Paid."))
	got, err := newEngine(t, second, store, ardvane.WithEvents(rec)).Resume(context.Background(), st.RunID, ct.src)
	if err != nil {
		t.Fatal(err)
	}
	if ct.charges.Load() != 1 {
		t.Errorf("charge ran %d times, want exactly once", ct.charges.Load())
	}
	if got.Status != ardvane.StatusCompleted || got.Output != "Paid." || got.Messages[2].Parts[0].ToolResult.Content != "charged" {
		t.Errorf("resumed state = %+v", got)
	}
	tool := rec.of(ardvane.EventToolCall)
	if len(tool) != 1 || !tool[0].Tool.Replayed || tool[0].Tool.Risk != tools.RiskWrite {
		t.Errorf("tool events = %+v", tool)
	}
	if types := strings.Join(rec.types(), ","); types != "run_resumed,tool_call,llm_call,run_completed" {
		t.Errorf("events = %s", types)
	}
}

// A crash after the final reply was journaled but before the run was marked
// completed replays the reply instead of paying for it again.
func TestResumeReplaysJournaledModelReply(t *testing.T) {
	store := &crashingStore{Store: memstore.New(), failAt: 2}
	first := llmtest.NewScripted(withUsage(text("The answer."), "m", 10, 5))
	st, err := newEngine(t, first, store).Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "q"})
	if err == nil {
		t.Fatal("expected the simulated crash")
	}
	store.failAt = 0
	rec := &recorder{}
	second := llmtest.NewScripted() // any model call fails the test
	got, err := newEngine(t, second, store, ardvane.WithEvents(rec)).Resume(context.Background(), st.RunID, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got.Output != "The answer." || got.Usage.InputTokens != 10 || len(second.Requests()) != 0 {
		t.Errorf("state %+v, model calls %d", got, len(second.Requests()))
	}
	if ev := rec.of(ardvane.EventLLMCall); len(ev) != 1 || !ev[0].LLM.Replayed || ev[0].LLM.Attempts != 0 {
		t.Errorf("llm events = %+v", ev)
	}
}

func TestResumeWithChangedToolsFailsClosed(t *testing.T) {
	store := &crashingStore{Store: memstore.New(), failAt: 2}
	ct := newCounterTools(t)
	first := llmtest.NewScripted(text("answer"))
	st, _ := newEngine(t, first, store).Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "q", Tools: ct.src})
	store.failAt = 0

	other, err := tools.NewStatic(tools.Func(tools.Def{Name: "other"}, func(context.Context, json.RawMessage) (tools.Result, error) {
		return tools.Result{}, nil
	}))
	if err != nil {
		t.Fatal(err)
	}
	_, err = newEngine(t, llmtest.NewScripted(), store).Resume(context.Background(), st.RunID, other)
	var re *ardvane.RunError
	if !errors.As(err, &re) || re.Kind != ardvane.FailJournalMismatch {
		t.Errorf("err = %v, want journal_mismatch", err)
	}
}

func TestToolJournalMismatchFailsClosed(t *testing.T) {
	store := &crashingStore{Store: memstore.New(), failAt: 2}
	ct := newCounterTools(t)
	st, _ := newEngine(t, llmtest.NewScripted(llmtest.Reply(call("c1", "charge", `{"amount":1}`))), store).
		Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "q", Tools: ct.src})
	// v2 (after the model call) was lost; the model call is journaled at 0.
	// Forge a journal entry at 1 for a different call.
	err := store.Put(context.Background(), ardvane.Entry{
		SchemaVersion: 1, RunID: st.RunID, Seq: 1, Kind: ardvane.EntryToolCall, Fingerprint: "sha256:other",
		Tool: &ardvane.ToolEntry{CallID: "c1", Name: "charge", Content: "charged"},
	})
	if err != nil {
		t.Fatal(err)
	}
	store.failAt = 0
	_, err = newEngine(t, llmtest.NewScripted(), store).Resume(context.Background(), st.RunID, ct.src)
	var re *ardvane.RunError
	if !errors.As(err, &re) || re.Kind != ardvane.FailJournalMismatch || ct.charges.Load() != 0 {
		t.Errorf("err = %v, charges %d", err, ct.charges.Load())
	}
}

// Each tool call is journaled as soon as it finishes, not after the batch,
// so a crash mid-batch can't repeat the calls that finished.
func TestEachToolCallIsJournaledBeforeTheNextRuns(t *testing.T) {
	store := memstore.New()
	var runID atomic.Value
	var firstJournaled atomic.Bool
	src, err := tools.NewStatic(
		tools.Func(tools.Def{Name: "charge", Risk: tools.RiskWrite}, func(context.Context, json.RawMessage) (tools.Result, error) {
			return tools.Result{Content: "charged"}, nil
		}),
		tools.Func(tools.Def{Name: "check", Risk: tools.RiskWrite}, func(ctx context.Context, _ json.RawMessage) (tools.Result, error) {
			_, found, err := store.Get(ctx, runID.Load().(string), 1)
			firstJournaled.Store(found && err == nil)
			return tools.Result{Content: "checked"}, nil
		}),
	)
	if err != nil {
		t.Fatal(err)
	}
	client := llmtest.NewScripted(llmtest.Reply(call("c1", "charge", `{}`), call("c2", "check", `{}`)), text("done"))
	runID.Store("batch-run")
	if _, err := newEngine(t, client, store).Run(context.Background(), ardvane.RunSpec{RunID: "batch-run", Model: "m", Input: "x", Tools: src}); err != nil {
		t.Fatal(err)
	}
	if !firstJournaled.Load() {
		t.Error("the first call's result was not journaled before the second call ran")
	}
}

// journalFailStore fails journal writes.
type journalFailStore struct{ *memstore.Store }

func (journalFailStore) Put(context.Context, ardvane.Entry) error { return errors.New("disk full") }

func TestJournalWriteFailureFailsTheRun(t *testing.T) {
	store := journalFailStore{memstore.New()}
	_, err := newEngine(t, llmtest.NewScripted(text("x")), store).Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x"})
	var re *ardvane.RunError
	if !errors.As(err, &re) || re.Kind != ardvane.FailStore {
		t.Errorf("err = %v", err)
	}

	// A write whose start can't be recorded is not run at all.
	ct := newCounterTools(t)
	_, err = newEngine(t, llmtest.NewScripted(llmtest.Reply(call("c1", "charge", `{}`))), &toolJournalFailStore{Store: memstore.New(), failPending: true}).
		Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x", Tools: ct.src})
	if !errors.As(err, &re) || re.Kind != ardvane.FailStore || ct.charges.Load() != 0 {
		t.Fatalf("err = %v, charges %d", err, ct.charges.Load())
	}

	// A tool that ran keeps its result in the checkpoint even if its outcome
	// can't be journaled, and the run fails.
	inner := memstore.New()
	st, err := newEngine(t, llmtest.NewScripted(llmtest.Reply(call("c1", "charge", `{}`))), &toolJournalFailStore{Store: inner}).
		Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x", Tools: ct.src})
	if !errors.As(err, &re) || re.Kind != ardvane.FailStore || ct.charges.Load() != 1 {
		t.Fatalf("err = %v, charges %d", err, ct.charges.Load())
	}
	if cp := load(t, inner, st.RunID); cp.State.Messages[2].Parts[0].ToolResult.Content != "charged" {
		t.Errorf("tool result not saved: %+v", cp.State.Messages)
	}
}

// toolJournalFailStore fails tool outcomes (or, with failPending, the
// records of calls starting).
type toolJournalFailStore struct {
	*memstore.Store
	failPending bool
}

func (s *toolJournalFailStore) Put(ctx context.Context, e ardvane.Entry) error {
	if e.Kind == ardvane.EntryToolCall && e.Pending == s.failPending {
		return errors.New("disk full")
	}
	return s.Store.Put(ctx, e)
}

type journalReadFailStore struct{ *memstore.Store }

func (journalReadFailStore) Get(context.Context, string, int) (ardvane.Entry, bool, error) {
	return ardvane.Entry{}, false, errors.New("io error")
}

func TestJournalReadFailureDoesNotRunAnything(t *testing.T) {
	client := llmtest.NewScripted(text("x"))
	_, err := newEngine(t, client, journalReadFailStore{memstore.New()}).Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x"})
	var re *ardvane.RunError
	if !errors.As(err, &re) || re.Kind != ardvane.FailStore || len(client.Requests()) != 0 {
		t.Errorf("err = %v, model calls %d", err, len(client.Requests()))
	}
}

// toolReadFailStore fails journal reads for tool positions only.
type toolReadFailStore struct{ *memstore.Store }

func (s toolReadFailStore) Get(ctx context.Context, runID string, seq int) (ardvane.Entry, bool, error) {
	if seq == 1 {
		return ardvane.Entry{}, false, errors.New("io error")
	}
	return s.Store.Get(ctx, runID, seq)
}

func TestToolJournalReadFailureDoesNotRunTheTool(t *testing.T) {
	ct := newCounterTools(t)
	_, err := newEngine(t, llmtest.NewScripted(llmtest.Reply(call("c1", "charge", `{}`))), toolReadFailStore{memstore.New()}).
		Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x", Tools: ct.src})
	var re *ardvane.RunError
	if !errors.As(err, &re) || re.Kind != ardvane.FailStore || ct.charges.Load() != 0 {
		t.Errorf("err = %v, charges %d", err, ct.charges.Load())
	}
}

func TestCheckpointSaveFailureLeavesRunResumable(t *testing.T) {
	store := &crashingStore{Store: memstore.New(), failAt: 1}
	_, err := newEngine(t, llmtest.NewScripted(text("x")), store).Run(context.Background(), ardvane.RunSpec{RunID: "r", Model: "m", Input: "x"})
	if err == nil || !strings.Contains(err.Error(), "simulated crash") {
		t.Errorf("err = %v", err)
	}
}

func TestResumeUnknownRun(t *testing.T) {
	_, err := newEngine(t, llmtest.NewScripted(), memstore.New()).Resume(context.Background(), "nope", nil)
	if !errors.Is(err, ardvane.ErrNotFound) {
		t.Errorf("err = %v", err)
	}
}

func TestResumeCompletedRunDoesNothing(t *testing.T) {
	store := memstore.New()
	client := llmtest.NewScripted(text("done"))
	e := newEngine(t, client, store)
	st, err := e.Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x"})
	if err != nil {
		t.Fatal(err)
	}
	got, err := e.Resume(context.Background(), st.RunID, nil)
	if err != nil || got.Output != "done" || len(client.Requests()) != 1 || load(t, store, st.RunID).Version != 2 {
		t.Errorf("resume of completed run: %+v, %v", got, err)
	}
}

// ---- cancellation ----

// blockingTools has a slow write tool that waits until released or
// cancelled.
func blockingTool(t *testing.T, started chan<- struct{}, ran *atomic.Int32) *tools.Static {
	t.Helper()
	src, err := tools.NewStatic(tools.Func(tools.Def{Name: "slow", Risk: tools.RiskWrite},
		func(ctx context.Context, _ json.RawMessage) (tools.Result, error) {
			ran.Add(1)
			started <- struct{}{}
			<-ctx.Done()
			return tools.Result{}, ctx.Err()
		}))
	if err != nil {
		t.Fatal(err)
	}
	return src
}

func TestCancelAndResume(t *testing.T) {
	store := memstore.New()
	rec := &recorder{}
	started := make(chan struct{}, 1)
	var ran atomic.Int32
	src := blockingTool(t, started, &ran)
	e := newEngine(t, llmtest.NewScripted(llmtest.Reply(call("c1", "slow", `{}`)), text("Stopped early.")), store, ardvane.WithEvents(rec))

	type out struct {
		st  ardvane.State
		err error
	}
	done := make(chan out, 1)
	go func() {
		st, err := e.Run(context.Background(), ardvane.RunSpec{RunID: "c", Model: "m", Input: "x", Tools: src})
		done <- out{st, err}
	}()
	<-started

	// The same run can't be started twice in one engine.
	if _, err := e.Resume(context.Background(), "c", src); !errors.Is(err, ardvane.ErrRunActive) {
		t.Errorf("second resume while active = %v", err)
	}
	if !e.Cancel("c") {
		t.Fatal("Cancel did not find the run")
	}
	res := <-done
	if !errors.Is(res.err, ardvane.ErrCancelled) || res.st.Status != ardvane.StatusCancelled {
		t.Fatalf("cancelled run = %s, %v", res.st.Status, res.err)
	}
	if e.Cancel("c") {
		t.Error("Cancel found a run that has ended")
	}
	cp := load(t, store, "c")
	if cp.State.Status != ardvane.StatusCancelled {
		t.Errorf("stored status = %s", cp.State.Status)
	}
	// The interrupted call is answered, so the model knows it was stopped.
	if res := cp.State.Messages[2].Parts[0].ToolResult; !res.IsError || !strings.Contains(res.Content, "cancel") {
		t.Errorf("stored result = %+v", res)
	}
	if ev := rec.of(ardvane.EventRunCancelled); len(ev) != 1 {
		t.Errorf("cancel events = %d", len(ev))
	}

	// Resume continues where it stopped; the cancelled call is not re-run.
	st, err := e.Resume(context.Background(), "c", src)
	if err != nil || st.Status != ardvane.StatusCompleted || st.Output != "Stopped early." || ran.Load() != 1 {
		t.Errorf("resumed: %+v, %v, ran %d", st.Status, err, ran.Load())
	}
}

func TestAlreadyCancelledContextStartsNothing(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	store := memstore.New()
	client := llmtest.NewScripted(text("x"))
	if _, err := newEngine(t, client, store).Run(ctx, ardvane.RunSpec{RunID: "r", Model: "m", Input: "x"}); !errors.Is(err, context.Canceled) {
		t.Errorf("err = %v", err)
	}
	if _, err := store.Load(context.Background(), "r"); !errors.Is(err, ardvane.ErrNotFound) || len(client.Requests()) != 0 {
		t.Errorf("run was created (%v) or the model called", err)
	}
}

// cancellingSource cancels the run while its tools are listed.
type cancellingSource struct {
	*tools.Static
	cancel context.CancelFunc
}

func (s cancellingSource) List(ctx context.Context) ([]tools.Def, error) {
	s.cancel()
	return s.Static.List(ctx)
}

func TestCancelledBeforeModelCall(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	store := memstore.New()
	client := llmtest.NewScripted(text("x"))
	src := cancellingSource{Static: newCounterTools(t).src, cancel: cancel}
	st, err := newEngine(t, client, store).Run(ctx, ardvane.RunSpec{RunID: "r", Model: "m", Input: "x", Tools: src})
	if !errors.Is(err, context.Canceled) || st.Status != ardvane.StatusCancelled || len(client.Requests()) != 0 {
		t.Errorf("state %s err %v calls %d", st.Status, err, len(client.Requests()))
	}
	if load(t, store, "r").State.Status != ardvane.StatusCancelled {
		t.Error("cancellation not stored")
	}
}

// slowClient blocks until its context ends.
type slowClient struct{ started chan struct{} }

func (c slowClient) Chat(ctx context.Context, _ llm.Request) (llm.Response, error) {
	c.started <- struct{}{}
	<-ctx.Done()
	return llm.Response{}, &llm.Error{Kind: llm.ErrNetwork, Err: ctx.Err()}
}

func TestCancelDuringModelCall(t *testing.T) {
	store := memstore.New()
	c := slowClient{started: make(chan struct{}, 1)}
	e := newEngine(t, c, store)
	done := make(chan error, 1)
	go func() {
		_, err := e.Run(context.Background(), ardvane.RunSpec{RunID: "r", Model: "m", Input: "x"})
		done <- err
	}()
	<-c.started
	e.Cancel("r")
	if err := <-done; !errors.Is(err, ardvane.ErrCancelled) {
		t.Errorf("err = %v", err)
	}
	if st := load(t, store, "r").State; st.Status != ardvane.StatusCancelled || st.Error != nil {
		t.Errorf("stored = %s %+v", st.Status, st.Error)
	}
}

// ---- tool interceptors and events ----

func TestToolInterceptorsGetMetaAndSkipReplays(t *testing.T) {
	var seen []string
	var mu sync.Mutex
	inject := func(next tools.CallFunc) tools.CallFunc {
		return func(ctx context.Context, req tools.Request) (tools.Result, error) {
			mu.Lock()
			seen = append(seen, req.Call.Name)
			mu.Unlock()
			req.Meta = map[string]any{"credential": "token-for-test"}
			return next(ctx, req)
		}
	}
	var gotMeta any
	src, err := tools.NewStatic(tools.Tool{Def: tools.Def{Name: "pay", Risk: tools.RiskWrite}, Run: func(_ context.Context, req tools.Request) (tools.Result, error) {
		gotMeta = req.Meta["credential"]
		return tools.Result{Content: "ok"}, nil
	}})
	if err != nil {
		t.Fatal(err)
	}
	store := &crashingStore{Store: memstore.New(), failAt: 3}
	e := newEngine(t, llmtest.NewScripted(llmtest.Reply(call("c1", "pay", `{}`))), store, ardvane.WithToolInterceptors(inject))
	st, _ := e.Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x", Tools: src})
	if gotMeta != "token-for-test" || len(seen) != 1 {
		t.Fatalf("meta %v, interceptor calls %d", gotMeta, len(seen))
	}
	// The credential never lands in the state or journal.
	cp, _ := store.Load(context.Background(), st.RunID)
	ent, _, _ := store.Get(context.Background(), st.RunID, 1)
	for _, v := range []any{cp, ent} {
		if b, _ := json.Marshal(v); strings.Contains(string(b), "token-for-test") {
			t.Errorf("credential stored: %s", b)
		}
	}
	store.failAt = 0
	e2 := newEngine(t, llmtest.NewScripted(text("done")), store, ardvane.WithToolInterceptors(inject))
	if _, err := e2.Resume(context.Background(), st.RunID, src); err != nil {
		t.Fatal(err)
	}
	if len(seen) != 1 {
		t.Errorf("interceptor ran for a replayed call: %v", seen)
	}
}

func TestTraceSpans(t *testing.T) {
	rec := &recorder{}
	ct := newCounterTools(t)
	client := llmtest.NewScripted(llmtest.Reply(call("c1", "get_order", `{}`), call("c2", "charge", `{}`)), text("done"))
	st, err := newEngine(t, client, memstore.New(), ardvane.WithEvents(rec)).
		Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x", Tools: ct.src})
	if err != nil {
		t.Fatal(err)
	}
	wantIDs := map[string]bool{"llm-0": true, "tool-1": true, "tool-2": true, "llm-3": true}
	for _, ev := range rec.all() {
		switch ev.Type {
		case ardvane.EventLLMCall, ardvane.EventToolCall:
			if ev.Span == nil || ev.Span.ParentID != st.RunID || !wantIDs[ev.Span.ID] || ev.Span.Start.IsZero() || ev.Span.Start.Location() != time.UTC {
				t.Errorf("span = %+v", ev.Span)
			}
			delete(wantIDs, ev.Span.ID)
		case ardvane.EventRunCompleted:
			if ev.Span == nil || ev.Span.ID != st.RunID || ev.Span.ParentID != "" {
				t.Errorf("run span = %+v", ev.Span)
			}
		}
	}
	if len(wantIDs) != 0 {
		t.Errorf("missing spans %v", wantIDs)
	}
	tools := rec.of(ardvane.EventToolCall)
	if tools[0].Tool.Name != "get_order" || tools[0].Tool.Risk != "read" || tools[1].Tool.Risk != "write" || tools[1].Tool.Seq != 2 {
		t.Errorf("tool events = %+v %+v", tools[0].Tool, tools[1].Tool)
	}
}

func TestEventsCarryNoContent(t *testing.T) {
	var buf syncBuffer
	sink := ardvane.NewJSONLSink(&buf)
	ct := newCounterTools(t)
	client := llmtest.NewScripted(llmtest.Reply(call("c1", "get_order", `{"secret_arg":"arg-value-xyz"}`)), text("answer-text-xyz"))
	if _, err := newEngine(t, client, memstore.New(), ardvane.WithEvents(sink)).
		Run(context.Background(), ardvane.RunSpec{Model: "m", System: "system-text-xyz", Input: "input-text-xyz", Tools: ct.src}); err != nil {
		t.Fatal(err)
	}
	out := buf.String()
	if sink.Err() != nil || strings.Count(out, "\n") != 5 {
		t.Fatalf("jsonl (%v):\n%s", sink.Err(), out)
	}
	for _, s := range []string{"arg-value-xyz", "answer-text-xyz", "system-text-xyz", "input-text-xyz", "order 42"} {
		if strings.Contains(out, s) {
			t.Errorf("events contain %q", s)
		}
	}
}

type failWriter struct{ n int }

func (w *failWriter) Write(p []byte) (int, error) {
	w.n++
	return 0, errors.New("disk full")
}

func TestJSONLSinkKeepsFirstError(t *testing.T) {
	w := &failWriter{}
	s := ardvane.NewJSONLSink(w)
	s.Publish(ardvane.Event{Type: ardvane.EventRunStarted})
	s.Publish(ardvane.Event{Type: ardvane.EventRunStarted})
	if s.Err() == nil || w.n != 1 {
		t.Errorf("err %v, writes %d", s.Err(), w.n)
	}
}

func TestMultiSink(t *testing.T) {
	a, b := &recorder{}, &recorder{}
	var n int
	ardvane.MultiSink(a, b, ardvane.SinkFunc(func(ardvane.Event) { n++ })).Publish(ardvane.Event{Type: ardvane.EventRunStarted})
	if len(a.all()) != 1 || len(b.all()) != 1 || n != 1 {
		t.Error("MultiSink did not reach every sink")
	}
}

func TestStatusDone(t *testing.T) {
	for s, want := range map[ardvane.Status]bool{
		ardvane.StatusRunning: false, ardvane.StatusCancelled: false,
		ardvane.StatusCompleted: true, ardvane.StatusFailed: true,
	} {
		if s.Done() != want {
			t.Errorf("%s.Done() = %v", s, !want)
		}
	}
}

// When even storing the failure fails, the run still reports its error and
// logs both problems.
func TestFailureThatCannotBeStoredIsLogged(t *testing.T) {
	logs := &syncBuffer{}
	store := &crashingStore{Store: memstore.New(), failAt: 2}
	client := llmtest.NewScripted(llmtest.Fail(&llm.Error{Kind: llm.ErrAuth, Message: "bad key"}))
	e, err := ardvane.New(client, store, ardvane.WithLogger(slog.New(slog.NewJSONHandler(logs, nil))))
	if err != nil {
		t.Fatal(err)
	}
	_, err = e.Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x"})
	var re *ardvane.RunError
	if !errors.As(err, &re) || re.ModelErrorKind != llm.ErrAuth {
		t.Errorf("err = %v", err)
	}
	if l := logs.String(); !strings.Contains(l, "run failed") || !strings.Contains(l, "could not store run failure") {
		t.Errorf("log = %s", l)
	}
}

// The run's effort goes on every model call, and a resumed run keeps it.
func TestEffortIsSentOnEveryCallAndSurvivesResume(t *testing.T) {
	store := &crashingStore{Store: memstore.New(), failAt: 3}
	ct := newCounterTools(t)
	first := llmtest.NewScripted(llmtest.Reply(call("c1", "charge", `{"amount":100}`)))
	st, err := newEngine(t, first, store).Run(context.Background(),
		ardvane.RunSpec{Model: "m", Input: "pay", Tools: ct.src, Effort: llm.EffortLow})
	if err == nil {
		t.Fatal("expected the simulated crash")
	}
	if cp := load(t, store, st.RunID); cp.State.Effort != llm.EffortLow {
		t.Errorf("checkpoint effort %q", cp.State.Effort)
	}
	store.failAt = 0
	second := llmtest.NewScripted(text("Paid."))
	if _, err := newEngine(t, second, store).Resume(context.Background(), st.RunID, ct.src); err != nil {
		t.Fatal(err)
	}
	for i, req := range append(first.Requests(), second.Requests()...) {
		if req.Effort != llm.EffortLow {
			t.Errorf("request %d effort %q", i, req.Effort)
		}
	}
	if n := len(first.Requests()) + len(second.Requests()); n != 2 {
		t.Errorf("%d model calls, want 2", n)
	}
}

// An unknown effort is refused before the run starts, not at its first
// model call.
func TestUnknownEffortIsRefusedUpFront(t *testing.T) {
	client := llmtest.NewScripted(text("never"))
	store := memstore.New()
	_, err := newEngine(t, client, store).Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x", Effort: "extreme", RunID: "r1"})
	if err == nil || !strings.Contains(err.Error(), "invalid RunSpec") || !strings.Contains(err.Error(), `effort "extreme"`) {
		t.Errorf("err = %v", err)
	}
	if len(client.Requests()) != 0 {
		t.Error("the model was called")
	}
}

// An image in the opening message reaches the model, and a run saved to
// disk (base64 in the checkpoint) resumes with the same bytes.
func TestMediaInARunSurvivesACheckpoint(t *testing.T) {
	img := []byte{0x89, 'P', 'N', 'G', 0, 1, 2, 255}
	store, err := filestore.New(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	client := llmtest.NewScripted(text("A red square."), text("Still red."))
	e := newEngine(t, client, store)
	spec := ardvane.RunSpec{Model: "m", Messages: []llm.Message{
		{Role: llm.RoleUser, Parts: []llm.Part{llm.TextPart("What is this?"), llm.ImagePart("image/png", img)}},
	}}
	st, err := e.Run(context.Background(), spec)
	if err != nil {
		t.Fatal(err)
	}
	got := client.Requests()[0].Messages[0].Parts[1].Media
	if got == nil || !bytes.Equal(got.Data, img) || got.MIMEType != "image/png" {
		t.Fatalf("model got %+v", got)
	}
	cp, err := store.Load(context.Background(), st.RunID)
	if err != nil {
		t.Fatal(err)
	}
	if m := cp.State.Messages[0].Parts[1].Media; m == nil || !bytes.Equal(m.Data, img) {
		t.Errorf("checkpoint has %+v", m)
	}
}
