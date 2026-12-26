package route

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/llm/llmtest"
)

func quota() error { return &llm.Error{Provider: "p", Kind: llm.ErrQuota, Message: "no credit"} }

func hello() llm.Request {
	return llm.Request{Model: "ignored", Messages: []llm.Message{llm.UserText("hi")}}
}

// clock is a settable time source.
type clock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *clock) now() time.Time { c.mu.Lock(); defer c.mu.Unlock(); return c.t }
func (c *clock) add(d time.Duration) {
	c.mu.Lock()
	c.t = c.t.Add(d)
	c.mu.Unlock()
}

func chain(t *testing.T, opts []Option, clients ...*llmtest.Scripted) *Fallback {
	t.Helper()
	var entries []Entry
	for i, c := range clients {
		entries = append(entries, Entry{Client: c, Model: "model-" + string(rune('a'+i))})
	}
	f, err := NewFallback(entries, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return f
}

func TestFirstEntryAnswers(t *testing.T) {
	a := llmtest.NewScripted(llmtest.Reply(llm.TextPart("from a")))
	b := llmtest.NewScripted()
	f := chain(t, nil, a, b)
	resp, err := f.Chat(context.Background(), hello())
	if err != nil {
		t.Fatal(err)
	}
	if resp.Message.Text() != "from a" || resp.Message.Origin != "model-a" {
		t.Errorf("resp %+v", resp.Message)
	}
	if got := a.Requests()[0].Model; got != "model-a" {
		t.Errorf("model sent %q, want the entry's", got)
	}
	if len(b.Requests()) != 0 {
		t.Error("second entry was called")
	}
}

func TestMovesOnForErrorsAnotherModelMayNotHave(t *testing.T) {
	for _, kind := range []llm.ErrorKind{llm.ErrRateLimit, llm.ErrOverloaded, llm.ErrTimeout, llm.ErrServer,
		llm.ErrNetwork, llm.ErrQuota, llm.ErrAuth, llm.ErrModelNotFound, llm.ErrContextLength} {
		t.Run(string(kind), func(t *testing.T) {
			a := llmtest.NewScripted(llmtest.Fail(&llm.Error{Provider: "p", Kind: kind}))
			b := llmtest.NewScripted(llmtest.Reply(llm.TextPart("from b")))
			var switches []Switch
			f := chain(t, []Option{WithOnSwitch(func(s Switch) { switches = append(switches, s) })}, a, b)
			resp, err := f.Chat(context.Background(), hello())
			if err != nil || resp.Message.Origin != "model-b" {
				t.Fatalf("%v %+v", err, resp)
			}
			if len(switches) != 1 || switches[0].From != "model-a" || switches[0].To != "model-b" || llm.KindOf(switches[0].Err) != kind {
				t.Errorf("switches %+v", switches)
			}
		})
	}
}

func TestStopsForErrorsThatAreTheCallersToFix(t *testing.T) {
	cases := map[string]error{
		"invalid request":  &llm.Error{Provider: "p", Kind: llm.ErrInvalidRequest, Message: "bad field"},
		"not an llm.Error": errors.New("something else"),
	}
	for name, failure := range cases {
		t.Run(name, func(t *testing.T) {
			a := llmtest.NewScripted(llmtest.Fail(failure))
			b := llmtest.NewScripted(llmtest.Reply(llm.TextPart("from b")))
			f := chain(t, nil, a, b)
			if _, err := f.Chat(context.Background(), hello()); !errors.Is(err, failure) {
				t.Errorf("err = %v, want the first entry's error", err)
			}
			if len(b.Requests()) != 0 {
				t.Error("second entry was called")
			}
		})
	}
}

func TestCancelledCallStops(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	a := llmtest.NewScripted(llmtest.Reply(llm.TextPart("x")))
	f := chain(t, nil, a)
	if _, err := f.Chat(ctx, hello()); !errors.Is(err, context.Canceled) {
		t.Errorf("err = %v", err)
	}
	// Cancelled during a call: the error is returned, not fallen back on.
	ctx2, cancel2 := context.WithCancel(context.Background())
	b := &cancelling{cancel: cancel2}
	c := llmtest.NewScripted(llmtest.Reply(llm.TextPart("x")))
	f2, _ := NewFallback([]Entry{{Client: b, Model: "b"}, {Client: c, Model: "c"}})
	if _, err := f2.Chat(ctx2, hello()); llm.KindOf(err) != llm.ErrTimeout || len(c.Requests()) != 0 {
		t.Errorf("err = %v, second calls %d", err, len(c.Requests()))
	}
}

// cancelling cancels the call's context and fails with a retryable error,
// as a client does when the caller gives up mid-call.
type cancelling struct{ cancel func() }

func (c *cancelling) Chat(context.Context, llm.Request) (llm.Response, error) {
	c.cancel()
	return llm.Response{}, &llm.Error{Provider: "p", Kind: llm.ErrTimeout}
}

func TestFailedEntryIsPassedOverForTheCooldown(t *testing.T) {
	clk := &clock{t: time.Unix(1000, 0)}
	a := llmtest.NewScripted(llmtest.Fail(quota()), llmtest.Reply(llm.TextPart("a back")))
	b := llmtest.NewScripted(llmtest.Reply(llm.TextPart("b1")), llmtest.Reply(llm.TextPart("b2")))
	f := chain(t, []Option{WithClock(clk.now), WithCooldown(time.Minute)}, a, b)

	for _, want := range []string{"b1", "b2"} {
		resp, err := f.Chat(context.Background(), hello())
		if err != nil || resp.Message.Text() != want {
			t.Fatalf("got %q %v, want %q", resp.Message.Text(), err, want)
		}
	}
	if n := len(a.Requests()); n != 1 {
		t.Errorf("first entry called %d times during its cooldown, want 1", n)
	}
	clk.add(time.Minute)
	if resp, _ := f.Chat(context.Background(), hello()); resp.Message.Text() != "a back" {
		t.Errorf("after the cooldown got %q", resp.Message.Text())
	}
}

func TestProviderRetryAfterExtendsTheCooldown(t *testing.T) {
	clk := &clock{t: time.Unix(1000, 0)}
	a := llmtest.NewScripted(llmtest.Fail(&llm.Error{Provider: "p", Kind: llm.ErrRateLimit, RetryAfter: 5 * time.Minute}),
		llmtest.Reply(llm.TextPart("a back")))
	b := llmtest.NewScripted(llmtest.Reply(llm.TextPart("b1")), llmtest.Reply(llm.TextPart("b2")))
	f := chain(t, []Option{WithClock(clk.now), WithCooldown(time.Minute)}, a, b)
	f.Chat(context.Background(), hello())
	clk.add(2 * time.Minute)
	if resp, _ := f.Chat(context.Background(), hello()); resp.Message.Text() != "b2" {
		t.Errorf("got %q, want the first entry still passed over", resp.Message.Text())
	}
	clk.add(3 * time.Minute)
	if resp, _ := f.Chat(context.Background(), hello()); resp.Message.Text() != "a back" {
		t.Errorf("got %q after Retry-After", resp.Message.Text())
	}
}

func TestZeroCooldownAlwaysStartsAtTheTop(t *testing.T) {
	// Even a provider's Retry-After doesn't start a cooldown when they are off.
	a := llmtest.NewScripted(llmtest.Fail(&llm.Error{Provider: "p", Kind: llm.ErrRateLimit, RetryAfter: time.Hour}), llmtest.Reply(llm.TextPart("a")))
	b := llmtest.NewScripted(llmtest.Reply(llm.TextPart("b")))
	f := chain(t, []Option{WithCooldown(0)}, a, b)
	f.Chat(context.Background(), hello())
	if resp, _ := f.Chat(context.Background(), hello()); resp.Message.Text() != "a" {
		t.Errorf("got %q", resp.Message.Text())
	}
}

// Entries cooling down are still tried, after the others.
func TestCoolingEntriesAreTriedLast(t *testing.T) {
	clk := &clock{t: time.Unix(1000, 0)}
	a := llmtest.NewScripted(llmtest.Fail(quota()), llmtest.Reply(llm.TextPart("a again")))
	b := llmtest.NewScripted(llmtest.Reply(llm.TextPart("b")), llmtest.Fail(quota()))
	f := chain(t, []Option{WithClock(clk.now)}, a, b)
	f.Chat(context.Background(), hello()) // a fails, b answers
	resp, err := f.Chat(context.Background(), hello())
	if err != nil || resp.Message.Text() != "a again" {
		t.Errorf("got %q %v", resp.Message.Text(), err)
	}
}

// An entry that answers while cooling down is back at the front.
func TestAnswerEndsTheCooldown(t *testing.T) {
	clk := &clock{t: time.Unix(0, 0)}
	a := llmtest.NewScripted(llmtest.Fail(&llm.Error{Provider: "p", Kind: llm.ErrRateLimit, RetryAfter: 10 * time.Minute}),
		llmtest.Reply(llm.TextPart("a while cooling")), llmtest.Reply(llm.TextPart("a first again")))
	b := llmtest.NewScripted(llmtest.Reply(llm.TextPart("b")), llmtest.Fail(quota()), llmtest.Reply(llm.TextPart("b again")))
	f := chain(t, []Option{WithClock(clk.now), WithCooldown(time.Minute)}, a, b)
	f.Chat(context.Background(), hello()) // a fails for 10 minutes, b answers
	clk.add(50 * time.Second)
	if resp, _ := f.Chat(context.Background(), hello()); resp.Message.Text() != "a while cooling" {
		t.Fatalf("got %q", resp.Message.Text())
	}
	clk.add(70 * time.Second) // b's cooldown is over; a's would not be
	if resp, _ := f.Chat(context.Background(), hello()); resp.Message.Text() != "a first again" {
		t.Errorf("got %q, want the first entry back in front", resp.Message.Text())
	}
}

// A call cancelled before it starts never reaches a client, even one that
// doesn't check the context itself.
func TestCancelledBeforeTheCallNeverReachesTheClient(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	called := false
	f, _ := NewFallback([]Entry{{Client: &cancelling{cancel: func() { called = true }}, Model: "m"}})
	if _, err := f.Chat(ctx, hello()); !errors.Is(err, context.Canceled) || called {
		t.Errorf("err = %v, called = %v", err, called)
	}
}

func TestAllEntriesFail(t *testing.T) {
	a := llmtest.NewScripted(llmtest.Fail(&llm.Error{Provider: "p", Kind: llm.ErrRateLimit, RetryAfter: 30 * time.Second}))
	b := llmtest.NewScripted(llmtest.Fail(&llm.Error{Provider: "q", Kind: llm.ErrQuota, RetryAfter: 10 * time.Second}))
	f := chain(t, nil, a, b)
	_, err := f.Chat(context.Background(), hello())
	var e *llm.Error
	if !errors.As(err, &e) {
		t.Fatalf("err = %v", err)
	}
	if e.Kind != llm.ErrRateLimit || !e.Retryable() || e.RetryAfter != 10*time.Second || e.Provider != "route" {
		t.Errorf("error %+v, want the retryable kind and the shortest wait", e)
	}
	if !strings.Contains(e.Message, "all 2 models failed") || !strings.Contains(e.Message, "model-a: p: rate_limit") || !strings.Contains(e.Message, "model-b: q: quota") {
		t.Errorf("message %q", e.Message)
	}

	c := llmtest.NewScripted(llmtest.Fail(&llm.Error{Provider: "p", Kind: llm.ErrAuth}))
	d := llmtest.NewScripted(llmtest.Fail(&llm.Error{Provider: "q", Kind: llm.ErrModelNotFound}))
	_, err = chain(t, nil, c, d).Chat(context.Background(), hello())
	if llm.KindOf(err) != llm.ErrModelNotFound || llm.IsRetryable(err) {
		t.Errorf("err = %v, want the last kind when none is retryable", err)
	}
}

func TestHistoryLosesOtherEntriesProviderState(t *testing.T) {
	call := func(id, sig string) llm.Part {
		return llm.ToolCallPart(llm.ToolCall{ID: id, Name: "f", Arguments: json.RawMessage(`{}`), Signature: sig})
	}
	result := func(id string) llm.Message {
		return llm.Message{Role: llm.RoleTool, Parts: []llm.Part{llm.ToolResultPart(llm.ToolResult{CallID: id, Name: "f", Content: "ok"})}}
	}
	msgs := []llm.Message{
		llm.UserText("go"),
		// No origin: counts as the first entry's.
		{Role: llm.RoleAssistant, Parts: []llm.Part{llm.ThinkingPart(llm.Thinking{Text: "a thinks", Signature: "sig-a"}), call("c1", "call-sig-a")}},
		result("c1"),
		{Role: llm.RoleAssistant, Origin: "model-b", Parts: []llm.Part{llm.ThinkingPart(llm.Thinking{Text: "b thinks", Signature: "sig-b"}), call("c2", "call-sig-b")}},
		result("c2"),
		{Role: llm.RoleAssistant, Origin: "model-b", Parts: []llm.Part{llm.ThinkingPart(llm.Thinking{Signature: "only", Redacted: true})}},
		llm.UserText("and?"),
	}
	req := llm.Request{Model: "x", Messages: msgs}
	f, _ := NewFallback([]Entry{{Client: llmtest.NewScripted(), Model: "model-a"}, {Client: llmtest.NewScripted(), Model: "model-b"}})

	forA := f.historyFor(req.Messages, "model-a")
	if len(forA) != 6 {
		t.Fatalf("for a: %d messages, want the thinking-only one dropped", len(forA))
	}
	if forA[1].Parts[0].Thinking.Signature != "sig-a" || forA[3].Parts[0].Type != llm.PartToolCall || forA[3].Parts[0].ToolCall.Signature != "" {
		t.Errorf("for a: %+v", forA)
	}

	forB := f.historyFor(req.Messages, "model-b")
	if len(forB) != 7 || forB[1].Parts[0].Type != llm.PartToolCall || forB[1].Parts[0].ToolCall.Signature != "" || forB[3].Parts[0].Thinking.Signature != "sig-b" {
		t.Errorf("for b: %+v", forB)
	}
	if msgs[1].Parts[0].Thinking.Signature != "sig-a" || msgs[3].Parts[1].ToolCall.Signature != "call-sig-b" || len(msgs[5].Parts) != 1 {
		t.Error("the caller's messages were changed")
	}

	// Nothing to change: the same slice, no copy.
	own := []llm.Message{llm.UserText("go"), {Role: llm.RoleAssistant, Origin: "model-b", Parts: []llm.Part{llm.TextPart("x")}}}
	if got := f.historyFor(own, "model-b"); &got[0] != &own[0] {
		t.Error("history was copied though nothing changed")
	}
}

// The entry that answers sees only provider state it can use, end to end.
func TestSwitchMidConversationStripsTheOtherEntrysState(t *testing.T) {
	a := llmtest.NewScripted(llmtest.Fail(quota()))
	b := llmtest.NewScripted(llmtest.Reply(llm.TextPart("b answers")))
	f := chain(t, nil, a, b)
	req := llm.Request{Model: "x", Messages: []llm.Message{
		llm.UserText("go"),
		{Role: llm.RoleAssistant, Parts: []llm.Part{llm.ThinkingPart(llm.Thinking{Text: "t", Signature: "sig-a"}), llm.TextPart("Earlier answer.")}},
		llm.UserText("more"),
	}}
	if _, err := f.Chat(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	if a.Requests()[0].Messages[1].Parts[0].Type != llm.PartThinking {
		t.Error("the first entry lost its own thinking")
	}
	got := b.Requests()[0].Messages[1]
	if len(got.Parts) != 1 || got.Parts[0].Text != "Earlier answer." {
		t.Errorf("second entry got %+v", got.Parts)
	}
}

func TestNewFallbackValidates(t *testing.T) {
	c := llmtest.NewScripted()
	bad := map[string][]Entry{
		"empty":          nil,
		"no client":      {{Model: "m"}},
		"no model":       {{Client: c}},
		"duplicate name": {{Client: c, Model: "m"}, {Client: c, Model: "m"}},
	}
	for name, entries := range bad {
		if _, err := NewFallback(entries); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	f, err := NewFallback([]Entry{{Client: c, Model: "m"}, {Client: c, Model: "m", Name: "m-again"}})
	if err != nil || f.entries[0].Name != "m" || f.entries[1].Name != "m-again" {
		t.Errorf("%v %+v", err, f)
	}
}
