package route

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/llm/llmtest"
)

var lookup = llm.Tool{Name: "lookup", InputSchema: json.RawMessage(`{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"]}`)}

func withUsage(s llmtest.Step, in, out int) llmtest.Step {
	s.Response.Usage = llm.Usage{InputTokens: in, OutputTokens: out}
	return s
}

func cascade(t *testing.T, opts []CascadeOption, clients ...*llmtest.Scripted) (*Cascade, *[]Escalation) {
	t.Helper()
	var tiers []Entry
	for i, c := range clients {
		tiers = append(tiers, Entry{Client: c, Model: "tier-" + string(rune('a'+i))})
	}
	var esc []Escalation
	opts = append(opts, WithOnEscalate(func(e Escalation) { esc = append(esc, e) }))
	cs, err := NewCascade(tiers, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return cs, &esc
}

func TestCheapTierAnswersWhenItsReplyPasses(t *testing.T) {
	a := llmtest.NewScripted(withUsage(llmtest.Reply(llm.TextPart("fine")), 10, 2))
	b := llmtest.NewScripted()
	cs, esc := cascade(t, nil, a, b)
	resp, err := cs.Chat(context.Background(), hello())
	if err != nil || resp.Message.Text() != "fine" || resp.Message.Origin != "tier-a" || len(*esc) != 0 {
		t.Fatalf("%v %+v %+v", err, resp, *esc)
	}
	if a.Requests()[0].Model != "tier-a" || len(b.Requests()) != 0 {
		t.Error("wrong model sent or stronger tier asked")
	}
}

func TestFailedReplyEscalatesAndUsageAddsUp(t *testing.T) {
	cut := withUsage(llmtest.Reply(llm.TextPart("half an ans")), 10, 50)
	cut.Response.StopReason = llm.StopMaxTokens
	cut.Response.Model = "cheap-1"
	a := llmtest.NewScripted(cut)
	b := llmtest.NewScripted(withUsage(llmtest.Reply(llm.TextPart("full answer")), 12, 30))
	cs, esc := cascade(t, nil, a, b)
	resp, err := cs.Chat(context.Background(), hello())
	if err != nil || resp.Message.Text() != "full answer" || resp.Message.Origin != "tier-b" {
		t.Fatalf("%v %+v", err, resp)
	}
	if resp.Usage != (llm.Usage{InputTokens: 22, OutputTokens: 80}) {
		t.Errorf("usage %+v, want both tiers counted", resp.Usage)
	}
	e := *esc
	if len(e) != 1 || e[0].From != "tier-a" || e[0].To != "tier-b" || !strings.Contains(e[0].Reason.Error(), "cut off") ||
		e[0].Usage.OutputTokens != 50 || e[0].Model != "cheap-1" {
		t.Errorf("escalations %+v", e)
	}
	if b.Requests()[0].Model != "tier-b" {
		t.Errorf("stronger tier asked for %q", b.Requests()[0].Model)
	}
}

func TestLastTierIsReturnedWhateverTheChecksSay(t *testing.T) {
	refuse := func() llmtest.Step {
		s := llmtest.Reply(llm.TextPart("no"))
		s.Response.StopReason = llm.StopRefusal
		return s
	}
	a, b := llmtest.NewScripted(refuse()), llmtest.NewScripted(refuse())
	cs, esc := cascade(t, nil, a, b)
	resp, err := cs.Chat(context.Background(), hello())
	if err != nil || resp.StopReason != llm.StopRefusal || resp.Message.Origin != "tier-b" || len(*esc) != 1 {
		t.Errorf("%v %+v %+v", err, resp, *esc)
	}
}

func TestCustomChecksRunAfterBasicAndInOrder(t *testing.T) {
	var ran []string
	first := func(_ context.Context, _ llm.Request, resp llm.Response) error {
		ran = append(ran, "first")
		if !strings.Contains(resp.Message.Text(), "42") {
			return errors.New("answer must mention 42")
		}
		return nil
	}
	second := func(context.Context, llm.Request, llm.Response) error { ran = append(ran, "second"); return nil }
	a := llmtest.NewScripted(llmtest.Reply(llm.TextPart("7")))
	b := llmtest.NewScripted(llmtest.Reply(llm.TextPart("42")))
	cs, esc := cascade(t, []CascadeOption{WithCheck(first), WithCheck(second)}, a, b)
	resp, err := cs.Chat(context.Background(), hello())
	if err != nil || resp.Message.Text() != "42" {
		t.Fatalf("%v %+v", err, resp)
	}
	if len(ran) != 1 || ran[0] != "first" || (*esc)[0].Reason.Error() != "answer must mention 42" {
		t.Errorf("ran %v, escalations %+v (second check should stop after the first fails; the last tier isn't checked)", ran, *esc)
	}
	// A reply Basic rejects never reaches the custom checks.
	ran = nil
	empty := llmtest.NewScripted(llmtest.Reply(llm.TextPart("  ")))
	cs2, _ := cascade(t, []CascadeOption{WithCheck(first)}, empty, llmtest.NewScripted(llmtest.Reply(llm.TextPart("42"))))
	cs2.Chat(context.Background(), hello())
	if len(ran) != 0 {
		t.Errorf("custom check ran on a reply Basic rejected: %v", ran)
	}
}

func TestTierErrors(t *testing.T) {
	a := llmtest.NewScripted(llmtest.Fail(quota()))
	b := llmtest.NewScripted(llmtest.Reply(llm.TextPart("b")))
	cs, esc := cascade(t, nil, a, b)
	if resp, err := cs.Chat(context.Background(), hello()); err != nil || resp.Message.Origin != "tier-b" || llm.KindOf((*esc)[0].Reason) != llm.ErrQuota {
		t.Errorf("%v %+v %+v", err, resp, *esc)
	}
	invalid := &llm.Error{Provider: "p", Kind: llm.ErrInvalidRequest}
	c := llmtest.NewScripted(llmtest.Fail(invalid))
	d := llmtest.NewScripted(llmtest.Reply(llm.TextPart("d")))
	cs2, _ := cascade(t, nil, c, d)
	if _, err := cs2.Chat(context.Background(), hello()); !errors.Is(err, invalid) || len(d.Requests()) != 0 {
		t.Errorf("err = %v; an invalid request must not escalate", err)
	}
	e := llmtest.NewScripted(llmtest.Reply(llm.TextPart("  ")))
	f := llmtest.NewScripted(llmtest.Fail(quota()))
	cs3, _ := cascade(t, nil, e, f)
	if _, err := cs3.Chat(context.Background(), hello()); llm.KindOf(err) != llm.ErrQuota {
		t.Errorf("err = %v; the last tier's error is returned", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	called := false
	cs4, _ := NewCascade([]Entry{{Client: &cancelling{cancel: func() { called = true }}, Model: "m"}})
	if _, err := cs4.Chat(ctx, hello()); !errors.Is(err, context.Canceled) || called {
		t.Errorf("err = %v, called %v", err, called)
	}
	ctx5, cancel5 := context.WithCancel(context.Background())
	g := llmtest.NewScripted(llmtest.Reply(llm.TextPart("x")))
	cs5, _ := NewCascade([]Entry{{Client: &cancelling{cancel: cancel5}, Model: "a"}, {Client: g, Model: "b"}})
	if _, err := cs5.Chat(ctx5, hello()); llm.KindOf(err) != llm.ErrTimeout || len(g.Requests()) != 0 {
		t.Errorf("err = %v; a call cancelled mid-way must not escalate", err)
	}
}

func TestBasic(t *testing.T) {
	call := func(name, args, raw string) llm.Part {
		return llm.ToolCallPart(llm.ToolCall{ID: "c", Name: name, Arguments: json.RawMessage(args), RawArguments: raw})
	}
	reply := func(stop llm.StopReason, parts ...llm.Part) llm.Response {
		return llm.Response{Message: llm.Message{Role: llm.RoleAssistant, Parts: parts}, StopReason: stop}
	}
	withTools := llm.Request{Model: "m", Messages: hello().Messages, Tools: []llm.Tool{lookup}}
	structured := llm.Request{Model: "m", Messages: hello().Messages, Output: &llm.OutputFormat{Name: "o", Schema: json.RawMessage(`{}`)}}
	tests := []struct {
		name string
		req  llm.Request
		resp llm.Response
		want string // "" = accepted
	}{
		{"plain answer", hello(), reply(llm.StopEndTurn, llm.TextPart("hi")), ""},
		{"cut off", hello(), reply(llm.StopMaxTokens, llm.TextPart("hi")), "cut off"},
		{"refused", hello(), reply(llm.StopRefusal, llm.TextPart("no")), "refused"},
		{"empty", hello(), reply(llm.StopEndTurn, llm.ThinkingPart(llm.Thinking{Text: "hmm"}), llm.TextPart(" \n")), "empty"},
		{"good call", withTools, reply(llm.StopToolUse, call("lookup", `{"id":4}`, "")), ""},
		{"unknown tool", withTools, reply(llm.StopToolUse, call("delete_all", `{}`, "")), "not one of the offered tools"},
		{"bad arguments", withTools, reply(llm.StopToolUse, call("lookup", `{}`, "{id: 4")), "not a JSON object"},
		{"missing required", withTools, reply(llm.StopToolUse, call("lookup", `{"name":"x"}`, "")), `lacks the required argument "id"`},
		{"empty arguments", withTools, reply(llm.StopToolUse, call("lookup", ``, "")), `lacks the required argument "id"`},
		{"no required list", llm.Request{Tools: []llm.Tool{{Name: "free", InputSchema: json.RawMessage(`{"type":"object"}`)}}},
			reply(llm.StopToolUse, call("free", `{}`, "")), ""},
		{"structured ok", structured, reply(llm.StopEndTurn, llm.TextPart(` {"a":1} `)), ""},
		{"structured not JSON", structured, reply(llm.StopEndTurn, llm.TextPart("Sure! {\"a\":1}")), "not a JSON object"},
		{"structured array", structured, reply(llm.StopEndTurn, llm.TextPart(`[1]`)), "not a JSON object"},
		{"structured null", structured, reply(llm.StopEndTurn, llm.TextPart(`null`)), "not a JSON object"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := Basic(context.Background(), tt.req, tt.resp)
			switch {
			case tt.want == "" && err != nil:
				t.Errorf("rejected: %v", err)
			case tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)):
				t.Errorf("err = %v, want %q", err, tt.want)
			}
		})
	}
}

// Each call starts at the cheapest tier again, and the stronger tier's
// reply reaches the cheap tier without its provider state.
func TestEachCallStartsCheapAndHistoryIsRewritten(t *testing.T) {
	a := llmtest.NewScripted(llmtest.Reply(llm.TextPart(" ")), llmtest.Reply(llm.TextPart("a answers now")))
	b := llmtest.NewScripted(llmtest.Reply(llm.ThinkingPart(llm.Thinking{Text: "t", Signature: "sig-b"}), llm.TextPart("b answers")))
	cs, _ := cascade(t, nil, a, b)
	first, err := cs.Chat(context.Background(), hello())
	if err != nil || first.Message.Origin != "tier-b" {
		t.Fatalf("%v %+v", err, first)
	}
	req := hello()
	req.Messages = append(req.Messages, first.Message, llm.UserText("again"))
	second, err := cs.Chat(context.Background(), req)
	if err != nil || second.Message.Origin != "tier-a" {
		t.Fatalf("%v %+v", err, second)
	}
	got := a.Requests()[1].Messages[1]
	if len(got.Parts) != 1 || got.Parts[0].Text != "b answers" {
		t.Errorf("cheap tier got %+v", got.Parts)
	}
}

func TestNewCascadeValidates(t *testing.T) {
	if _, err := NewCascade(nil); err == nil {
		t.Error("empty cascade accepted")
	}
	c := llmtest.NewScripted(llmtest.Reply(llm.TextPart("only")))
	cs, err := NewCascade([]Entry{{Client: c, Model: "m"}})
	if err != nil {
		t.Fatal(err)
	}
	if resp, err := cs.Chat(context.Background(), hello()); err != nil || resp.Message.Origin != "m" {
		t.Errorf("%v %+v", err, resp)
	}
}
