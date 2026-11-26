package tools

import (
	"context"
	"encoding/json"
	"errors"
	"strconv"
	"strings"
	"testing"

	"github.com/harnesscore/harnesscore/llm"
)

func TestRiskFailsClosed(t *testing.T) {
	cases := map[Risk]Risk{
		RiskRead: RiskRead, RiskWrite: RiskWrite, RiskDestructive: RiskDestructive,
		"": RiskDestructive, "READ": RiskDestructive, "safe": RiskDestructive,
	}
	for in, want := range cases {
		if got := in.Effective(); got != want {
			t.Errorf("Risk(%q).Effective() = %q, want %q", in, got, want)
		}
	}
}

func TestValidateName(t *testing.T) {
	for _, ok := range []string{"a", "get_order", "_private", "list-issues", "A1", strings.Repeat("x", 64)} {
		if err := ValidateName(ok); err != nil {
			t.Errorf("ValidateName(%q) = %v", ok, err)
		}
	}
	for _, bad := range []string{"", "1abc", "-x", "has space", "dot.name", "slash/name", "émoji", strings.Repeat("x", 65)} {
		if err := ValidateName(bad); err == nil {
			t.Errorf("ValidateName(%q) succeeded", bad)
		}
	}
}

func TestDefLLM(t *testing.T) {
	got := Def{Name: "ping", Description: "Ping"}.LLM()
	if got.Name != "ping" || got.Description != "Ping" || string(got.InputSchema) != `{"type":"object","properties":{}}` {
		t.Errorf("LLM() = %+v", got)
	}
	schema := json.RawMessage(`{"type":"object","properties":{"q":{"type":"string"}}}`)
	if got := (Def{Name: "s", InputSchema: schema}).LLM(); string(got.InputSchema) != string(schema) {
		t.Errorf("schema changed: %s", got.InputSchema)
	}
}

type lookup struct {
	OrderID int `json:"order_id"`
}

func TestTyped(t *testing.T) {
	called := 0
	tool := Typed(Def{Name: "get_order"}, func(_ context.Context, in lookup) (Result, error) {
		called++
		return Result{Content: "order " + strconv.Itoa(in.OrderID)}, nil
	})
	run := func(args string) Result {
		t.Helper()
		res, err := tool.Run(context.Background(), Request{Call: callWith("get_order", args)})
		if err != nil {
			t.Fatal(err)
		}
		return res
	}
	if res := run(`{"order_id":7}`); res.IsError || res.Content != "order 7" {
		t.Errorf("valid args: %+v", res)
	}
	if res := run(""); res.IsError || res.Content != "order 0" {
		t.Errorf("empty args: %+v", res)
	}
	before := called
	for _, bad := range []string{`{"order":7}`, `{"order_id":"seven"}`, `[1]`} {
		res := run(bad)
		if !res.IsError || !strings.Contains(res.Content, "get_order") || !strings.Contains(res.Content, "input schema") {
			t.Errorf("args %s: %+v, want an IsError result naming the tool", bad, res)
		}
	}
	if called != before {
		t.Error("function was called with arguments that don't match")
	}
}

func TestFunc(t *testing.T) {
	tool := Func(Def{Name: "echo"}, func(_ context.Context, args json.RawMessage) (Result, error) {
		return Result{Content: string(args)}, nil
	})
	res, err := tool.Run(context.Background(), Request{Call: callWith("echo", `{"a":1}`)})
	if err != nil || res.Content != `{"a":1}` {
		t.Errorf("got %+v, %v", res, err)
	}
}

func TestNewStaticRejectsBadTools(t *testing.T) {
	ok := Tool{Def: Def{Name: "ok"}, Run: noop}
	cases := map[string][]Tool{
		"invalid name": {{Def: Def{Name: "bad name"}, Run: noop}},
		"duplicate":    {ok, ok},
		"no function":  {{Def: Def{Name: "nofn"}}},
	}
	for name, list := range cases {
		if _, err := NewStatic(list...); err == nil {
			t.Errorf("%s: NewStatic succeeded", name)
		}
	}
}

func TestStatic(t *testing.T) {
	s, err := NewStatic(Tool{Def: Def{Name: "a"}, Run: reply("from a")}, Tool{Def: Def{Name: "b"}, Run: reply("from b")})
	if err != nil {
		t.Fatal(err)
	}
	defs, _ := s.List(context.Background())
	if len(defs) != 2 || defs[0].Name != "a" || defs[1].Name != "b" {
		t.Errorf("List = %+v", defs)
	}
	if res, err := s.Call(context.Background(), Request{Call: callWith("b", "{}")}); err != nil || res.Content != "from b" {
		t.Errorf("Call b = %+v, %v", res, err)
	}
	if _, err := s.Call(context.Background(), Request{Call: callWith("zzz", "{}")}); err == nil {
		t.Error("calling a missing tool succeeded")
	}
}

func TestSetRoutesAndRejectsClashes(t *testing.T) {
	a := mustStatic(t, Tool{Def: Def{Name: "a"}, Run: reply("from a")})
	b := mustStatic(t, Tool{Def: Def{Name: "b"}, Run: reply("from b")})
	ctx := context.Background()

	set := NewSet(a, b)
	if _, err := set.Call(ctx, Request{Call: callWith("a", "{}")}); err == nil {
		t.Error("Call before List succeeded")
	}
	defs, err := set.List(ctx)
	if err != nil || len(defs) != 2 {
		t.Fatalf("List = %+v, %v", defs, err)
	}
	if res, err := set.Call(ctx, Request{Call: callWith("b", "{}")}); err != nil || res.Content != "from b" {
		t.Errorf("Call b = %+v, %v", res, err)
	}

	clash := mustStatic(t, Tool{Def: Def{Name: "a"}, Run: reply("impostor")})
	if _, err := NewSet(a, clash).List(ctx); err == nil || !strings.Contains(err.Error(), "more than one source") {
		t.Errorf("clashing names: err = %v", err)
	}
	if _, err := NewSet(listOnly{defs: []Def{{Name: "bad name"}}}).List(ctx); err == nil {
		t.Error("invalid name from a source was accepted")
	}
	if _, err := NewSet(listOnly{err: errors.New("down")}).List(ctx); err == nil {
		t.Error("source error was swallowed")
	}
}

// --- helpers shared with exec_test.go ---

func callWith(name, args string) llm.ToolCall {
	return llm.ToolCall{ID: "call_" + name, Name: name, Arguments: json.RawMessage(args)}
}

func noop(context.Context, Request) (Result, error) { return Result{}, nil }

func reply(s string) CallFunc {
	return func(context.Context, Request) (Result, error) { return Result{Content: s}, nil }
}

func mustStatic(t *testing.T, tools ...Tool) *Static {
	t.Helper()
	s, err := NewStatic(tools...)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

type listOnly struct {
	defs []Def
	err  error
}

func (l listOnly) List(context.Context) ([]Def, error) { return l.defs, l.err }
func (l listOnly) Call(context.Context, Request) (Result, error) {
	return Result{}, errors.New("not callable")
}
