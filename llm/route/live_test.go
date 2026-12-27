//go:build live

// Live tests call real provider APIs and never run in CI. They need both a
// Gemini and a Groq key, and use synthetic prompts:
//
//	GEMINI_API_KEY=... GROQ_API_KEY=... go test -tags=live -v -run Live ./llm/route/
//
// ARDVANE_GEMINI_MODEL and ARDVANE_GROQ_MODEL pick the models.
package route_test

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/llm/gemini"
	"github.com/ardvane/ardvane/llm/openai"
	"github.com/ardvane/ardvane/llm/route"
)

func envOr(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}

func liveEntries(t *testing.T) (gem, groq route.Entry) {
	t.Helper()
	gk, qk := os.Getenv("GEMINI_API_KEY"), os.Getenv("GROQ_API_KEY")
	if gk == "" || qk == "" {
		t.Skip("needs GEMINI_API_KEY and GROQ_API_KEY")
	}
	gc, err := gemini.New(gk)
	if err != nil {
		t.Fatal(err)
	}
	qc, err := openai.New(qk, openai.WithBaseURL(openai.GroqBaseURL), openai.WithName("groq"))
	if err != nil {
		t.Fatal(err)
	}
	return route.Entry{Name: "gemini", Client: gc, Model: envOr("ARDVANE_GEMINI_MODEL", "gemini-flash-lite-latest")},
		route.Entry{Name: "groq", Client: qc, Model: envOr("ARDVANE_GROQ_MODEL", "openai/gpt-oss-20b")}
}

// failAfter answers its first n calls through c, then fails as if the
// provider were overloaded, to force a switch at a chosen point.
type failAfter struct {
	c     llm.Client
	n     int32
	calls atomic.Int32
}

func (f *failAfter) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	if f.calls.Add(1) > f.n {
		return llm.Response{}, &llm.Error{Provider: "test", Kind: llm.ErrOverloaded, Message: "forced switch"}
	}
	return f.c.Chat(ctx, req)
}

var orderTool = llm.Tool{
	Name:        "get_order_status",
	Description: "Look up the shipping status of an order by its number.",
	InputSchema: json.RawMessage(`{"type":"object","properties":{"order_id":{"type":"integer"}},"required":["order_id"]}`),
}

// toolLoop runs call -> result -> answer and returns both replies.
func toolLoop(t *testing.T, c llm.Client) (first, final llm.Response) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	req := llm.Request{
		Model:     "set-by-route",
		System:    "Use the get_order_status tool to answer questions about orders. Never guess.",
		Messages:  []llm.Message{llm.UserText("What is the status of order 42?")},
		Tools:     []llm.Tool{orderTool},
		MaxTokens: 2048,
		Effort:    llm.EffortLow,
	}
	first, err := c.Chat(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	calls := first.Message.ToolCalls()
	if len(calls) == 0 {
		t.Fatalf("no tool call (stop=%s, text=%q)", first.StopReason, first.Message.Text())
	}
	req.Messages = append(req.Messages, first.Message)
	var results []llm.Part
	for _, call := range calls {
		results = append(results, llm.ToolResultPart(llm.ToolResult{CallID: call.ID, Name: call.Name, Content: `{"order_id":42,"status":"shipped"}`}))
	}
	req.Messages = append(req.Messages, llm.Message{Role: llm.RoleTool, Parts: results})
	final, err = c.Chat(ctx, req)
	if err != nil {
		t.Fatalf("second turn failed after the switch: %v", err)
	}
	if !strings.Contains(strings.ToLower(final.Message.Text()), "shipped") {
		t.Errorf("final answer ignores the tool result: %q", final.Message.Text())
	}
	return first, final
}

func thinkingParts(m llm.Message) int {
	n := 0
	for _, p := range m.Parts {
		if p.Type == llm.PartThinking {
			n++
		}
	}
	return n
}

// A switch in the middle of a tool loop, both ways: the second provider
// gets the first one's tool call without its signatures or reasoning, and
// must still accept it (Gemini only does with the stand-in signature).
func TestLiveSwitchMidToolLoop(t *testing.T) {
	gem, groq := liveEntries(t)
	for _, tc := range []struct {
		name          string
		first, second route.Entry
	}{
		{"gemini then groq", gem, groq},
		{"groq then gemini", groq, gem},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a := tc.first
			a.Client = &failAfter{c: tc.first.Client, n: 1}
			f, err := route.NewFallback([]route.Entry{a, tc.second})
			if err != nil {
				t.Fatal(err)
			}
			first, final := toolLoop(t, f)
			t.Logf("first by %s (thinking parts %d), final by %s: %q", first.Message.Origin, thinkingParts(first.Message), final.Message.Origin, final.Message.Text())
			if first.Message.Origin != tc.first.Name || final.Message.Origin != tc.second.Name {
				t.Errorf("origins %q then %q", first.Message.Origin, final.Message.Origin)
			}
		})
	}
}

// A primary whose model doesn't exist falls back at once.
func TestLiveUnknownModelFallsBack(t *testing.T) {
	gem, groq := liveEntries(t)
	groq.Model = "no-such-model-ardvane-test"
	var switched []route.Switch
	f, err := route.NewFallback([]route.Entry{groq, gem}, route.WithOnSwitch(func(s route.Switch) { switched = append(switched, s) }))
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	resp, err := f.Chat(ctx, llm.Request{Model: "x", Messages: []llm.Message{llm.UserText("What is the capital of France? One word.")}, MaxTokens: 256})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("answered by %s: %q; switches %+v", resp.Message.Origin, resp.Message.Text(), switched)
	if resp.Message.Origin != "gemini" || len(switched) != 1 || !strings.Contains(strings.ToLower(resp.Message.Text()), "paris") {
		t.Errorf("resp %+v, switches %+v", resp, switched)
	}
}

// A cascade whose cheap tier always fails the check hands every call to
// the stronger tier, including the second turn of a tool loop that the
// stronger tier itself started.
func TestLiveCascadeEscalates(t *testing.T) {
	gem, groq := liveEntries(t)
	var esc []route.Escalation
	never := func(context.Context, llm.Request, llm.Response) error { return errors.New("test: always escalate") }
	cs, err := route.NewCascade([]route.Entry{gem, groq}, route.WithCheck(never),
		route.WithOnEscalate(func(e route.Escalation) { esc = append(esc, e) }))
	if err != nil {
		t.Fatal(err)
	}
	first, final := toolLoop(t, cs)
	t.Logf("first by %s, final by %s: %q; escalations %d, tokens %+v", first.Message.Origin, final.Message.Origin, final.Message.Text(), len(esc), final.Usage)
	if first.Message.Origin != "groq" || final.Message.Origin != "groq" || len(esc) != 2 || esc[0].Usage.OutputTokens == 0 {
		t.Errorf("origins %q %q, escalations %+v", first.Message.Origin, final.Message.Origin, esc)
	}
	if final.Usage.InputTokens <= esc[1].Usage.InputTokens {
		t.Errorf("usage %+v doesn't include the set-aside reply %+v", final.Usage, esc[1].Usage)
	}
}
