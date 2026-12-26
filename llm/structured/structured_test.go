package structured

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/llm/llmtest"
)

type order struct {
	ID     int      `json:"id"`
	Item   string   `json:"item"`
	Price  float64  `json:"price"`
	Tags   []string `json:"tags,omitempty"`
	Refund bool     `json:"refund"`
}

// native wraps a scripted client and reports native structured output.
type native struct{ *llmtest.Scripted }

func (native) NativeOutput(string) bool { return true }

func text(s string) llmtest.Step { return llmtest.Reply(llm.TextPart(s)) }

func ask() llm.Request {
	return llm.Request{Model: "m", System: "You read support emails.", Messages: []llm.Message{llm.UserText("Order 7, a lamp for EUR 49, arrived broken.")}}
}

const good = `{"id":7,"item":"lamp","price":49,"refund":true}`

func TestPortableParsesFencedReplies(t *testing.T) {
	c := llmtest.NewScripted(text("```json\n" + good + "\n```"))
	got, res, err := Generate[order](context.Background(), c, ask())
	if err != nil || got.ID != 7 || got.Item != "lamp" || got.Price != 49 || !got.Refund {
		t.Fatalf("%v %+v", err, got)
	}
	if res.Native || res.FellBack || res.Attempts != 1 || res.Model != "scripted" || !strings.Contains(res.Raw, "```json") {
		t.Errorf("result %+v", res)
	}
	req := c.Requests()[0]
	if req.Output != nil {
		t.Error("portable mode sent a native output format")
	}
	if !strings.HasPrefix(req.System, "You read support emails.") || !strings.Contains(req.System, `"price":{"type":"number"}`) ||
		!strings.Contains(req.System, "no code fences") {
		t.Errorf("system prompt:\n%s", req.System)
	}
}

func TestNativeSendsTheSchemaAndStillValidates(t *testing.T) {
	c := native{llmtest.NewScripted(text(`{"id":7,"item":"lamp","price":"49","refund":true}`), text(good))}
	got, res, err := Generate[order](context.Background(), c, ask(), WithName("order"))
	if err != nil || got.Price != 49 || !res.Native || res.Attempts != 2 {
		t.Fatalf("%v %+v %+v", err, got, res)
	}
	reqs := c.Requests()
	o := reqs[0].Output
	if o == nil || o.Name != "order" || !strings.Contains(string(o.Schema), `"required":["id","item","price","refund"]`) {
		t.Fatalf("output format %+v", o)
	}
	// The repair request carries the bad reply and says exactly what was wrong.
	msgs := reqs[1].Messages
	last := msgs[len(msgs)-1].Text()
	if len(msgs) != 3 || msgs[1].Role != llm.RoleAssistant || !strings.Contains(last, "at /properties/price") || !strings.Contains(last, `want "number"`) {
		t.Errorf("repair message %q (%d messages)", last, len(msgs))
	}
	if reqs[1].Output == nil {
		t.Error("the repair dropped native output")
	}
}

func TestRepairsRunOut(t *testing.T) {
	c := llmtest.NewScripted(text("Sure! Here it is."), text(`{"id":7}`), text(`[1,2]`))
	_, res, err := Generate[order](context.Background(), c, ask())
	var oe *OutputError
	if !errors.As(err, &oe) || !errors.Is(err, ErrInvalidOutput) || oe.Attempts != 3 || oe.Raw != "[1,2]" || res.Attempts != 3 {
		t.Fatalf("%v %+v", err, res)
	}
	reqs := c.Requests()
	if !strings.Contains(reqs[1].Messages[2].Text(), "isn't valid JSON") || !strings.Contains(reqs[2].Messages[4].Text(), "required") {
		t.Errorf("repair reasons: %q / %q", reqs[1].Messages[2].Text(), reqs[2].Messages[4].Text())
	}
	if !strings.Contains(err.Error(), "after 3 attempts") {
		t.Errorf("error %q", err)
	}

	c = llmtest.NewScripted(text("nope"))
	if _, _, err := Generate[order](context.Background(), c, ask(), WithRepairs(0)); !errors.Is(err, ErrInvalidOutput) || len(c.Requests()) != 1 {
		t.Errorf("no repairs: %v, %d calls", err, len(c.Requests()))
	}
}

func TestFallsBackOnceWhenTheProviderRefusesNativeOutput(t *testing.T) {
	refuse := &llm.Error{Provider: "p", Kind: llm.ErrInvalidRequest, Status: 400, Message: "output_config not supported for this model"}
	c := native{llmtest.NewScripted(llmtest.Fail(refuse), text(good))}
	got, res, err := Generate[order](context.Background(), c, ask())
	if err != nil || got.ID != 7 || res.Native || !res.FellBack || res.Attempts != 1 {
		t.Fatalf("%v %+v", err, res)
	}
	if reqs := c.Requests(); reqs[0].Output == nil || reqs[1].Output != nil {
		t.Error("fallback didn't drop the output format")
	}
	// Only once: a portable request refused as invalid is a real error.
	c = native{llmtest.NewScripted(llmtest.Fail(refuse), llmtest.Fail(refuse))}
	if _, _, err := Generate[order](context.Background(), c, ask()); llm.KindOf(err) != llm.ErrInvalidRequest {
		t.Errorf("second refusal: %v", err)
	}
	// Native mode never falls back, and other errors pass through.
	c = native{llmtest.NewScripted(llmtest.Fail(refuse))}
	if _, _, err := Generate[order](context.Background(), c, ask(), WithMode(Native)); llm.KindOf(err) != llm.ErrInvalidRequest || len(c.Requests()) != 1 {
		t.Errorf("native mode fell back: %v", err)
	}
	rate := &llm.Error{Kind: llm.ErrRateLimit, Status: 429}
	c = native{llmtest.NewScripted(llmtest.Fail(rate))}
	if _, _, err := Generate[order](context.Background(), c, ask()); llm.KindOf(err) != llm.ErrRateLimit || len(c.Requests()) != 1 {
		t.Errorf("rate limit: %v", err)
	}
}

func TestModes(t *testing.T) {
	c := llmtest.NewScripted(text(good))
	if _, _, err := Generate[order](context.Background(), c, ask(), WithMode(Native)); !errors.Is(err, ErrNotNative) || len(c.Requests()) != 0 {
		t.Errorf("native on a plain client: %v", err)
	}
	n := native{llmtest.NewScripted(text(good))}
	if _, res, err := Generate[order](context.Background(), n, ask(), WithMode(Portable)); err != nil || res.Native || n.Requests()[0].Output != nil {
		t.Errorf("portable on a native client: %v %+v", err, res)
	}
	for _, opt := range []Option{WithMode("fast"), WithRepairs(-1)} {
		if _, _, err := Generate[order](context.Background(), c, ask(), opt); err == nil {
			t.Error("bad option accepted")
		}
	}
	r := ask()
	r.Tools = []llm.Tool{{Name: "t", InputSchema: json.RawMessage(`{}`)}}
	if _, _, err := Generate[order](context.Background(), c, r); err == nil || !strings.Contains(err.Error(), "tools") {
		t.Errorf("tools: %v", err)
	}
	if _, _, err := Generate[chan int](context.Background(), c, ask()); err == nil {
		t.Error("a type with no JSON Schema was accepted")
	}
}

func TestTruncatedAndRefusedReplies(t *testing.T) {
	cut := text(`{"id":7,"item":"la`)
	cut.Response.StopReason = llm.StopMaxTokens
	if _, res, err := Generate[order](context.Background(), llmtest.NewScripted(cut), ask()); !errors.Is(err, ErrTruncated) || res.Attempts != 1 {
		t.Errorf("truncated: %v", err)
	}
	no := text("I can't help with that.")
	no.Response.StopReason = llm.StopRefusal
	if _, _, err := Generate[order](context.Background(), llmtest.NewScripted(no), ask()); !errors.Is(err, ErrRefused) {
		t.Errorf("refused: %v", err)
	}
}

func TestDecodeReasons(t *testing.T) {
	c := llmtest.NewScripted(text(`{"id":7,"item":"lamp","price":49,"refund":true,"extra":1}`), text(`{"id":7,"item":"lamp","price":49,"refund":true} trailing`),
		text("   "), text("```"), text(good))
	got, res, err := Generate[order](context.Background(), c, ask(), WithRepairs(4))
	if err != nil || got.ID != 7 || res.Attempts != 5 {
		t.Fatalf("%v %+v", err, res)
	}
	reqs := c.Requests()
	for i, want := range []string{"extra", "text after the JSON value", "empty", "empty"} {
		if m := reqs[i+1].Messages; !strings.Contains(m[len(m)-1].Text(), want) {
			t.Errorf("repair %d lacks %q: %q", i+1, want, m[len(m)-1].Text())
		}
	}
}

func TestCustomSchemaAndUsage(t *testing.T) {
	schema := json.RawMessage(`{"type":"object","properties":{"verdict":{"enum":["approve","reject"]}},"required":["verdict"],"additionalProperties":false}`)
	type verdict struct {
		Verdict string `json:"verdict"`
	}
	one, two := text(`{"verdict":"maybe"}`), text(`{"verdict":"reject"}`)
	one.Response.Usage, two.Response.Usage = llm.Usage{InputTokens: 10, OutputTokens: 2}, llm.Usage{InputTokens: 20, OutputTokens: 3}
	c := llmtest.NewScripted(one, two)
	req := ask()
	before := len(req.Messages)
	got, res, err := Generate[verdict](context.Background(), c, req, WithSchema(schema))
	if err != nil || got.Verdict != "reject" || res.Usage != (llm.Usage{InputTokens: 30, OutputTokens: 5}) {
		t.Fatalf("%v %+v %+v", err, got, res)
	}
	if len(req.Messages) != before {
		t.Error("the caller's messages were changed")
	}
	// Nor is spare capacity in the caller's slice written to.
	spare := make([]llm.Message, 1, 8)
	spare[0] = llm.UserText("Approve or reject?")
	req.Messages = spare
	if _, _, err := Generate[verdict](context.Background(), llmtest.NewScripted(text(`{"verdict":"maybe"}`), text(`{"verdict":"approve"}`)), req, WithSchema(schema)); err != nil {
		t.Fatal(err)
	}
	if spare[:2][1].Role != "" {
		t.Error("a repair wrote into the caller's slice")
	}
	if !strings.Contains(c.Requests()[0].System, `"enum":["approve","reject"]`) {
		t.Error("custom schema not sent")
	}
	if _, _, err := Generate[verdict](context.Background(), c, req, WithSchema(json.RawMessage(`{"type":`))); err == nil {
		t.Error("broken schema accepted")
	}
	// A reply valid for the schema but not for T.
	c = llmtest.NewScripted(text(`{"verdict":5}`))
	_, _, err = Generate[verdict](context.Background(), c, req, WithSchema(json.RawMessage(`{"type":"object"}`)), WithRepairs(0))
	var oe *OutputError
	if !errors.As(err, &oe) || !strings.Contains(oe.Reason, "expected types") {
		t.Errorf("type mismatch: %v", err)
	}
}

func TestHelpers(t *testing.T) {
	for in, want := range map[string]string{
		"```json\n{\"a\":1}\n```": `{"a":1}`, "```\n[1]```": "[1]", ` {"a":1} `: `{"a":1}`, "```": "",
	} {
		if got := stripFences(in); got != want {
			t.Errorf("stripFences(%q) = %q, want %q", in, got, want)
		}
	}
	for in, want := range map[string]string{
		`validating root: validating /properties/a: type: x has type "string", want "number"`: `at /properties/a: type: x has type "string", want "number"`,
		`validating root: required: missing properties: ["id"]`:                               `required: missing properties: ["id"]`,
		`something else`: `something else`,
	} {
		if got := cleanReason(in); got != want {
			t.Errorf("cleanReason(%q) = %q, want %q", in, got, want)
		}
	}
}
