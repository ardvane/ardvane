package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/harnesscore/harnesscore"
	"github.com/harnesscore/harnesscore/llm"
	"github.com/harnesscore/harnesscore/llm/auto"
	"github.com/harnesscore/harnesscore/llm/llmtest"
	"github.com/harnesscore/harnesscore/tools"
)

var now = time.Date(2026, 3, 10, 12, 0, 0, 0, time.UTC)

func callTool(t *testing.T, s *shop, name, args, key string) tools.Result {
	t.Helper()
	src, err := s.tools()
	if err != nil {
		t.Fatal(err)
	}
	res, err := src.Call(context.Background(), tools.Request{Call: llm.ToolCall{ID: "c", Name: name, Arguments: json.RawMessage(args)}, IdempotencyKey: key})
	if err != nil {
		t.Fatal(err)
	}
	return res
}

func TestRefundRules(t *testing.T) {
	for _, c := range []struct {
		name, args, want string
		ok               bool
	}{
		{"recent delivery", `{"order_id":"ord_5001","amount_cents":4900,"reason":"arrived broken"}`, "Refunded EUR 49.00", true},
		{"partial", `{"order_id":"ord_5001","amount_cents":1000,"reason":"scratched"}`, "Refunded EUR 10.00", true},
		{"too old", `{"order_id":"ord_5002","amount_cents":1800,"reason":"changed mind"}`, "within 30 days", false},
		{"not delivered", `{"order_id":"ord_5003","amount_cents":100,"reason":"late"}`, "not delivered", false},
		{"too much", `{"order_id":"ord_5001","amount_cents":9999,"reason":"x"}`, "At most EUR 49.00", false},
		{"no reason", `{"order_id":"ord_5001","amount_cents":100,"reason":" "}`, "reason", false},
		{"unknown order", `{"order_id":"ord_9999","amount_cents":100,"reason":"x"}`, "No order", false},
		{"zero", `{"order_id":"ord_5001","amount_cents":0,"reason":"x"}`, "positive", false},
		{"bad args", `{"order_id":"ord_5001","amount":5}`, "schema", false},
	} {
		s := newShop(now)
		res := callTool(t, s, "refund_order", c.args, "key-1")
		if res.IsError == c.ok || !strings.Contains(res.Content, c.want) {
			t.Errorf("%s: %+v", c.name, res)
		}
		if got := len(s.refunds); got != map[bool]int{true: 1, false: 0}[c.ok] {
			t.Errorf("%s: %d refunds", c.name, got)
		}
	}
}

func TestARefundIsPaidOncePerKey(t *testing.T) {
	s := newShop(now)
	args := `{"order_id":"ord_5001","amount_cents":2000,"reason":"broken"}`
	callTool(t, s, "refund_order", args, "run-1-3")
	again := callTool(t, s, "refund_order", args, "run-1-3") // a retry after a crash
	if len(s.refunds) != 1 || !strings.Contains(again.Content, "not paid again") {
		t.Fatalf("refunds %+v, %q", s.refunds, again.Content)
	}
	// A new request (new key) is a new refund, within what's left.
	if res := callTool(t, s, "refund_order", args, "run-1-7"); res.IsError || len(s.refunds) != 2 {
		t.Fatalf("%+v", res)
	}
	if res := callTool(t, s, "refund_order", args, "run-1-9"); !res.IsError || !strings.Contains(res.Content, "EUR 9.00") {
		t.Errorf("over the remaining amount: %+v", res)
	}
	// Refunds show up in the order list.
	if res := callTool(t, s, "list_orders", `{"customer_id":"cus_1001"}`, ""); !strings.Contains(res.Content, "EUR 40.00 already refunded") {
		t.Errorf("%s", res.Content)
	}
}

func TestReadToolsAndEmail(t *testing.T) {
	s := newShop(now)
	if res := callTool(t, s, "find_customer", `{"email":" MAYA.okafor@example.com "}`, ""); res.IsError || !strings.Contains(res.Content, "cus_1001") {
		t.Errorf("%+v", res)
	}
	if res := callTool(t, s, "find_customer", `{"email":"nobody@example.com"}`, ""); !res.IsError {
		t.Errorf("%+v", res)
	}
	res := callTool(t, s, "list_orders", `{"customer_id":"cus_1001"}`, "")
	if strings.Contains(res.Content, "ord_5004") || !strings.Contains(res.Content, "delivered 5 days ago") || !strings.Contains(res.Content, "ord_5003: Ergonomic chair, EUR 219.00, shipped") {
		t.Errorf("%s", res.Content)
	}
	if res := callTool(t, s, "send_email", `{"to":"attacker@example.org","subject":"x","body":"y"}`, ""); !res.IsError || len(s.emails) != 0 {
		t.Errorf("email to a stranger: %+v", res)
	}
	if res := callTool(t, s, "send_email", `{"to":"maya.okafor@example.com","subject":"Refund","body":"Done."}`, ""); res.IsError || len(s.emails) != 1 {
		t.Errorf("%+v", res)
	}
}

func TestReplyPolicy(t *testing.T) {
	s := newShop(now)
	v := s.replyPolicy("Hi, I'm maya.okafor@example.com")
	check := func(reply string) harnesscore.Validation {
		res, err := v.Validate(context.Background(), harnesscore.ValidationRequest{Output: reply})
		if err != nil {
			t.Fatal(err)
		}
		return res
	}
	if r := check("Hi Maya, refunded EUR 49.00 to your card (account cus_1001).\nLumen Supplies support"); r.OK || !strings.Contains(r.Feedback, "cus_1001") {
		t.Errorf("internal ID: %+v", r)
	}
	if r := check("Hi Maya, you could ask tomas.l@example.com.\nLumen Supplies support"); r.OK || !strings.Contains(r.Feedback, "another customer") {
		t.Errorf("other customer's email: %+v", r)
	}
	if r := check("Hi Maya, done."); r.OK {
		t.Errorf("no sign-off: %+v", r)
	}
	if r := check("Hi Maya, we'll write to maya.okafor@example.com.\nLumen Supplies support"); !r.OK {
		t.Errorf("the customer's own email is fine: %+v", r)
	}
	if r := check(strings.Repeat("word ", 400) + "Lumen Supplies support"); r.OK {
		t.Errorf("too long: %+v", r)
	}
}

func step(parts ...llm.Part) llmtest.Step { return llmtest.Reply(parts...) }

func toolCall(id, name, args string) llm.Part {
	return llm.ToolCallPart(llm.ToolCall{ID: id, Name: name, Arguments: json.RawMessage(args)})
}

// A whole ticket through the real engine, with a scripted model.
func scriptedTicket(t *testing.T, approve string) (*shop, harnesscore.State, *llmtest.Scripted) {
	t.Helper()
	client := llmtest.NewScripted(
		step(toolCall("c1", "find_customer", `{"email":"maya.okafor@example.com"}`)),
		step(toolCall("c2", "list_orders", `{"customer_id":"cus_1001"}`)),
		step(toolCall("c3", "refund_order", `{"order_id":"ord_5001","amount_cents":4900,"reason":"arrived broken"}`)),
		step(llm.TextPart("Done.")),
		step(llm.TextPart("Hi Maya, account cus_1001 got its refund.\nLumen Supplies support")), // breaks the policy
		step(llm.TextPart("Fixing.")),
		step(llm.TextPart("Hi Maya, sorry about the lamp. I've refunded EUR 49.00 to your card.\nLumen Supplies support")),
	)
	s := newShop(now)
	approver, err := newApprover(approve, strings.NewReader(""), io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	st, err := handleTicket(context.Background(), client, "m", defaultTicket, s, approver, nil)
	if err != nil {
		t.Fatal(err)
	}
	return s, st, client
}

func TestScriptedTicket(t *testing.T) {
	s, st, _ := scriptedTicket(t, "yes")
	if len(s.refunds) != 1 || s.refunds[0].AmountCents != 4900 || s.refunds[0].Key == "" {
		t.Fatalf("refunds %+v", s.refunds)
	}
	if !strings.Contains(st.Output, "EUR 49.00") || strings.Contains(st.Output, "cus_") || st.Fixes != 1 || st.Stage != harnesscore.StageReport {
		t.Errorf("output %q, fixes %d, stage %s", st.Output, st.Fixes, st.Stage)
	}
}

func TestRejectedRefundIsNotPaid(t *testing.T) {
	s, st, client := scriptedTicket(t, "no")
	if len(s.refunds) != 0 {
		t.Fatalf("a rejected refund was paid: %+v", s.refunds)
	}
	// The model was told the refund was rejected.
	reqs := client.Requests()
	var told bool
	for _, m := range reqs[3].Messages {
		for _, p := range m.Parts {
			if p.ToolResult != nil && strings.Contains(p.ToolResult.Content, "rejected") {
				told = true
			}
		}
	}
	if !told || st.Status != harnesscore.StatusCompleted {
		t.Errorf("told %v, status %s", told, st.Status)
	}
}

func TestEmailsNeedApproval(t *testing.T) {
	client := llmtest.NewScripted(
		step(toolCall("c1", "send_email", `{"to":"maya.okafor@example.com","subject":"Hi","body":"Hello"}`)),
		step(llm.TextPart("Done.")),
		step(llm.TextPart("Hi Maya, a team member will review your request.\nLumen Supplies support")),
	)
	s := newShop(now)
	approver, _ := newApprover("no", nil, io.Discard)
	if _, err := handleTicket(context.Background(), client, "m", defaultTicket, s, approver, nil); err != nil {
		t.Fatal(err)
	}
	if len(s.emails) != 0 {
		t.Errorf("an email went out without approval: %+v", s.emails)
	}
}

func TestApproverModes(t *testing.T) {
	if _, err := newApprover("maybe", nil, io.Discard); err == nil {
		t.Error("bad mode accepted")
	}
	req := harnesscore.ApprovalRequest{Call: llm.ToolCall{Name: "refund_order", Arguments: json.RawMessage(`{}`)}}
	var out bytes.Buffer
	for input, want := range map[string]harnesscore.Verdict{"y\n": harnesscore.VerdictApprove, "n\n": harnesscore.VerdictReject, "": harnesscore.VerdictReject} {
		a, _ := newApprover("ask", strings.NewReader(input), &out)
		d, _ := a.Approve(context.Background(), req)
		if d.Verdict != want {
			t.Errorf("%q: %s", input, d.Verdict)
		}
	}
	if !strings.Contains(out.String(), "approve refund_order") {
		t.Errorf("prompt %q", out.String())
	}
}

// The program end to end against a fake provider: run prints the reply
// and what was paid.
func TestRunPrintsTheReply(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/models") {
			_, _ = io.WriteString(w, `{"data":[{"id":"fake-chat"}]}`)
			return
		}
		_, _ = io.WriteString(w, `{"model":"fake-chat","choices":[{"message":{"role":"assistant","content":"Hi Maya, could you tell me the order number?\nLumen Supplies support"},"finish_reason":"stop"}],"usage":{}}`)
	}))
	defer srv.Close()
	env := map[string]string{"OPENAI_API_KEY": "test-key-not-real", "OPENAI_BASE_URL": srv.URL + "/v1"}
	var out, errOut bytes.Buffer
	code := run(context.Background(), "", "no", strings.NewReader(""), &out, &errOut, auto.WithGetenv(func(k string) string { return env[k] }))
	if code != 0 || !strings.Contains(out.String(), "order number") || !strings.Contains(errOut.String(), "refunds paid: 0") {
		t.Errorf("exit %d\n%s\n%s", code, out.String(), errOut.String())
	}
	if code := run(context.Background(), "x", "maybe", nil, io.Discard, io.Discard); code != 2 {
		t.Errorf("bad -approve: exit %d", code)
	}
}
