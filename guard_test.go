package ardvane_test

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/ardvane/ardvane"
	"github.com/ardvane/ardvane/guard"
	"github.com/ardvane/ardvane/llm/llmtest"
	"github.com/ardvane/ardvane/store/memstore"
)

// A denied call never runs and never reaches the approver; the model is told
// it is a rule, and the decision is saved and reported as the guard's.
func TestGuardDenyRule(t *testing.T) {
	p := newPayTools(t, false)
	a := &countingApprover{verdict: ardvane.VerdictApprove}
	rec := &recorder{}
	policy := guard.Policy{Rules: []guard.Rule{{Tool: "pay", Args: map[string]string{"to": "*@attacker.test"}, Action: guard.Deny, Reason: "payments go to known suppliers only"}}}
	client := llmtest.NewScripted(llmtest.Reply(call("c1", "pay", `{"to":"x@attacker.test"}`), call("c2", "pay", `{"to":"bills@supplier.test"}`)), text("Paid the supplier only."))
	st, err := newEngine(t, client, memstore.New(), ardvane.WithApprover(a), ardvane.WithGuard(policy), ardvane.WithEvents(rec)).
		Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x", Tools: p.src})
	if err != nil {
		t.Fatal(err)
	}
	if n := len(p.runs("pay")); n != 1 || a.asked.Load() != 0 {
		t.Errorf("pay ran %d times (want the supplier's only), approver asked %d", n, a.asked.Load())
	}
	d := st.Approvals["c1"]
	if d.Verdict != ardvane.VerdictReject || !d.Policy || d.By != "guard: rule 0" || d.Reason != "payments go to known suppliers only" || d.DecidedAt.IsZero() {
		t.Errorf("decision %+v", d)
	}
	if _, ok := st.Approvals["c2"]; ok {
		t.Error("an allowed call got a decision")
	}
	r := st.Messages[2].Parts[0].ToolResult
	for _, want := range []string{"pay was not run", "isn't allowed here", "a rule, not an error", "another way", "Reason: payments go to known suppliers only"} {
		if !r.IsError || !strings.Contains(r.Content, want) {
			t.Errorf("result lacks %q: %+v", want, r)
		}
	}
	if got := strings.Join(rec.types(), ","); got != "run_started,llm_call,approval_decided,tool_call,llm_call,run_completed" {
		t.Errorf("events = %s", got)
	}
}

// An ask rule sends a call the default would run to the approver, with the
// rule's reason; an allow rule runs a call the default would ask about.
func TestGuardAskAndAllowRules(t *testing.T) {
	p := newPayTools(t, false)
	a := &countingApprover{verdict: ardvane.VerdictApprove}
	policy := guard.Policy{Rules: []guard.Rule{
		{Tool: "look", Action: guard.Ask, Reason: "lookups are audited"},
		{Tool: "refund", Args: map[string]string{"order": "7"}, Action: guard.Allow},
	}}
	client := llmtest.NewScripted(llmtest.Reply(call("c1", "look", `{}`)), llmtest.Reply(call("c2", "refund", `{"order":7}`)), text("Done."))
	_, err := newEngine(t, client, memstore.New(), ardvane.WithApprover(a), ardvane.WithGuard(policy)).
		Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x", Tools: p.src})
	if err != nil {
		t.Fatal(err)
	}
	if a.asked.Load() != 1 || a.lastReq.Call.Name != "look" || a.lastReq.Reason != "lookups are audited" {
		t.Errorf("asked %d, last request %+v", a.asked.Load(), a.lastReq)
	}
	if len(p.runs("look")) != 1 || len(p.runs("refund")) != 1 {
		t.Errorf("look %d, refund %d", len(p.runs("look")), len(p.runs("refund")))
	}
}

// Without rules nothing changes: destructive calls still need approval.
func TestNoGuardKeepsTheRiskDefault(t *testing.T) {
	p := newPayTools(t, false)
	client := llmtest.NewScripted(llmtest.Reply(call("c1", "refund", `{}`)), text("x"))
	st, _ := newEngine(t, client, memstore.New(), ardvane.WithGuard(guard.Policy{})).
		Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x", Tools: p.src})
	if st.Error == nil || st.Error.Kind != ardvane.FailNoApprover {
		t.Errorf("error %+v", st.Error)
	}
}

// A hook can deny what the rules allow; a hook that fails stops the run.
func TestGuardHooks(t *testing.T) {
	p := newPayTools(t, false)
	noPayAfterHours := guard.Hook{Name: "after-hours", Check: func(_ context.Context, c guard.Call) (guard.Action, string, error) {
		if c.Name == "pay" {
			return guard.Deny, "no payments after hours", nil
		}
		return guard.Allow, "", nil
	}}
	client := llmtest.NewScripted(llmtest.Reply(call("c1", "pay", `{}`), call("c2", "look", `{}`)), text("OK."))
	st, err := newEngine(t, client, memstore.New(), ardvane.WithGuard(guard.Policy{Rules: []guard.Rule{{Tool: "*", Action: guard.Allow}}}), ardvane.WithGuardHook(noPayAfterHours)).
		Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x", Tools: p.src})
	if err != nil {
		t.Fatal(err)
	}
	if len(p.runs("pay")) != 0 || len(p.runs("look")) != 1 || st.Approvals["c1"].By != "guard: after-hours" || !st.Approvals["c1"].Policy {
		t.Errorf("pay %d look %d decision %+v", len(p.runs("pay")), len(p.runs("look")), st.Approvals["c1"])
	}

	broken := guard.Hook{Name: "broken", Check: func(context.Context, guard.Call) (guard.Action, string, error) {
		return guard.Allow, "", errors.New("policy store down")
	}}
	client2 := llmtest.NewScripted(llmtest.Reply(call("c1", "look", `{}`)), text("x"))
	st2, _ := newEngine(t, client2, memstore.New(), ardvane.WithGuardHook(broken)).
		Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x", Tools: p.src})
	if st2.Error == nil || st2.Error.Kind != ardvane.FailGuard || !strings.Contains(st2.Error.Message, "policy store down") || len(p.runs("look")) != 1 {
		t.Errorf("error %+v, look runs %d (want the earlier one only)", st2.Error, len(p.runs("look")))
	}
}

// Calls to tools that weren't offered aren't judged here; they fail when run.
func TestGuardSkipsToolsThatWerentOffered(t *testing.T) {
	p := newPayTools(t, false)
	deny := guard.Policy{Rules: []guard.Rule{{Action: guard.Deny}}}
	client := llmtest.NewScripted(llmtest.Reply(call("c1", "nonexistent", `{}`)), text("x"))
	st, err := newEngine(t, client, memstore.New(), ardvane.WithGuard(deny)).
		Run(context.Background(), ardvane.RunSpec{Model: "m", Input: "x", Tools: p.src})
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := st.Approvals["c1"]; ok {
		t.Errorf("unoffered tool got a decision: %+v", st.Approvals)
	}
}

func TestGuardOptionsAreValidated(t *testing.T) {
	client := llmtest.NewScripted()
	if _, err := ardvane.New(client, memstore.New(), ardvane.WithGuard(guard.Policy{Rules: []guard.Rule{{Tool: "x", Action: "block"}}})); err == nil || !strings.Contains(err.Error(), "WithGuard") {
		t.Errorf("bad rule: %v", err)
	}
	if _, err := ardvane.New(client, memstore.New(), ardvane.WithGuardHook(guard.Hook{Name: "h"})); err == nil {
		t.Error("hook without Check accepted")
	}
	if _, err := ardvane.New(client, memstore.New(), ardvane.WithGuardHook(guard.Hook{Check: func(context.Context, guard.Call) (guard.Action, string, error) { return guard.Allow, "", nil }})); err == nil {
		t.Error("hook without a name accepted")
	}
}
