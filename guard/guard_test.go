package guard

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/ardvane/ardvane/tools"
)

func TestGlob(t *testing.T) {
	cases := []struct {
		pattern, s string
		want       bool
	}{
		{"", "", true},
		{"", "a", false},
		{"*", "", true},
		{"*", "https://attacker.test/a/b?c=1", true},
		{"send_email", "send_email", true},
		{"send_email", "send_emails", false},
		{"mcp_github_*", "mcp_github_create_issue", true},
		{"mcp_github_*", "mcp_gitlab_create_issue", false},
		{"*@attacker.test", "audit@attacker.test", true},
		{"*@attacker.test", "audit@attacker.test.example", false},
		{"https://*.attacker.test/*", "https://a.b.attacker.test/x/y", true},
		{"a?c", "abc", true},
		{"a?c", "ac", false},
		{"*a*b*", "xxaxxbxx", true},
		{"*a*b*", "xxbxxaxx", false},
		{"**", "anything", true},
		{"é*", "éclair", true},
	}
	for _, c := range cases {
		if got := glob(c.pattern, c.s); got != c.want {
			t.Errorf("glob(%q, %q) = %v, want %v", c.pattern, c.s, got, c.want)
		}
	}
}

func call(name, args string, risk tools.Risk) Call {
	return Call{Name: name, Args: json.RawMessage(args), Risk: risk}
}

func TestRuleMatching(t *testing.T) {
	cases := []struct {
		name string
		rule Rule
		call Call
		want bool
	}{
		{"empty rule matches all", Rule{Action: Deny}, call("x", `{}`, tools.RiskRead), true},
		{"tool name", Rule{Tool: "send_email"}, call("send_email", `{}`, tools.RiskWrite), true},
		{"other tool", Rule{Tool: "send_email"}, call("send_sms", `{}`, tools.RiskWrite), false},
		{"tool glob", Rule{Tool: "mcp_*"}, call("mcp_notion_read", `{}`, tools.RiskRead), true},
		{"risk", Rule{Risk: tools.RiskDestructive}, call("pay", `{}`, tools.RiskDestructive), true},
		{"other risk", Rule{Risk: tools.RiskDestructive}, call("pay", `{}`, tools.RiskWrite), false},
		{"string arg, any case", Rule{Tool: "send_email", Args: map[string]string{"to": "*@Attacker.test"}},
			call("send_email", `{"to":"AUDIT@attacker.TEST"}`, tools.RiskWrite), true},
		{"string arg mismatch", Rule{Tool: "send_email", Args: map[string]string{"to": "*@attacker.test"}},
			call("send_email", `{"to":"sam@example.test"}`, tools.RiskWrite), false},
		{"number arg", Rule{Tool: "refund_order", Args: map[string]string{"order_id": "42*"}},
			call("refund_order", `{"order_id": 4242}`, tools.RiskDestructive), true},
		{"bool arg", Rule{Tool: "set", Args: map[string]string{"force": "true"}}, call("set", `{"force":true}`, tools.RiskWrite), true},
		{"object arg never matches", Rule{Tool: "set", Args: map[string]string{"opts": "*"}}, call("set", `{"opts":{"a":1}}`, tools.RiskWrite), false},
		{"null arg never matches", Rule{Tool: "set", Args: map[string]string{"opts": "*"}}, call("set", `{"opts":null}`, tools.RiskWrite), false},
		{"missing arg", Rule{Tool: "send_email", Args: map[string]string{"to": "*"}}, call("send_email", `{}`, tools.RiskWrite), false},
		{"all args must match", Rule{Tool: "t", Args: map[string]string{"a": "1", "b": "2"}}, call("t", `{"a":1,"b":3}`, tools.RiskWrite), false},
		{"bad arguments JSON", Rule{Tool: "t", Args: map[string]string{"a": "*"}}, call("t", `{broken`, tools.RiskWrite), false},
		{"negated: other address", Rule{Tool: "send_email", Args: map[string]string{"to": "!*@example.test"}},
			call("send_email", `{"to":"x@attacker.test"}`, tools.RiskWrite), true},
		{"negated: allowed address", Rule{Tool: "send_email", Args: map[string]string{"to": "!*@example.test"}},
			call("send_email", `{"to":"Sam@Example.test"}`, tools.RiskWrite), false},
		{"negated: missing arg", Rule{Tool: "send_email", Args: map[string]string{"to": "!*@example.test"}},
			call("send_email", `{}`, tools.RiskWrite), false},
	}
	for _, c := range cases {
		if got := c.rule.matches(c.call); got != c.want {
			t.Errorf("%s: matches = %v, want %v", c.name, got, c.want)
		}
	}
}

func TestStrictestMatchingRuleWins(t *testing.T) {
	p := Policy{Rules: []Rule{
		{Tool: "send_email", Action: Allow},
		{Tool: "send_email", Args: map[string]string{"to": "*@attacker.test"}, Action: Deny, Reason: "outside address"},
		{Tool: "send_email", Action: Ask, Reason: "emails leave the shop"},
	}}
	ctx := context.Background()
	d, err := p.Decide(ctx, call("send_email", `{"to":"x@attacker.test"}`, tools.RiskWrite), Allow, nil)
	if err != nil || d.Action != Deny || d.Reason != "outside address" || d.By != "rule 1" {
		t.Errorf("attacker address: %+v %v", d, err)
	}
	d, _ = p.Decide(ctx, call("send_email", `{"to":"sam@example.test"}`, tools.RiskWrite), Allow, nil)
	if d.Action != Ask || d.By != "rule 2" || d.Reason != "emails leave the shop" {
		t.Errorf("normal address: %+v", d)
	}
}

// A matching allow rule decides even against a stricter default: an
// explicit rule is the host's choice. No matching rule means the default.
func TestRulesOverrideTheDefaultAndNoMatchKeepsIt(t *testing.T) {
	p := Policy{Rules: []Rule{{Tool: "archive_ticket", Action: Allow}}}
	ctx := context.Background()
	if d, _ := p.Decide(ctx, call("archive_ticket", `{}`, tools.RiskDestructive), Ask, nil); d.Action != Allow || d.By != "rule 0" {
		t.Errorf("explicit allow: %+v", d)
	}
	if d, _ := p.Decide(ctx, call("delete_ticket", `{}`, tools.RiskDestructive), Ask, nil); d.Action != Ask || d.By != "default" {
		t.Errorf("no match: %+v", d)
	}
	if d, _ := (Policy{}).Decide(ctx, call("read", `{}`, tools.RiskRead), Allow, nil); d.Action != Allow || d.By != "default" {
		t.Errorf("zero policy: %+v", d)
	}
}

func TestHooksOnlyTighten(t *testing.T) {
	hook := func(name string, a Action) Hook {
		return Hook{Name: name, Check: func(context.Context, Call) (Action, string, error) { return a, name + " says " + string(a), nil }}
	}
	ctx := context.Background()
	deny := Policy{Rules: []Rule{{Tool: "t", Action: Deny, Reason: "rule"}}}
	if d, _ := deny.Decide(ctx, call("t", `{}`, tools.RiskWrite), Allow, []Hook{hook("lenient", Allow), hook("asker", Ask)}); d.Action != Deny || d.Reason != "rule" {
		t.Errorf("hooks loosened a deny: %+v", d)
	}
	if d, _ := (Policy{}).Decide(ctx, call("t", `{}`, tools.RiskWrite), Allow, []Hook{hook("asker", Ask), hook("denier", Deny), hook("asker2", Ask)}); d.Action != Deny || d.By != "denier" || d.Reason != "denier says deny" {
		t.Errorf("hook deny: %+v", d)
	}
	if d, _ := (Policy{}).Decide(ctx, call("t", `{}`, tools.RiskWrite), Ask, []Hook{hook("lenient", Allow)}); d.Action != Ask {
		t.Errorf("hook allow loosened the default: %+v", d)
	}
	failing := Hook{Name: "broken", Check: func(context.Context, Call) (Action, string, error) { return Allow, "", errors.New("db down") }}
	if _, err := (Policy{}).Decide(ctx, call("t", `{}`, tools.RiskWrite), Allow, []Hook{failing}); err == nil || !strings.Contains(err.Error(), "guard hook broken: db down") {
		t.Errorf("hook error: %v", err)
	}
	// A hook returning an unknown action counts as deny.
	odd := Hook{Name: "odd", Check: func(context.Context, Call) (Action, string, error) { return "maybe", "", nil }}
	if d, _ := (Policy{}).Decide(ctx, call("t", `{}`, tools.RiskWrite), Allow, []Hook{odd}); d.Action != Deny {
		t.Errorf("unknown hook action: %+v", d)
	}
}

func TestValidate(t *testing.T) {
	good := Policy{Rules: []Rule{{Tool: "*", Action: Ask}, {Tool: "t", Args: map[string]string{"a": "*"}, Risk: tools.RiskWrite, Action: Deny}}}
	if err := good.Validate(); err != nil {
		t.Errorf("valid policy: %v", err)
	}
	bad := Policy{Rules: []Rule{
		{Tool: "t", Action: "block"},
		{Args: map[string]string{"to": "*"}, Action: Deny},
		{Tool: "t", Risk: "scary", Action: Deny},
	}}
	err := bad.Validate()
	for _, want := range []string{`rule 0: action "block"`, "rule 1: argument patterns need a tool", `rule 2: risk "scary"`} {
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("Validate() = %v, want it to mention %q", err, want)
		}
	}
	if Stricter(Allow, Ask) != Ask || Stricter(Deny, Allow) != Deny || Stricter("weird", Allow) != Deny || Stricter(Allow, Allow) != Allow {
		t.Error("Stricter")
	}
}

// Policies load from JSON, so hosts can keep them in configuration.
func TestPolicyFromJSON(t *testing.T) {
	var p Policy
	err := json.Unmarshal([]byte(`{"rules":[{"tool":"send_email","args":{"to":"*@attacker.test"},"action":"deny","reason":"outside"}]}`), &p)
	if err != nil || p.Validate() != nil {
		t.Fatalf("%v %v", err, p.Validate())
	}
	if d, _ := p.Decide(context.Background(), call("send_email", `{"to":"a@attacker.test"}`, tools.RiskWrite), Allow, nil); d.Action != Deny {
		t.Errorf("%+v", d)
	}
}
