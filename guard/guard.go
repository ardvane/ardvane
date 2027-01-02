// Package guard decides whether a tool call may run, must be approved
// first, or is refused: permission rules matched on the tool's name, its
// arguments and its risk, plus hooks that can only make a decision
// stricter (ADR-0020).
//
// The engine asks the guard before every tool call. Of all the rules that
// match a call, the strictest wins: deny beats ask, ask beats allow. A call
// no rule matches gets the engine's default for its risk (approval for
// destructive tools, unless WithApprovalFor says otherwise). Hooks run after
// the rules and may turn allow into ask or deny, or ask into deny, never the
// other way.
package guard

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/ardvane/ardvane/tools"
)

// Action is what happens to a call.
type Action string

const (
	// Allow runs the call without asking.
	Allow Action = "allow"
	// Ask runs the call only if the engine's Approver approves it.
	Ask Action = "ask"
	// Deny refuses the call; the model is told it isn't allowed.
	Deny Action = "deny"
)

// rank orders actions from least to most strict; unknown actions count as
// Deny, so a typo never loosens a rule.
func (a Action) rank() int {
	switch a {
	case Allow:
		return 0
	case Ask:
		return 1
	}
	return 2
}

// normalized returns a itself if it is a known action, else Deny.
func (a Action) normalized() Action {
	switch a {
	case Allow, Ask:
		return a
	}
	return Deny
}

// Stricter returns the stricter of a and b. An unknown action counts as,
// and comes back as, Deny.
func Stricter(a, b Action) Action {
	a, b = a.normalized(), b.normalized()
	if b.rank() > a.rank() {
		return b
	}
	return a
}

// Rule matches calls and says what to do with them. Empty fields match
// anything; a rule with no fields set matches every call.
type Rule struct {
	// Tool is the tool name, or a glob over it: "*" matches any run of
	// characters (slashes included) and "?" any one character, as in
	// "mcp_github_*".
	Tool string `json:"tool,omitempty"`
	// Args maps argument names to globs over the argument's value. A
	// string value is matched as it is, case-insensitively; a number or
	// boolean as its JSON text; an object, array or null never matches. An
	// argument the call lacks doesn't match. A pattern starting with "!"
	// matches values that don't fit the rest of it, for exceptions such as
	// {"to": "!*@example.test"}: a deny rule for every other address.
	Args map[string]string `json:"args,omitempty"`
	// Risk is the tool's effective risk (read, write or destructive).
	Risk tools.Risk `json:"risk,omitempty"`
	// Action is what to do with a matching call.
	Action Action `json:"action"`
	// Reason is shown to the model when the call is denied, and to the
	// approver when it is asked.
	Reason string `json:"reason,omitempty"`
}

// Call is what the guard decides about.
type Call struct {
	Name string
	// Args is the model's argument object (untrusted model output).
	Args json.RawMessage
	// Risk is the tool's effective risk.
	Risk tools.Risk
}

// Decision is the guard's answer for one call.
type Decision struct {
	Action Action
	// Reason explains the decision: the matching rule's Reason, or a
	// hook's.
	Reason string
	// By names what decided: "rule 2", a hook's name, or "default".
	By string
}

// Hook inspects a call after the rules and may make the decision stricter.
// It returns the action it wants (Allow to leave the decision as it is)
// and a reason. An error fails the run: a guard that can't decide never
// lets a call through.
type Hook struct {
	Name  string
	Check func(ctx context.Context, c Call) (Action, string, error)
}

// Policy is an ordered list of rules. The zero Policy has no rules, so every
// call gets the default for its risk.
type Policy struct {
	Rules []Rule `json:"rules"`
}

// Validate checks every rule: a known action and risk, and args only with
// a tool (so an argument name is never matched against the wrong tool's
// arguments by accident).
func (p Policy) Validate() error {
	var errs []error
	for i, r := range p.Rules {
		switch r.Action {
		case Allow, Ask, Deny:
		default:
			errs = append(errs, fmt.Errorf("rule %d: action %q must be allow, ask or deny", i, r.Action))
		}
		if len(r.Args) > 0 && r.Tool == "" {
			errs = append(errs, fmt.Errorf("rule %d: argument patterns need a tool", i))
		}
		switch r.Risk {
		case "", tools.RiskRead, tools.RiskWrite, tools.RiskDestructive:
		default:
			errs = append(errs, fmt.Errorf("rule %d: risk %q must be read, write or destructive", i, r.Risk))
		}
	}
	return errors.Join(errs...)
}

// Decide returns the decision for c: the strictest matching rule, or
// fallback (the engine's default for the risk) when none matches, then
// made stricter by the hooks.
func (p Policy) Decide(ctx context.Context, c Call, fallback Action, hooks []Hook) (Decision, error) {
	d := Decision{Action: fallback.normalized(), By: "default"}
	matched := false
	for i, r := range p.Rules {
		if !r.matches(c) {
			continue
		}
		if !matched || r.Action.rank() > d.Action.rank() {
			d = Decision{Action: r.Action.normalized(), Reason: r.Reason, By: fmt.Sprintf("rule %d", i)}
		}
		matched = true
	}
	for _, h := range hooks {
		a, reason, err := h.Check(ctx, c)
		if err != nil {
			return Decision{}, fmt.Errorf("guard hook %s: %w", h.Name, err)
		}
		if a.rank() > d.Action.rank() {
			d = Decision{Action: a.normalized(), Reason: reason, By: h.Name}
		}
	}
	return d, nil
}

func (r Rule) matches(c Call) bool {
	if r.Tool != "" {
		if !glob(r.Tool, c.Name) {
			return false
		}
	}
	if r.Risk != "" && r.Risk != c.Risk {
		return false
	}
	if len(r.Args) == 0 {
		return true
	}
	var args map[string]json.RawMessage
	if json.Unmarshal(c.Args, &args) != nil {
		return false
	}
	for name, pattern := range r.Args {
		v, ok := args[name]
		if !ok {
			return false
		}
		text, ok := scalar(v)
		if !ok {
			return false
		}
		pattern, negated := strings.CutPrefix(pattern, "!")
		if glob(strings.ToLower(pattern), strings.ToLower(text)) == negated {
			return false
		}
	}
	return true
}

// scalar returns a JSON string's value, or a number's or boolean's JSON
// text; objects, arrays and null don't match patterns.
func scalar(v json.RawMessage) (string, bool) {
	if strings.TrimSpace(string(v)) == "null" {
		return "", false // decodes into a string without an error
	}
	var s string
	if json.Unmarshal(v, &s) == nil {
		return s, true
	}
	var x any
	if json.Unmarshal(v, &x) != nil {
		return "", false
	}
	switch x.(type) {
	case float64, bool:
		return strings.TrimSpace(string(v)), true
	}
	return "", false
}

// glob reports whether s matches pattern, where "*" matches any run of
// characters (none included) and "?" exactly one. There is no escaping:
// "*" and "?" are always wildcards.
func glob(pattern, s string) bool {
	p, t := []rune(pattern), []rune(s)
	// Classic two-pointer match with backtracking to the last star.
	pi, ti, star, mark := 0, 0, -1, 0
	for ti < len(t) {
		switch {
		case pi < len(p) && (p[pi] == '?' || p[pi] == t[ti]):
			pi++
			ti++
		case pi < len(p) && p[pi] == '*':
			star, mark = pi, ti
			pi++
		case star >= 0:
			pi = star + 1
			mark++
			ti = mark
		default:
			return false
		}
	}
	for pi < len(p) && p[pi] == '*' {
		pi++
	}
	return pi == len(p)
}
