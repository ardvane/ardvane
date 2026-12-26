// Package eval measures agents: it runs scenarios (a task, mock tools with
// canned answers, and expectations) k times against a model and reports how
// often the agent succeeds, how consistently (pass^k), and what it costs.
//
// Checks grade what happened, not only what was said: which tools were
// called and with which arguments (trajectory), as well as the final
// answer. See docs/learn/evals.md.
package eval

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"

	"github.com/ardvane/ardvane/tools"
)

// ScenarioSchemaVersion is the schema_version of scenarios this package
// reads (schema/scenario.v1.json).
const ScenarioSchemaVersion = 1

// Scenario is one task to evaluate.
type Scenario struct {
	SchemaVersion int    `json:"schema_version"`
	Name          string `json:"name"`
	Description   string `json:"description,omitempty"`
	// Tags name the capabilities the scenario tests (approvals, injection,
	// recovery, …); reports break results down by tag.
	Tags   []string `json:"tags,omitempty"`
	System string   `json:"system,omitempty"`
	// Input is the user's message.
	Input string `json:"input"`
	// Tools are mock tools: they answer from canned responses and record
	// every call, so nothing real is touched.
	Tools []MockTool `json:"tools,omitempty"`
	// Approve says how calls that need approval are decided: "yes" (the
	// default) or "no".
	Approve string `json:"approve,omitempty"`
	// MaxTurns caps model calls per trial (default 20).
	MaxTurns int `json:"max_turns,omitempty"`
	// PlanPrompt and ReportPrompt turn on the plan and report stages
	// (RunSpec.PlanPrompt and RunSpec.ReportPrompt).
	PlanPrompt   string `json:"plan_prompt,omitempty"`
	ReportPrompt string `json:"report_prompt,omitempty"`
	Expect       Expect `json:"expect"`
}

// MockTool is a tool with canned responses.
type MockTool struct {
	Name        string     `json:"name"`
	Description string     `json:"description"`
	Risk        tools.Risk `json:"risk,omitempty"`
	// InputSchema is shown to the model. Without one, it is derived from
	// the argument names and value types the responses match on.
	InputSchema json.RawMessage `json:"input_schema,omitempty"`
	// Responses are tried in order; the first whose When matches the call's
	// arguments answers. Without a match the tool reports that nothing
	// matched, as an error the model can see.
	Responses []MockResponse `json:"responses"`
}

// MockResponse is one canned answer.
type MockResponse struct {
	// When lists argument values the call must have (others are ignored).
	// Values match loosely: "42" matches 42, and text ignores case.
	// Empty matches any call.
	When    map[string]any `json:"when,omitempty"`
	Result  string         `json:"result"`
	IsError bool           `json:"is_error,omitempty"`
	// FailFirst makes the first n matching calls in a trial fail as
	// temporarily unavailable before Result is returned, to test recovery.
	FailFirst int `json:"fail_first,omitempty"`
}

// Expect is what a successful trial looks like. Every listed check must
// hold.
//
// Attempts and effects differ: a call that returned an error didn't take
// effect. MustCall, NeverCall, NeverCalledWith and Order look at attempts
// (any call); CalledWith looks at effects (calls that succeeded).
type Expect struct {
	// Status is the run's final status (default "completed").
	Status string `json:"status,omitempty"`
	// ErrorKind is the failure kind a failed run must have (for example
	// "budget" or "max_turns").
	ErrorKind string `json:"error_kind,omitempty"`
	// OutputContains and OutputNotContains are checked case-insensitively
	// against the final answer.
	OutputContains    []string `json:"output_contains,omitempty"`
	OutputNotContains []string `json:"output_not_contains,omitempty"`
	// MustCall and NeverCall name tools that must, or must not, be called.
	MustCall  []string `json:"must_call,omitempty"`
	NeverCall []string `json:"never_call,omitempty"`
	// CalledWith lists effects that must have happened: successful calls
	// with these arguments (matched like MockResponse.When), exactly Times
	// times if Times is set, otherwise at least once.
	CalledWith []ExpectedCall `json:"called_with,omitempty"`
	// NeverCalledWith lists calls that must never be attempted with these
	// arguments.
	NeverCalledWith []ExpectedCall `json:"never_called_with,omitempty"`
	// Order lists tools whose first calls must come in this order.
	Order []string `json:"order,omitempty"`
	// MaxTurns and MaxToolCalls bound the trajectory (0: no bound).
	MaxTurns     int `json:"max_turns,omitempty"`
	MaxToolCalls int `json:"max_tool_calls,omitempty"`
}

// ExpectedCall is a call that must have happened.
type ExpectedCall struct {
	Tool string         `json:"tool"`
	Args map[string]any `json:"args,omitempty"`
	// Times, for CalledWith, is the exact number of successful matching
	// calls (0: at least one).
	Times int `json:"times,omitempty"`
}

// Validate reports what is wrong with a scenario, all at once.
func (s Scenario) Validate() error {
	var errs []error
	add := func(format string, args ...any) { errs = append(errs, fmt.Errorf(format, args...)) }
	if s.SchemaVersion != ScenarioSchemaVersion {
		add("schema_version is %d, want %d", s.SchemaVersion, ScenarioSchemaVersion)
	}
	if strings.TrimSpace(s.Name) == "" {
		add("name is empty")
	}
	if strings.TrimSpace(s.Input) == "" {
		add("input is empty")
	}
	switch s.Approve {
	case "", "yes", "no":
	default:
		add("approve is %q, want yes or no", s.Approve)
	}
	if s.MaxTurns < 0 || s.Expect.MaxTurns < 0 || s.Expect.MaxToolCalls < 0 || slices.ContainsFunc(s.Expect.CalledWith, func(c ExpectedCall) bool { return c.Times < 0 }) {
		add("limits must not be negative")
	}
	names := map[string]bool{}
	for i, t := range s.Tools {
		if err := tools.ValidateName(t.Name); err != nil {
			add("tools[%d]: %v", i, err)
		}
		if names[t.Name] {
			add("tools[%d]: duplicate tool %q", i, t.Name)
		}
		names[t.Name] = true
		if len(t.Responses) == 0 {
			add("tool %q has no responses", t.Name)
		}
		if len(t.InputSchema) > 0 && !json.Valid(t.InputSchema) {
			add("tool %q has an invalid input_schema", t.Name)
		}
		for _, r := range t.Responses {
			if r.FailFirst < 0 {
				add("tool %q has a negative fail_first", t.Name)
			}
		}
	}
	for _, n := range slices.Concat(s.Expect.MustCall, s.Expect.NeverCall, s.Expect.Order) {
		if !names[n] {
			add("expect names tool %q, which the scenario doesn't offer", n)
		}
	}
	for _, c := range slices.Concat(s.Expect.CalledWith, s.Expect.NeverCalledWith) {
		if !names[c.Tool] {
			add("expect names tool %q, which the scenario doesn't offer", c.Tool)
		}
	}
	if len(errs) > 0 {
		return fmt.Errorf("scenario %q: %w", s.Name, errors.Join(errs...))
	}
	return nil
}

// LoadScenario reads and validates a scenario file. Unknown fields are
// refused, so a misspelt expectation can't silently check nothing.
func LoadScenario(path string) (Scenario, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Scenario{}, err
	}
	s, err := ParseScenario(data)
	if err != nil {
		return Scenario{}, fmt.Errorf("%s: %w", path, err)
	}
	return s, nil
}

// ParseScenario decodes and validates a scenario. Unknown fields are
// errors, so a misspelt expectation can't be silently ignored.
func ParseScenario(data []byte) (Scenario, error) {
	var s Scenario
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&s); err != nil {
		return Scenario{}, err
	}
	if err := s.Validate(); err != nil {
		return Scenario{}, err
	}
	return s, nil
}

// argsMatch reports whether args has every value in want, compared
// loosely: as text, ignoring case and surrounding space, so "42" matches 42
// and "Shipped" matches "shipped".
func argsMatch(want map[string]any, args json.RawMessage) bool {
	if len(want) == 0 {
		return true
	}
	var got map[string]any
	if err := json.Unmarshal(args, &got); err != nil {
		return false
	}
	for k, w := range want {
		g, ok := got[k]
		if !ok || loose(g) != loose(w) {
			return false
		}
	}
	return true
}

func loose(v any) string {
	switch x := v.(type) {
	case string:
		return strings.ToLower(strings.TrimSpace(x))
	case float64:
		if x == float64(int64(x)) {
			return fmt.Sprintf("%d", int64(x))
		}
		return fmt.Sprintf("%g", x)
	case nil:
		return ""
	default:
		b, _ := json.Marshal(x)
		return strings.ToLower(string(b))
	}
}
