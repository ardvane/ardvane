package route

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/ardvane/ardvane/llm"
)

// A Check inspects a reply and returns why it isn't good enough, or nil to
// accept it. Checks look at what can be verified (the reply's shape, its
// tool calls, a test the host runs), never at the model's own confidence.
type Check func(ctx context.Context, req llm.Request, resp llm.Response) error

// Escalation describes a move to a stronger tier, for WithOnEscalate.
type Escalation struct {
	From, To string
	// Reason is the failed check or the error that ended From's attempt.
	Reason error
	// Usage and Model are from the reply that was set aside (empty when
	// From failed with an error).
	Usage llm.Usage
	Model string
}

// Cascade is an llm.Client that asks its tiers in order, cheapest first,
// and returns the first reply that passes its checks (ADR-0017). It is
// safe for concurrent use.
//
// Every reply goes through Basic, then the checks given with WithCheck. A
// reply that fails goes to the next tier with the same request. The last
// tier's reply is returned whatever the checks say: there is nothing
// stronger to ask. A tier that fails with an error FallsBack accepts moves
// on too; any other error is returned.
//
// Each call starts again at the cheapest tier. The reply's Usage is the sum
// over every tier asked, so budgets count the replies that were set aside;
// a host that prices Usage by the answering model (as the engine does)
// overstates the cost of escalated calls, never understates it.
//
// History is rewritten per tier as in Fallback, and Message.Origin names
// the tier that answered.
type Cascade struct {
	tiers      []Entry
	checks     []Check
	onEscalate func(Escalation)
}

var _ llm.Client = (*Cascade)(nil)

// CascadeOption configures a Cascade.
type CascadeOption func(*Cascade)

// WithCheck adds a check, run after Basic and any added before it.
func WithCheck(c Check) CascadeOption { return func(cs *Cascade) { cs.checks = append(cs.checks, c) } }

// WithOnEscalate calls fn each time a call moves to a stronger tier, for
// logging and metrics. It must not block.
func WithOnEscalate(fn func(Escalation)) CascadeOption {
	return func(cs *Cascade) { cs.onEscalate = fn }
}

// NewCascade returns a cascade over tiers, cheapest first. One tier is
// allowed (it is then just that model with Origin set).
func NewCascade(tiers []Entry, opts ...CascadeOption) (*Cascade, error) {
	t, err := checkEntries(tiers)
	if err != nil {
		return nil, err
	}
	c := &Cascade{tiers: t, checks: []Check{Basic}}
	for _, o := range opts {
		o(c)
	}
	return c, nil
}

// Chat asks each tier in turn until a reply passes the checks.
func (c *Cascade) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	var spent llm.Usage
	for i, t := range c.tiers {
		if err := ctx.Err(); err != nil {
			return llm.Response{}, err
		}
		last := i == len(c.tiers)-1
		r := req
		r.Model = t.Model
		r.Messages = historyFor(req.Messages, t.Name, c.tiers[0].Name)
		resp, err := t.Client.Chat(ctx, r)
		if err != nil {
			if last || ctx.Err() != nil || !FallsBack(err) {
				return llm.Response{}, err
			}
			c.escalate(Escalation{From: t.Name, To: c.tiers[i+1].Name, Reason: err})
			continue
		}
		spent = spent.Add(resp.Usage)
		if !last {
			if reason := c.check(ctx, req, resp); reason != nil {
				c.escalate(Escalation{From: t.Name, To: c.tiers[i+1].Name, Reason: reason, Usage: resp.Usage, Model: resp.Model})
				continue
			}
		}
		resp.Usage = spent
		resp.Message.Origin = t.Name
		return resp, nil
	}
	panic("unreachable: the last tier always returns")
}

func (c *Cascade) check(ctx context.Context, req llm.Request, resp llm.Response) error {
	for _, ch := range c.checks {
		if err := ch(ctx, req, resp); err != nil {
			return err
		}
	}
	return nil
}

func (c *Cascade) escalate(e Escalation) {
	if c.onEscalate != nil {
		c.onEscalate(e)
	}
}

// Basic rejects replies that are plainly not usable, whatever the task:
//   - cut off by the output limit, or refused;
//   - empty: no text and no tool calls;
//   - a tool call to a tool the request didn't offer, with arguments that
//     aren't a JSON object, or missing an argument the tool's schema lists
//     as required;
//   - with structured output requested (Request.Output), text that isn't a
//     JSON object.
func Basic(_ context.Context, req llm.Request, resp llm.Response) error {
	switch resp.StopReason {
	case llm.StopMaxTokens:
		return errors.New("the reply was cut off by the output limit")
	case llm.StopRefusal:
		return errors.New("the model refused")
	}
	calls := resp.Message.ToolCalls()
	text := strings.TrimSpace(resp.Message.Text())
	if text == "" && len(calls) == 0 {
		return errors.New("the reply is empty")
	}
	for _, call := range calls {
		i := slices.IndexFunc(req.Tools, func(t llm.Tool) bool { return t.Name == call.Name })
		if i < 0 {
			return fmt.Errorf("the reply calls %q, which is not one of the offered tools", call.Name)
		}
		if call.RawArguments != "" {
			return fmt.Errorf("the arguments to %q are not a JSON object", call.Name)
		}
		if missing := missingRequired(req.Tools[i].InputSchema, call.Arguments); missing != "" {
			return fmt.Errorf("the call to %q lacks the required argument %q", call.Name, missing)
		}
	}
	if req.Output != nil && len(calls) == 0 {
		var obj map[string]json.RawMessage
		if json.Unmarshal([]byte(text), &obj) != nil || obj == nil {
			return errors.New("structured output was requested but the reply is not a JSON object")
		}
	}
	return nil
}

// missingRequired returns the first name in schema's top-level "required"
// list that args lacks, or "".
func missingRequired(schema, args json.RawMessage) string {
	var s struct {
		Required []string `json:"required"`
	}
	if json.Unmarshal(schema, &s) != nil || len(s.Required) == 0 {
		return ""
	}
	var a map[string]json.RawMessage
	_ = json.Unmarshal(args, &a)
	for _, name := range s.Required {
		if _, ok := a[name]; !ok {
			return name
		}
	}
	return ""
}
