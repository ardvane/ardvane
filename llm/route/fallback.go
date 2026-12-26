// Package route puts several models behind one llm.Client: a fallback
// chain that moves to the next model when one fails (ADR-0016).
package route

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/ardvane/ardvane/llm"
)

// Entry is one model in a chain.
type Entry struct {
	// Name identifies the entry in Message.Origin and in Switch. It
	// defaults to Model and must be unique in the chain.
	Name   string
	Client llm.Client
	Model  string
}

// Switch describes a move from one entry to the next, for WithOnSwitch.
type Switch struct {
	From, To string
	// Err is why From was left.
	Err error
}

// DefaultCooldown is how long a failed entry is passed over before it is
// tried first again (unless the provider asked for longer).
const DefaultCooldown = time.Minute

// Fallback is an llm.Client that tries its entries in order and returns
// the first reply. It is safe for concurrent use.
//
// An entry that fails with an error another model might not have (see
// FallsBack) is passed over for a cooldown, so later calls go straight to
// the next entry instead of failing first each time. Entries cooling down
// are still tried, last, rather than not at all.
//
// Each reply's Message.Origin is set to the entry that wrote it. Before a
// request goes to an entry, assistant messages another entry wrote lose
// their provider state (llm.Message.WithoutProviderState): providers refuse
// signatures they didn't issue. Messages without an Origin count as the
// first entry's.
//
// The request's Model is replaced by each entry's model.
type Fallback struct {
	entries   []Entry
	cooldown  time.Duration
	now       func() time.Time
	onSwitch  func(Switch)
	fallsBack func(error) bool

	mu    sync.Mutex
	until map[string]time.Time // entry name -> passed over until
}

var _ llm.Client = (*Fallback)(nil)

// Option configures a Fallback.
type Option func(*Fallback)

// WithCooldown sets how long a failed entry is passed over (default
// DefaultCooldown). Zero turns cooldowns off.
func WithCooldown(d time.Duration) Option { return func(f *Fallback) { f.cooldown = d } }

// WithOnSwitch calls fn each time a call moves on to the next entry, for
// logging and metrics. It must not block.
func WithOnSwitch(fn func(Switch)) Option { return func(f *Fallback) { f.onSwitch = fn } }

// WithFallsBack replaces the rule for which errors move on to the next
// entry (default FallsBack).
func WithFallsBack(fn func(error) bool) Option { return func(f *Fallback) { f.fallsBack = fn } }

// WithClock sets the time source for cooldowns (tests use it).
func WithClock(now func() time.Time) Option { return func(f *Fallback) { f.now = now } }

// NewFallback returns a chain of entries, tried in the order given.
func NewFallback(entries []Entry, opts ...Option) (*Fallback, error) {
	if len(entries) == 0 {
		return nil, errors.New("route: a fallback chain needs at least one entry")
	}
	f := &Fallback{cooldown: DefaultCooldown, now: time.Now, fallsBack: FallsBack, until: map[string]time.Time{}}
	seen := map[string]bool{}
	for i, e := range entries {
		if e.Client == nil || e.Model == "" {
			return nil, fmt.Errorf("route: entry %d needs a client and a model", i)
		}
		if e.Name == "" {
			e.Name = e.Model
		}
		if seen[e.Name] {
			return nil, fmt.Errorf("route: entry name %q is used twice; set Entry.Name", e.Name)
		}
		seen[e.Name] = true
		f.entries = append(f.entries, e)
	}
	for _, o := range opts {
		o(f)
	}
	return f, nil
}

// FallsBack is the default rule for moving on: the provider is down,
// overloaded, rate limited, out of quota, refuses the key, doesn't have the
// model or can't fit the input, all of which another model may not share.
// A request the provider calls invalid is returned as is, since it is
// usually the caller's to fix, and so is anything that isn't an *llm.Error
// (a cancelled call, a request that failed validation).
func FallsBack(err error) bool {
	switch llm.KindOf(err) {
	case llm.ErrRateLimit, llm.ErrOverloaded, llm.ErrTimeout, llm.ErrServer, llm.ErrNetwork,
		llm.ErrQuota, llm.ErrAuth, llm.ErrModelNotFound, llm.ErrContextLength:
		return true
	}
	return false
}

// Chat sends the request to each entry in turn until one answers.
func (f *Fallback) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	order := f.order()
	var errs []error
	for i, e := range order {
		if err := ctx.Err(); err != nil {
			return llm.Response{}, err
		}
		r := req
		r.Model = e.Model
		r.Messages = f.historyFor(req.Messages, e.Name)
		resp, err := e.Client.Chat(ctx, r)
		if err == nil {
			f.recovered(e.Name)
			resp.Message.Origin = e.Name
			return resp, nil
		}
		if ctx.Err() != nil || !f.fallsBack(err) {
			return llm.Response{}, err
		}
		f.failed(e.Name, err)
		errs = append(errs, fmt.Errorf("%s: %w", e.Name, err))
		if i+1 < len(order) && f.onSwitch != nil {
			f.onSwitch(Switch{From: e.Name, To: order[i+1].Name, Err: err})
		}
	}
	return llm.Response{}, chainError(errs)
}

// order returns the entries to try: those not cooling down first, then the
// rest, each group in chain order.
func (f *Fallback) order() []Entry {
	f.mu.Lock()
	defer f.mu.Unlock()
	now := f.now()
	ready := make([]Entry, 0, len(f.entries))
	var cooling []Entry
	for _, e := range f.entries {
		if now.Before(f.until[e.Name]) {
			cooling = append(cooling, e)
		} else {
			ready = append(ready, e)
		}
	}
	return append(ready, cooling...)
}

func (f *Fallback) failed(name string, err error) {
	d := f.cooldown
	if d == 0 {
		return
	}
	var le *llm.Error
	if errors.As(err, &le) && le.RetryAfter > d {
		d = le.RetryAfter
	}
	f.mu.Lock()
	f.until[name] = f.now().Add(d)
	f.mu.Unlock()
}

func (f *Fallback) recovered(name string) {
	f.mu.Lock()
	delete(f.until, name)
	f.mu.Unlock()
}

// historyFor returns msgs as entry name may receive them: assistant
// messages another entry wrote lose their provider state, and any left
// with no parts are dropped.
func (f *Fallback) historyFor(msgs []llm.Message, name string) []llm.Message {
	first := f.entries[0].Name
	var out []llm.Message
	for i, m := range msgs {
		origin := m.Origin
		if origin == "" {
			origin = first
		}
		if m.Role != llm.RoleAssistant || origin == name {
			if out != nil {
				out = append(out, m)
			}
			continue
		}
		if out == nil {
			out = append(make([]llm.Message, 0, len(msgs)), msgs[:i]...)
		}
		if s := m.WithoutProviderState(); len(s.Parts) > 0 {
			out = append(out, s)
		}
	}
	if out == nil {
		return msgs // nothing to change: no copy
	}
	return out
}

// chainError reports every entry's failure as one *llm.Error. Its kind is
// the first retryable one, if any, so a caller that waits and retries (the
// engine keeps such runs resumable) still does; otherwise the last
// entry's. RetryAfter is the shortest wait any provider asked for.
func chainError(errs []error) error {
	e := &llm.Error{Provider: "route", Err: errors.Join(errs...)}
	var msgs []string
	for _, err := range errs {
		msgs = append(msgs, err.Error())
		var le *llm.Error
		if !errors.As(err, &le) {
			continue
		}
		if le.RetryAfter > 0 && (e.RetryAfter == 0 || le.RetryAfter < e.RetryAfter) {
			e.RetryAfter = le.RetryAfter
		}
		if !e.Retryable() {
			e.Kind = le.Kind
		}
	}
	e.Message = fmt.Sprintf("all %d models failed: %s", len(errs), strings.Join(msgs, "; "))
	return e
}
