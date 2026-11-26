package tools

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/harnesscore/harnesscore/llm"
)

const (
	// DefaultTimeout bounds a call whose Def sets no Timeout.
	DefaultTimeout = 2 * time.Minute
	// DefaultMaxParallel caps how many read-only calls run at once.
	DefaultMaxParallel = 8
)

// ErrTimeout is wrapped by Outcome.Err when a call runs past its timeout.
var ErrTimeout = errors.New("tool call timed out")

// Executor runs the tool calls of one model turn.
//
// Consecutive read-only calls (RiskRead) run in parallel; every other call
// runs alone, in order, so writes never race each other or the reads
// around them. Results come back in the order of the calls.
type Executor struct {
	source       Source
	call         CallFunc
	timeout      time.Duration
	maxParallel  int
	interceptors []Interceptor
}

// ExecOption configures an Executor.
type ExecOption func(*Executor)

// WithInterceptors wraps every call. The first interceptor is the outermost.
func WithInterceptors(in ...Interceptor) ExecOption {
	return func(e *Executor) { e.interceptors = append(e.interceptors, in...) }
}

// WithDefaultTimeout sets the timeout for tools whose Def has none.
func WithDefaultTimeout(d time.Duration) ExecOption {
	return func(e *Executor) { e.timeout = d }
}

// WithMaxParallel caps concurrent read-only calls (1 runs everything in order).
func WithMaxParallel(n int) ExecOption { return func(e *Executor) { e.maxParallel = n } }

// NewExecutor returns an executor that calls tools on source.
func NewExecutor(source Source, opts ...ExecOption) *Executor {
	e := &Executor{source: source, timeout: DefaultTimeout, maxParallel: DefaultMaxParallel}
	for _, o := range opts {
		o(e)
	}
	if e.timeout <= 0 {
		e.timeout = DefaultTimeout
	}
	if e.maxParallel < 1 {
		e.maxParallel = 1
	}
	call := CallFunc(source.Call)
	for i := len(e.interceptors) - 1; i >= 0; i-- {
		call = e.interceptors[i](call)
	}
	e.call = call
	return e
}

// Outcome is the result of one call.
type Outcome struct {
	Call llm.ToolCall
	// Result is always set and is what goes back to the model.
	Result llm.ToolResult
	// Err is set when the call failed outside the tool's own logic: it
	// could not be run, timed out, panicked or was cancelled. The model
	// sees only a short description; Err keeps the detail for logs.
	Err      error
	Duration time.Duration
}

// Run executes calls against the tools that were offered to the model in
// this turn. A call to a tool that was not offered is refused, even if the
// source has it. Run returns one Outcome per call, in order.
func (e *Executor) Run(ctx context.Context, offered []Def, calls []llm.ToolCall) []Outcome {
	defs := make(map[string]Def, len(offered))
	for _, d := range offered {
		defs[d.Name] = d
	}
	out := make([]Outcome, len(calls))
	for i := 0; i < len(calls); {
		if !e.parallel(defs, calls[i]) {
			out[i] = e.one(ctx, defs, calls[i])
			i++
			continue
		}
		j := i
		for j < len(calls) && e.parallel(defs, calls[j]) {
			j++
		}
		e.batch(ctx, defs, calls[i:j], out[i:j])
		i = j
	}
	return out
}

func (e *Executor) parallel(defs map[string]Def, c llm.ToolCall) bool {
	d, ok := defs[c.Name]
	return ok && c.RawArguments == "" && d.Risk.Effective() == RiskRead
}

func (e *Executor) batch(ctx context.Context, defs map[string]Def, calls []llm.ToolCall, out []Outcome) {
	sem := make(chan struct{}, e.maxParallel)
	var wg sync.WaitGroup
	for i, c := range calls {
		wg.Add(1)
		go func() {
			defer wg.Done()
			select {
			case sem <- struct{}{}:
				defer func() { <-sem }()
				out[i] = e.one(ctx, defs, c)
			case <-ctx.Done():
				out[i] = cancelled(c, ctx.Err(), 0)
			}
		}()
	}
	wg.Wait()
}

func (e *Executor) one(ctx context.Context, defs map[string]Def, c llm.ToolCall) Outcome {
	if err := ctx.Err(); err != nil {
		return cancelled(c, err, 0)
	}
	d, ok := defs[c.Name]
	if !ok {
		return modelError(c, "Unknown tool %q. Available tools: %s.", c.Name, names(defs))
	}
	if c.RawArguments != "" {
		return modelError(c, "The arguments for %s were not valid JSON. Send a JSON object that matches the tool's input schema.", c.Name)
	}
	timeout := d.Timeout
	if timeout <= 0 {
		timeout = e.timeout
	}

	start := time.Now()
	res, err := e.invoke(ctx, Request{Call: c}, timeout)
	elapsed := time.Since(start)
	switch {
	case err == nil:
		return Outcome{Call: c, Duration: elapsed, Result: llm.ToolResult{
			CallID: c.ID, Name: c.Name, Content: res.Content, IsError: res.IsError,
		}}
	case ctx.Err() != nil:
		return cancelled(c, ctx.Err(), elapsed)
	case errors.Is(err, ErrTimeout):
		o := modelError(c, "%s timed out after %s and was stopped. Try again with a smaller request, or use another approach.", c.Name, timeout)
		o.Err, o.Duration = err, elapsed
		return o
	default:
		// Infrastructure errors can carry URLs or other details the model
		// shouldn't see; it gets a short description, the host gets Err.
		o := modelError(c, "%s could not be run because of an internal error.", c.Name)
		o.Err, o.Duration = fmt.Errorf("tool %s: %w", c.Name, err), elapsed
		return o
	}
}

// invoke runs the call with a timeout. It returns at the deadline even if
// the tool ignores its context, so a stalled tool can't stall the run.
func (e *Executor) invoke(ctx context.Context, req Request, timeout time.Duration) (Result, error) {
	cctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	type reply struct {
		res Result
		err error
	}
	done := make(chan reply, 1)
	go func() {
		defer func() {
			if p := recover(); p != nil {
				done <- reply{err: fmt.Errorf("tool panicked: %v", p)}
			}
		}()
		res, err := e.call(cctx, req)
		done <- reply{res, err}
	}()
	var r reply
	select {
	case r = <-done:
	case <-cctx.Done():
		// A call that finished as the deadline hit really happened: report
		// its result, or the caller may think a write didn't run and redo it.
		select {
		case r = <-done:
		default:
			if ctx.Err() != nil {
				return Result{}, ctx.Err()
			}
			return Result{}, fmt.Errorf("%w after %s", ErrTimeout, timeout)
		}
	}
	if r.err != nil && errors.Is(cctx.Err(), context.DeadlineExceeded) && ctx.Err() == nil {
		return Result{}, fmt.Errorf("%w after %s: %w", ErrTimeout, timeout, r.err)
	}
	return r.res, r.err
}

func modelError(c llm.ToolCall, format string, args ...any) Outcome {
	return Outcome{Call: c, Result: llm.ToolResult{
		CallID: c.ID, Name: c.Name, Content: fmt.Sprintf(format, args...), IsError: true,
	}}
}

func cancelled(c llm.ToolCall, err error, d time.Duration) Outcome {
	o := modelError(c, "The call to %s was cancelled before it finished.", c.Name)
	o.Err, o.Duration = err, d
	return o
}

func names(defs map[string]Def) string {
	if len(defs) == 0 {
		return "none"
	}
	list := make([]string, 0, len(defs))
	for n := range defs {
		list = append(list, n)
	}
	sort.Strings(list)
	return strings.Join(list, ", ")
}
