package tools

import (
	"context"
	"errors"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/harnesscore/harnesscore/llm"
)

// tracker records how many calls are running at once.
type tracker struct {
	running, peak atomic.Int32
	mu            sync.Mutex
	order         []string
}

func (tr *tracker) tool(name string, risk Risk, hold time.Duration) Tool {
	return Tool{Def: Def{Name: name, Risk: risk}, Run: func(ctx context.Context, req Request) (Result, error) {
		n := tr.running.Add(1)
		defer tr.running.Add(-1)
		for {
			p := tr.peak.Load()
			if n <= p || tr.peak.CompareAndSwap(p, n) {
				break
			}
		}
		tr.mu.Lock()
		tr.order = append(tr.order, name)
		tr.mu.Unlock()
		time.Sleep(hold)
		return Result{Content: "done " + name}, nil
	}}
}

func defsOf(t *testing.T, s Source) []Def {
	t.Helper()
	defs, err := s.List(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	return defs
}

func calls(names ...string) []llm.ToolCall {
	out := make([]llm.ToolCall, len(names))
	for i, n := range names {
		out[i] = llm.ToolCall{ID: "call_" + string(rune('a'+i)), Name: n, Arguments: []byte(`{}`)}
	}
	return out
}

func TestResultsKeepCallOrder(t *testing.T) {
	var tr tracker
	src := mustStatic(t, tr.tool("slow_read", RiskRead, 40*time.Millisecond), tr.tool("fast_read", RiskRead, 0))
	out := NewExecutor(src).Run(context.Background(), defsOf(t, src), calls("slow_read", "fast_read"))
	if len(out) != 2 {
		t.Fatalf("got %d outcomes", len(out))
	}
	for i, want := range []string{"slow_read", "fast_read"} {
		r := out[i].Result
		if r.Name != want || r.CallID != out[i].Call.ID || r.Content != "done "+want || r.IsError || out[i].Err != nil {
			t.Errorf("outcome %d = %+v (err %v)", i, r, out[i].Err)
		}
	}
}

func TestReadsRunInParallel(t *testing.T) {
	var tr tracker
	src := mustStatic(t, tr.tool("r1", RiskRead, 50*time.Millisecond), tr.tool("r2", RiskRead, 50*time.Millisecond), tr.tool("r3", RiskRead, 50*time.Millisecond))
	start := time.Now()
	NewExecutor(src).Run(context.Background(), defsOf(t, src), calls("r1", "r2", "r3"))
	if tr.peak.Load() != 3 {
		t.Errorf("peak concurrency = %d, want 3", tr.peak.Load())
	}
	if el := time.Since(start); el > 140*time.Millisecond {
		t.Errorf("three 50ms reads took %s; they did not overlap", el)
	}
}

func TestMaxParallel(t *testing.T) {
	var tr tracker
	var list []Tool
	for _, n := range []string{"r1", "r2", "r3", "r4", "r5"} {
		list = append(list, tr.tool(n, RiskRead, 20*time.Millisecond))
	}
	src := mustStatic(t, list...)
	NewExecutor(src, WithMaxParallel(2)).Run(context.Background(), defsOf(t, src), calls("r1", "r2", "r3", "r4", "r5"))
	if tr.peak.Load() != 2 {
		t.Errorf("peak concurrency = %d, want 2", tr.peak.Load())
	}
}

// Writes, destructive calls and tools with no risk set never overlap with
// anything, and run in the model's order.
func TestNonReadsRunAloneInOrder(t *testing.T) {
	var tr tracker
	src := mustStatic(t,
		tr.tool("read_a", RiskRead, 20*time.Millisecond),
		tr.tool("write", RiskWrite, 20*time.Millisecond),
		tr.tool("unset", "", 20*time.Millisecond),
		tr.tool("delete", RiskDestructive, 20*time.Millisecond),
		tr.tool("read_b", RiskRead, 20*time.Millisecond),
	)
	NewExecutor(src).Run(context.Background(), defsOf(t, src), calls("read_a", "write", "unset", "delete", "read_b"))
	if tr.peak.Load() != 1 {
		t.Errorf("peak concurrency = %d, want 1 (nothing should overlap a write)", tr.peak.Load())
	}
	if got := strings.Join(tr.order, ","); got != "read_a,write,unset,delete,read_b" {
		t.Errorf("order = %s", got)
	}
}

func TestRefusesToolsNotOffered(t *testing.T) {
	var called atomic.Int32
	src := mustStatic(t,
		Tool{Def: Def{Name: "safe", Risk: RiskRead}, Run: reply("ok")},
		Tool{Def: Def{Name: "secret_admin"}, Run: func(context.Context, Request) (Result, error) {
			called.Add(1)
			return Result{Content: "did admin things"}, nil
		}},
	)
	offered := []Def{{Name: "safe", Risk: RiskRead}}
	out := NewExecutor(src).Run(context.Background(), offered, calls("secret_admin", "made_up"))
	if called.Load() != 0 {
		t.Fatal("a tool that was not offered to the model was run")
	}
	for _, o := range out {
		if !o.Result.IsError || !strings.Contains(o.Result.Content, "Unknown tool") || !strings.Contains(o.Result.Content, "safe") {
			t.Errorf("%s: %+v, want an unknown-tool error listing the available tools", o.Call.Name, o.Result)
		}
		if o.Err != nil {
			t.Errorf("%s: Err = %v; a model mistake is not an infrastructure error", o.Call.Name, o.Err)
		}
	}
}

func TestBrokenArgumentsAreNotRun(t *testing.T) {
	var called atomic.Int32
	src := mustStatic(t, Tool{Def: Def{Name: "write", Risk: RiskWrite}, Run: func(context.Context, Request) (Result, error) {
		called.Add(1)
		return Result{}, nil
	}})
	c := llm.ToolCall{ID: "call_1", Name: "write", Arguments: []byte(`{}`), RawArguments: `{"path": "a.txt", `}
	out := NewExecutor(src).Run(context.Background(), defsOf(t, src), []llm.ToolCall{c})
	if called.Load() != 0 {
		t.Fatal("tool ran with broken arguments")
	}
	if r := out[0].Result; !r.IsError || !strings.Contains(r.Content, "not valid JSON") {
		t.Errorf("result = %+v", r)
	}
}

// A tool that ignores its context must not stall the run.
func TestTimeoutStopsAToolThatIgnoresContext(t *testing.T) {
	release := make(chan struct{})
	t.Cleanup(func() { close(release) })
	src := mustStatic(t,
		Tool{Def: Def{Name: "hang", Risk: RiskWrite}, Run: func(context.Context, Request) (Result, error) {
			<-release // ignores ctx
			return Result{Content: "too late"}, nil
		}},
		Tool{Def: Def{Name: "own_timeout", Risk: RiskWrite, Timeout: 30 * time.Millisecond}, Run: func(ctx context.Context, _ Request) (Result, error) {
			<-ctx.Done()
			return Result{}, ctx.Err()
		}},
	)
	start := time.Now()
	out := NewExecutor(src, WithDefaultTimeout(50*time.Millisecond)).Run(context.Background(), defsOf(t, src), calls("hang", "own_timeout"))
	if el := time.Since(start); el > 500*time.Millisecond {
		t.Fatalf("run took %s; the timeout did not stop the hung tool", el)
	}
	for i, wantAfter := range []string{"50ms", "30ms"} {
		o := out[i]
		if !errors.Is(o.Err, ErrTimeout) {
			t.Errorf("%s: Err = %v, want ErrTimeout", o.Call.Name, o.Err)
		}
		if !o.Result.IsError || !strings.Contains(o.Result.Content, "timed out after "+wantAfter) {
			t.Errorf("%s: result = %+v", o.Call.Name, o.Result)
		}
	}
}

func TestPanicBecomesAnError(t *testing.T) {
	src := mustStatic(t, Tool{Def: Def{Name: "boom", Risk: RiskRead}, Run: func(context.Context, Request) (Result, error) {
		panic("nil map")
	}})
	out := NewExecutor(src).Run(context.Background(), defsOf(t, src), calls("boom", "boom"))
	for _, o := range out {
		if o.Err == nil || !strings.Contains(o.Err.Error(), "panicked") || !o.Result.IsError {
			t.Errorf("outcome = %+v, err %v", o.Result, o.Err)
		}
	}
}

// Infrastructure errors may contain URLs or tokens: the model gets a short
// description, the host gets the detail.
func TestInternalErrorDetailStaysOutOfTheModel(t *testing.T) {
	leak := errors.New("dial https://mcp.example.test/?token=sekrit-value: connection refused")
	src := mustStatic(t, Tool{Def: Def{Name: "remote", Risk: RiskRead}, Run: func(context.Context, Request) (Result, error) {
		return Result{}, leak
	}})
	o := NewExecutor(src).Run(context.Background(), defsOf(t, src), calls("remote"))[0]
	if strings.Contains(o.Result.Content, "sekrit") || strings.Contains(o.Result.Content, "mcp.example.test") {
		t.Errorf("model sees internal detail: %q", o.Result.Content)
	}
	if !o.Result.IsError || !errors.Is(o.Err, leak) {
		t.Errorf("result = %+v, err = %v", o.Result, o.Err)
	}
}

func TestToolErrorsPassThrough(t *testing.T) {
	src := mustStatic(t, Tool{Def: Def{Name: "find", Risk: RiskRead}, Run: func(context.Context, Request) (Result, error) {
		return Errorf("no order %d; order ids are positive integers", -1), nil
	}})
	o := NewExecutor(src).Run(context.Background(), defsOf(t, src), calls("find"))[0]
	if !o.Result.IsError || o.Result.Content != "no order -1; order ids are positive integers" || o.Err != nil {
		t.Errorf("outcome = %+v, err %v", o.Result, o.Err)
	}
}

func TestCancelledRunStopsEverything(t *testing.T) {
	var ran atomic.Int32
	ctx, cancel := context.WithCancel(context.Background())
	src := mustStatic(t,
		Tool{Def: Def{Name: "first", Risk: RiskWrite}, Run: func(context.Context, Request) (Result, error) {
			ran.Add(1)
			cancel()
			return Result{Content: "ok"}, nil
		}},
		Tool{Def: Def{Name: "second", Risk: RiskWrite}, Run: func(context.Context, Request) (Result, error) {
			ran.Add(1)
			return Result{Content: "should not run"}, nil
		}},
		Tool{Def: Def{Name: "third", Risk: RiskRead}, Run: reply("should not run")},
	)
	out := NewExecutor(src).Run(ctx, defsOf(t, src), calls("first", "second", "third", "third"))
	if ran.Load() != 1 {
		t.Errorf("%d tools ran after cancellation, want only the first", ran.Load()-1)
	}
	if out[0].Err != nil || out[0].Result.IsError {
		t.Errorf("first: %+v %v", out[0].Result, out[0].Err)
	}
	for _, o := range out[1:] {
		if !errors.Is(o.Err, context.Canceled) || !strings.Contains(o.Result.Content, "cancelled") {
			t.Errorf("%s: %+v err %v", o.Call.Name, o.Result, o.Err)
		}
	}
}

func TestInterceptorsWrapInOrderAndCarryMeta(t *testing.T) {
	var order []string
	var mu sync.Mutex
	mark := func(s string) {
		mu.Lock()
		order = append(order, s)
		mu.Unlock()
	}
	outer := func(next CallFunc) CallFunc {
		return func(ctx context.Context, req Request) (Result, error) {
			mark("outer")
			req.Meta = map[string]any{"token": "injected"}
			return next(ctx, req)
		}
	}
	inner := func(next CallFunc) CallFunc {
		return func(ctx context.Context, req Request) (Result, error) {
			mark("inner")
			if req.Call.Name == "blocked" {
				return Errorf("blocked by policy"), nil
			}
			return next(ctx, req)
		}
	}
	var sawToken any
	var blockedRan bool
	src := mustStatic(t,
		Tool{Def: Def{Name: "use_token", Risk: RiskWrite}, Run: func(_ context.Context, req Request) (Result, error) {
			mark("tool")
			sawToken = req.Meta["token"]
			return Result{Content: "ok"}, nil
		}},
		Tool{Def: Def{Name: "blocked", Risk: RiskWrite}, Run: func(context.Context, Request) (Result, error) {
			blockedRan = true
			return Result{}, nil
		}},
	)
	out := NewExecutor(src, WithInterceptors(outer, inner)).Run(context.Background(), defsOf(t, src), calls("use_token", "blocked"))
	if got := strings.Join(order, ","); got != "outer,inner,tool,outer,inner" {
		t.Errorf("order = %s", got)
	}
	if sawToken != "injected" {
		t.Errorf("tool saw Meta token %v", sawToken)
	}
	if blockedRan || !out[1].Result.IsError || out[1].Result.Content != "blocked by policy" {
		t.Errorf("interceptor did not block: ran=%v result=%+v", blockedRan, out[1].Result)
	}
}

func TestExecutorOptionDefaults(t *testing.T) {
	e := NewExecutor(mustStatic(t), WithDefaultTimeout(-1), WithMaxParallel(0))
	if e.timeout != DefaultTimeout || e.maxParallel != 1 {
		t.Errorf("timeout=%s maxParallel=%d", e.timeout, e.maxParallel)
	}
	if out := e.Run(context.Background(), nil, calls("x")); !strings.Contains(out[0].Result.Content, "Available tools: none") {
		t.Errorf("result = %+v", out[0].Result)
	}
}
