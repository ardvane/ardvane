package harnesscore_test

// Fault injection: the real OpenAI-compatible adapter against a fake
// provider that misbehaves on purpose (rate limits, server errors, stalls,
// dropped connections, garbage and malformed tool calls). Each test checks
// what the engine does end to end: retry, report to the model, or fail with
// the right kind.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/harnesscore/harnesscore"
	"github.com/harnesscore/harnesscore/llm"
	"github.com/harnesscore/harnesscore/llm/openaicompat"
	"github.com/harnesscore/harnesscore/store/memstore"
)

// fakeProvider answers each request with the next step.
type fakeProvider struct {
	t      *testing.T
	mu     sync.Mutex
	steps  []http.HandlerFunc
	bodies []string // the requests it received
}

func newFakeProvider(t *testing.T, steps ...http.HandlerFunc) (*fakeProvider, llm.Client) {
	t.Helper()
	p := &fakeProvider{t: t, steps: steps}
	srv := httptest.NewServer(http.HandlerFunc(p.serve))
	t.Cleanup(srv.Close)
	client, err := openaicompat.New(openaicompat.Ollama(), "", openaicompat.WithBaseURL(srv.URL+"/v1"))
	if err != nil {
		t.Fatal(err)
	}
	return p, client
}

func (p *fakeProvider) serve(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	p.mu.Lock()
	p.bodies = append(p.bodies, string(body))
	n := len(p.bodies)
	var step http.HandlerFunc
	if n <= len(p.steps) {
		step = p.steps[n-1]
	}
	p.mu.Unlock()
	if step == nil {
		p.t.Errorf("unexpected request %d", n)
		http.Error(w, "no more steps", http.StatusTeapot)
		return
	}
	step(w, r)
}

func (p *fakeProvider) requests() []string {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]string(nil), p.bodies...)
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(v)
}

func replyText(text string) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, map[string]any{
			"model":   "fake",
			"choices": []any{map[string]any{"message": map[string]any{"role": "assistant", "content": text}, "finish_reason": "stop"}},
			"usage":   map[string]any{"prompt_tokens": 10, "completion_tokens": 2},
		})
	}
}

func replyToolCall(id, name, args string) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, map[string]any{
			"model": "fake",
			"choices": []any{map[string]any{"message": map[string]any{
				"role": "assistant", "content": nil,
				"tool_calls": []any{map[string]any{"id": id, "type": "function", "function": map[string]any{"name": name, "arguments": args}}},
			}, "finish_reason": "tool_calls"}},
			"usage": map[string]any{"prompt_tokens": 10, "completion_tokens": 2},
		})
	}
}

func replyStatus(code int, header ...string) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		for i := 0; i+1 < len(header); i += 2 {
			w.Header().Set(header[i], header[i+1])
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(code)
		_, _ = fmt.Fprintf(w, `{"error":{"message":"injected %d"}}`, code)
	}
}

// stall accepts the request and never answers (until the client gives up).
func stall(w http.ResponseWriter, r *http.Request) {
	select {
	case <-r.Context().Done():
	case <-time.After(10 * time.Second):
	}
}

// dropConnection starts a reply, then closes the connection mid-body.
func dropConnection(w http.ResponseWriter, _ *http.Request) {
	conn, buf, err := w.(http.Hijacker).Hijack()
	if err != nil {
		panic(err)
	}
	_, _ = buf.WriteString("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 500\r\n\r\n{\"model\":\"fake\",\"cho")
	_ = buf.Flush()
	_ = conn.Close()
}

func garbage(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write([]byte(`{oops`))
}

func faultEngine(t *testing.T, client llm.Client, opts ...harnesscore.Option) (*harnesscore.Engine, *recorder) {
	t.Helper()
	rec := &recorder{}
	return newEngine(t, client, memstore.New(), append([]harnesscore.Option{harnesscore.WithEvents(rec)}, opts...)...), rec
}

func attempts(rec *recorder) []int {
	var out []int
	for _, ev := range rec.of(harnesscore.EventLLMCall) {
		out = append(out, ev.LLM.Attempts)
	}
	return out
}

func TestFaultRateLimitHonoursRetryAfter(t *testing.T) {
	p, client := newFakeProvider(t, replyStatus(429, "Retry-After", "1"), replyText("ok"))
	e, rec := faultEngine(t, client, harnesscore.WithRetry(harnesscore.RetryPolicy{
		MaxAttempts: 3, Budget: 10, BaseDelay: time.Millisecond, MaxDelay: 3 * time.Second,
	}))
	start := time.Now()
	st, err := e.Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x"})
	if err != nil || st.Output != "ok" {
		t.Fatalf("%v, %q", err, st.Output)
	}
	if d := time.Since(start); d < time.Second {
		t.Errorf("retried after %s; the provider asked for 1s", d)
	}
	if got := attempts(rec); fmt.Sprint(got) != "[2]" || st.RetriesUsed != 1 || len(p.requests()) != 2 {
		t.Errorf("attempts %v, retries used %d, requests %d", got, st.RetriesUsed, len(p.requests()))
	}
}

func TestFaultRetryAfterLongerThanMaxDelayStopsAtOnce(t *testing.T) {
	p, client := newFakeProvider(t, replyStatus(429, "Retry-After", "120"), replyText("ok"))
	e, _ := faultEngine(t, client) // fastRetry: MaxDelay 5ms
	start := time.Now()
	st, err := e.Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x"})
	if !errors.Is(err, harnesscore.ErrProviderUnavailable) || llm.KindOf(err) != llm.ErrRateLimit || len(p.requests()) != 1 || time.Since(start) > 2*time.Second {
		t.Errorf("%v, requests %d, took %s", err, len(p.requests()), time.Since(start))
	}
	// The run waits, saved, until the provider is back.
	if st.Status != harnesscore.StatusRunning {
		t.Errorf("status %s", st.Status)
	}
	if st, err := e.Resume(context.Background(), st.RunID, nil); err != nil || st.Output != "ok" {
		t.Errorf("resume: %v, %q", err, st.Output)
	}
}

func TestFaultServerErrorsAreRetried(t *testing.T) {
	_, client := newFakeProvider(t, replyStatus(503), replyStatus(500), replyText("ok"))
	e, rec := faultEngine(t, client)
	st, err := e.Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x"})
	if err != nil || st.Output != "ok" || fmt.Sprint(attempts(rec)) != "[3]" {
		t.Fatalf("%v, %q, attempts %v", err, st.Output, attempts(rec))
	}
}

func TestFaultServerErrorsLeaveTheRunResumable(t *testing.T) {
	p, client := newFakeProvider(t, replyStatus(500), replyStatus(502), replyStatus(500), replyText("ok"))
	e, rec := faultEngine(t, client)
	st, err := e.Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x"})
	if !errors.Is(err, harnesscore.ErrProviderUnavailable) || llm.KindOf(err) != llm.ErrServer || len(p.requests()) != 3 || fmt.Sprint(attempts(rec)) != "[3]" {
		t.Errorf("%v, requests %d, attempts %v", err, len(p.requests()), attempts(rec))
	}
	if st.Error != nil || st.Status != harnesscore.StatusRunning {
		t.Errorf("status %s, error %+v: a server outage must not end the run", st.Status, st.Error)
	}
	if st, err := e.Resume(context.Background(), st.RunID, nil); err != nil || st.Output != "ok" {
		t.Errorf("resume: %v, %q", err, st.Output)
	}
}

func TestFaultStalledProviderIsCutOffAndRetried(t *testing.T) {
	_, client := newFakeProvider(t, stall, replyText("ok"))
	e, rec := faultEngine(t, client, harnesscore.WithModelTimeout(150*time.Millisecond))
	start := time.Now()
	st, err := e.Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x"})
	if err != nil || st.Output != "ok" || fmt.Sprint(attempts(rec)) != "[2]" {
		t.Fatalf("%v, %q, attempts %v", err, st.Output, attempts(rec))
	}
	if d := time.Since(start); d > 5*time.Second {
		t.Errorf("took %s: the stall wasn't cut off", d)
	}
}

func TestFaultProviderThatNeverAnswersStopsResumably(t *testing.T) {
	_, client := newFakeProvider(t, stall, stall, stall)
	e, _ := faultEngine(t, client, harnesscore.WithModelTimeout(50*time.Millisecond))
	st, err := e.Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x"})
	if !errors.Is(err, harnesscore.ErrProviderUnavailable) || llm.KindOf(err) != llm.ErrTimeout || st.Status != harnesscore.StatusRunning {
		t.Errorf("%v, status %s", err, st.Status)
	}
}

func TestModelTimeoutAppliesToAnyClient(t *testing.T) {
	// A client that returns the context's own error, not an llm.Error, is
	// still treated as a timeout and retried.
	var calls int
	client := clientFunc(func(ctx context.Context, req llm.Request) (llm.Response, error) {
		calls++
		if calls == 1 {
			<-ctx.Done()
			return llm.Response{}, ctx.Err()
		}
		return llm.Response{Message: llm.Message{Role: llm.RoleAssistant, Parts: []llm.Part{llm.TextPart("ok")}}, StopReason: llm.StopEndTurn}, nil
	})
	e, _ := faultEngine(t, client, harnesscore.WithModelTimeout(20*time.Millisecond))
	st, err := e.Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x"})
	if err != nil || st.Output != "ok" || calls != 2 {
		t.Fatalf("%v, %q, calls %d", err, st.Output, calls)
	}
	if _, err := harnesscore.New(client, memstore.New(), harnesscore.WithModelTimeout(0)); err == nil {
		t.Error("a zero model timeout was accepted")
	}
}

type clientFunc func(ctx context.Context, req llm.Request) (llm.Response, error)

func (f clientFunc) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	return f(ctx, req)
}

func TestFaultDroppedConnectionIsRetried(t *testing.T) {
	_, client := newFakeProvider(t, dropConnection, replyText("ok"))
	e, rec := faultEngine(t, client)
	st, err := e.Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x"})
	if err != nil || st.Output != "ok" || fmt.Sprint(attempts(rec)) != "[2]" {
		t.Fatalf("%v, %q, attempts %v", err, st.Output, attempts(rec))
	}
}

func TestFaultGarbageReplyIsRetried(t *testing.T) {
	_, client := newFakeProvider(t, garbage, replyText("ok"))
	e, rec := faultEngine(t, client)
	st, err := e.Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x"})
	if err != nil || st.Output != "ok" || fmt.Sprint(attempts(rec)) != "[2]" {
		t.Fatalf("%v, %q, attempts %v", err, st.Output, attempts(rec))
	}
}

func TestFaultToolCallWithoutANameIsRetried(t *testing.T) {
	ct := newCounterTools(t)
	_, client := newFakeProvider(t,
		replyToolCall("call_1", "", `{}`), // malformed: retried as a server error
		replyToolCall("call_1", "get_order", `{"id":42}`),
		replyText("shipped"),
	)
	e, rec := faultEngine(t, client)
	st, err := e.Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x", Tools: ct.src})
	if err != nil || st.Output != "shipped" || ct.gets.Load() != 1 {
		t.Fatalf("%v, %q, gets %d", err, st.Output, ct.gets.Load())
	}
	if got := attempts(rec); fmt.Sprint(got) != "[2 1]" {
		t.Errorf("attempts %v", got)
	}
}

func TestFaultBrokenToolArgumentsAreReportedNotRun(t *testing.T) {
	ct := newCounterTools(t)
	p, client := newFakeProvider(t,
		replyToolCall("call_1", "charge", `{"amount": 10,`),
		replyText("I could not charge the card."),
	)
	e, _ := faultEngine(t, client)
	st, err := e.Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x", Tools: ct.src})
	if err != nil || st.Output == "" {
		t.Fatalf("%v, %q", err, st.Output)
	}
	if ct.charges.Load() != 0 {
		t.Error("a write ran with broken arguments")
	}
	reqs := p.requests()
	if len(reqs) != 2 || !strings.Contains(reqs[1], "not valid JSON") {
		t.Errorf("the model wasn't told its arguments were broken: %v", reqs)
	}
}

func TestFaultCancelDuringAStallLeavesTheRunResumable(t *testing.T) {
	_, client := newFakeProvider(t, stall, replyText("ok"))
	store := memstore.New()
	e := newEngine(t, client, store)
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	st, err := e.Run(ctx, harnesscore.RunSpec{Model: "m", Input: "x"})
	if !errors.Is(err, context.DeadlineExceeded) || st.Status != harnesscore.StatusCancelled {
		t.Fatalf("%v, %s", err, st.Status)
	}
	st, err = e.Resume(context.Background(), st.RunID, nil)
	if err != nil || st.Output != "ok" {
		t.Fatalf("resume: %v, %q", err, st.Output)
	}
}
