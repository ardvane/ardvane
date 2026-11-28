package httpx

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/harnesscore/harnesscore/llm"
)

func TestDoSendsJSONAndHeaders(t *testing.T) {
	var gotBody, gotCT, gotUA, gotCustom string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		gotBody, gotCT, gotUA, gotCustom = string(b), r.Header.Get("Content-Type"), r.Header.Get("User-Agent"), r.Header.Get("X-Custom")
		w.Header().Set("X-Reply", "yes")
		w.WriteHeader(201)
		_, _ = io.WriteString(w, `{"ok":true}`)
	}))
	defer srv.Close()

	h := http.Header{}
	h.Set("X-Custom", "v")
	resp, err := Do(context.Background(), srv.Client(), "p", http.MethodPost, srv.URL, h, map[string]int{"a": 1})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Status != 201 || string(resp.Body) != `{"ok":true}` || resp.Header.Get("X-Reply") != "yes" {
		t.Errorf("resp = %+v", resp)
	}
	if gotBody != `{"a":1}` || gotCT != "application/json" || gotUA != UserAgent || gotCustom != "v" {
		t.Errorf("sent body=%q ct=%q ua=%q custom=%q", gotBody, gotCT, gotUA, gotCustom)
	}
}

func TestDoWithoutBody(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Content-Type") != "" {
			t.Error("Content-Type set on a request without a body")
		}
	}))
	defer srv.Close()
	if _, err := Do(context.Background(), srv.Client(), "p", http.MethodGet, srv.URL, nil, nil); err != nil {
		t.Fatal(err)
	}
}

func TestDoErrors(t *testing.T) {
	// Unencodable body: a programming error, not a provider error.
	if _, err := Do(context.Background(), http.DefaultClient, "p", http.MethodPost, "http://x", nil, func() {}); err == nil || llm.KindOf(err) != "" {
		t.Errorf("encode err = %v", err)
	}
	if _, err := Do(context.Background(), http.DefaultClient, "p", "BAD METHOD", "http://x", nil, nil); err == nil {
		t.Error("bad method accepted")
	}

	// Connection refused -> retryable network error.
	srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	url := srv.URL
	srv.Close()
	_, err := Do(context.Background(), http.DefaultClient, "p", http.MethodGet, url, nil, nil)
	if llm.KindOf(err) != llm.ErrNetwork {
		t.Errorf("refused err = %v", err)
	}

	// HTTP client timeout -> timeout error.
	slow := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-time.After(2 * time.Second):
		case <-r.Context().Done():
		}
	}))
	defer slow.Close()
	hc := &http.Client{Timeout: 50 * time.Millisecond}
	_, err = Do(context.Background(), hc, "p", http.MethodGet, slow.URL, nil, nil)
	if llm.KindOf(err) != llm.ErrTimeout {
		t.Errorf("client timeout err = %v", err)
	}

	// Caller cancellation is returned unchanged (not retryable).
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err = Do(ctx, http.DefaultClient, "p", http.MethodGet, slow.URL, nil, nil)
	if !errors.Is(err, context.Canceled) || llm.IsRetryable(err) {
		t.Errorf("cancel err = %v", err)
	}
}

func TestKindForStatus(t *testing.T) {
	cases := map[int]llm.ErrorKind{
		400: llm.ErrInvalidRequest, 401: llm.ErrAuth, 402: llm.ErrQuota, 403: llm.ErrAuth, 404: llm.ErrModelNotFound,
		408: llm.ErrTimeout, 413: llm.ErrInvalidRequest, 422: llm.ErrInvalidRequest, 429: llm.ErrRateLimit,
		500: llm.ErrServer, 502: llm.ErrServer, 503: llm.ErrOverloaded, 504: llm.ErrTimeout, 529: llm.ErrOverloaded,
	}
	for status, want := range cases {
		if got := KindForStatus(status); got != want {
			t.Errorf("KindForStatus(%d) = %s, want %s", status, got, want)
		}
	}
}

func TestRetryAfter(t *testing.T) {
	now := time.Date(2026, 11, 25, 12, 0, 0, 0, time.UTC)
	h := func(v string) http.Header { return http.Header{"Retry-After": {v}} }
	cases := []struct {
		header http.Header
		want   time.Duration
	}{
		{http.Header{}, 0},
		{h("5"), 5 * time.Second},
		{h("1.5"), 1500 * time.Millisecond},
		{h("0"), 0},
		{h("-3"), 0},
		{h("soon"), 0},
		{h(now.Add(90 * time.Second).Format(http.TimeFormat)), 90 * time.Second},
		{h(now.Add(-time.Minute).Format(http.TimeFormat)), 0},
	}
	for _, c := range cases {
		if got := RetryAfter(c.header, now); got != c.want {
			t.Errorf("RetryAfter(%v) = %s, want %s", c.header, got, c.want)
		}
	}
}

func TestNewCallIDIsUnique(t *testing.T) {
	seen := map[string]bool{}
	for range 1000 {
		id := NewCallID("call_")
		if !strings.HasPrefix(id, "call_") || len(id) != len("call_")+16 || seen[id] {
			t.Fatalf("bad or repeated id %q", id)
		}
		seen[id] = true
	}
}

func TestSnippet(t *testing.T) {
	if got := Snippet([]byte("short"), 10); got != "short" {
		t.Errorf("got %q", got)
	}
	if got := Snippet([]byte("0123456789abc"), 10); got != "0123456789…" {
		t.Errorf("got %q", got)
	}
}

func TestToolCallNormalizes(t *testing.T) {
	seen := map[string]bool{}
	good, err := ToolCall("p", "x_", "c1", "get", []byte(` {"a": 1} `), seen)
	if err != nil || good.ID != "c1" || string(good.Arguments) != `{"a":1}` || good.RawArguments != "" {
		t.Errorf("valid call = %+v, %v", good, err)
	}
	dup, _ := ToolCall("p", "x_", "c1", "get", nil, seen)
	if dup.ID == "c1" || !strings.HasPrefix(dup.ID, "x_") || string(dup.Arguments) != `{}` {
		t.Errorf("repeated id kept: %+v", dup)
	}
	missing, _ := ToolCall("p", "x_", "", "get", []byte("null"), seen)
	if !strings.HasPrefix(missing.ID, "x_") || missing.ID == dup.ID || string(missing.Arguments) != `{}` {
		t.Errorf("missing id: %+v", missing)
	}
	for _, args := range []string{`[1]`, `"text"`, `42`, `{broken`} {
		tc, err := ToolCall("p", "x_", "", "get", []byte(args), seen)
		if err != nil || string(tc.Arguments) != `{}` || tc.RawArguments != args {
			t.Errorf("args %s -> %+v, %v", args, tc, err)
		}
	}
	_, err = ToolCall("p", "x_", "c9", "", []byte(`{}`), seen)
	var le *llm.Error
	if !errors.As(err, &le) || le.Kind != llm.ErrServer || !le.Retryable() {
		t.Errorf("nameless call = %v, want a retryable ErrServer", err)
	}
}
