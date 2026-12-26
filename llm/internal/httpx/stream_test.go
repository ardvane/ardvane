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

	"github.com/ardvane/ardvane/llm"
)

// sse serves a stream written by script, flushing after every write.
func sse(t *testing.T, script func(w io.Writer, flush func(), done <-chan struct{})) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		f := w.(http.Flusher)
		script(w, f.Flush, r.Context().Done())
	}))
	t.Cleanup(srv.Close)
	return srv
}

func collect(t *testing.T, srv *httptest.Server, lim StreamLimits) ([]string, Response, error) {
	t.Helper()
	var got []string
	resp, err := Stream(context.Background(), srv.Client(), "p", http.MethodPost, srv.URL, http.Header{"X-Key": {"k"}}, map[string]int{"a": 1}, lim,
		func(data []byte) error { got = append(got, string(data)); return nil })
	return got, resp, err
}

func sleep(d time.Duration, done <-chan struct{}) bool {
	select {
	case <-time.After(d):
		return true
	case <-done:
		return false
	}
}

func TestStreamParsesEvents(t *testing.T) {
	var seen *http.Request
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seen = r.Clone(context.Background())
		body, _ := io.ReadAll(r.Body)
		if string(body) != `{"a":1}` {
			t.Errorf("body %s", body)
		}
		io.WriteString(w, ": a comment\r\nevent: message_start\r\ndata: {\"n\":1}\r\n\r\ndata: line one\ndata: line two\n\nid: 3\ndata:no-space\n\n\n\ndata: [DONE]\n\ndata: {\"after\":\"done\"}\n\n")
	}))
	defer srv.Close()
	got, resp, err := collect(t, srv, StreamLimits{Start: time.Second, Idle: time.Second})
	want := []string{`{"n":1}`, "line one\nline two", "no-space"}
	if err != nil || resp.Status != 200 || strings.Join(got, "|") != strings.Join(want, "|") {
		t.Fatalf("%v %d %q", err, resp.Status, got)
	}
	if seen.Header.Get("Accept") != "text/event-stream" || seen.Header.Get("X-Key") != "k" || seen.Header.Get("Content-Type") != "application/json" || seen.Header.Get("User-Agent") != UserAgent {
		t.Errorf("headers %v", seen.Header)
	}
	// A last event without the closing blank line still counts.
	srv2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, "data: tail") }))
	defer srv2.Close()
	if got, _, err := collect(t, srv2, StreamLimits{}); err != nil || len(got) != 1 || got[0] != "tail" {
		t.Errorf("tail: %v %q", err, got)
	}
}

func TestStreamErrorStatusReturnsTheBody(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Retry-After", "7")
		w.WriteHeader(429)
		io.WriteString(w, `{"error":"slow down"}`)
	}))
	defer srv.Close()
	got, resp, err := collect(t, srv, StreamLimits{Start: time.Second})
	if err != nil || resp.Status != 429 || string(resp.Body) != `{"error":"slow down"}` || resp.Header.Get("Retry-After") != "7" || len(got) != 0 {
		t.Errorf("%v %+v %q", err, resp, got)
	}
}

func TestStreamNoticesAServerThatNeverStarts(t *testing.T) {
	// The handler outlives the client's wait (80ms) but not the test.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sleep(400*time.Millisecond, r.Context().Done())
	}))
	defer srv.Close()
	start := time.Now()
	_, _, err := collect(t, srv, StreamLimits{Start: 80 * time.Millisecond, Idle: time.Hour})
	var le *llm.Error
	if !errors.As(err, &le) || le.Kind != llm.ErrTimeout || !strings.Contains(le.Message, "didn't start answering within 80ms") || !llm.IsRetryable(err) {
		t.Fatalf("err %v", err)
	}
	if time.Since(start) > 300*time.Millisecond {
		t.Errorf("took %s", time.Since(start))
	}
}

func TestStreamNoticesAStallMidStream(t *testing.T) {
	srv := sse(t, func(w io.Writer, flush func(), done <-chan struct{}) {
		io.WriteString(w, "data: first\n\n")
		flush()
		sleep(5*time.Second, done)
	})
	start := time.Now()
	got, _, err := collect(t, srv, StreamLimits{Start: time.Second, Idle: 100 * time.Millisecond})
	var le *llm.Error
	if !errors.As(err, &le) || le.Kind != llm.ErrTimeout || !strings.Contains(le.Message, "stalled: no data for 100ms") || len(got) != 1 {
		t.Fatalf("err %v, events %q", err, got)
	}
	if time.Since(start) > 2*time.Second {
		t.Errorf("took %s", time.Since(start))
	}
}

// Thinking before the first event is not a stall, and keep-alive bytes
// (pings, comments) reset the idle clock.
func TestStreamAllowsThinkingAndKeepAlives(t *testing.T) {
	srv := sse(t, func(w io.Writer, flush func(), done <-chan struct{}) {
		flush() // headers now, as streaming servers do
		if !sleep(300*time.Millisecond, done) {
			return
		}
		io.WriteString(w, "data: answer begins\n\n")
		flush()
		for range 5 {
			if !sleep(60*time.Millisecond, done) {
				return
			}
			io.WriteString(w, ": ping\n\n")
			flush()
		}
		io.WriteString(w, "data: answer ends\n\n")
	})
	got, _, err := collect(t, srv, StreamLimits{Start: time.Second, Idle: 150 * time.Millisecond})
	if err != nil || len(got) != 2 {
		t.Fatalf("%v %q", err, got)
	}
}

// A long healthy reply (events spread well past the idle limit, none of
// them further apart than it) never trips the stall check.
func TestStreamLongRepliesAreNotStalls(t *testing.T) {
	srv := sse(t, func(w io.Writer, flush func(), done <-chan struct{}) {
		for i := range 8 {
			io.WriteString(w, "data: part\n\n")
			flush()
			if i < 7 && !sleep(60*time.Millisecond, done) {
				return
			}
		}
	})
	got, _, err := collect(t, srv, StreamLimits{Start: time.Second, Idle: 150 * time.Millisecond})
	if err != nil || len(got) != 8 {
		t.Fatalf("%v, %d events", err, len(got))
	}
}

func TestStreamCallerCancellationAndHandlerErrors(t *testing.T) {
	srv := sse(t, func(w io.Writer, flush func(), done <-chan struct{}) {
		io.WriteString(w, "data: one\n\ndata: two\n\ndata: three\n\n")
		flush()
		sleep(5*time.Second, done)
	})
	// The handler's own error stops the stream and comes back as is.
	boom := &llm.Error{Provider: "p", Kind: llm.ErrServer, Message: "bad chunk"}
	n := 0
	_, err := Stream(context.Background(), srv.Client(), "p", http.MethodPost, srv.URL, nil, nil, StreamLimits{Idle: time.Second},
		func([]byte) error { n++; return boom })
	if err != boom || n != 1 {
		t.Errorf("handler error: %v after %d events", err, n)
	}
	// Stop ends it early without an error.
	n = 0
	_, err = Stream(context.Background(), srv.Client(), "p", http.MethodPost, srv.URL, nil, nil, StreamLimits{Idle: time.Second},
		func([]byte) error { n++; return Stop() })
	if err != nil || n != 1 {
		t.Errorf("stop: %v after %d events", err, n)
	}
	// The caller cancelling returns the context's error, not a timeout.
	ctx, cancel := context.WithCancel(context.Background())
	_, err = Stream(ctx, srv.Client(), "p", http.MethodPost, srv.URL, nil, nil, StreamLimits{Idle: time.Hour},
		func([]byte) error { cancel(); return nil })
	if !errors.Is(err, context.Canceled) {
		t.Errorf("cancel: %v", err)
	}
	// The caller's deadline is a timeout.
	ctx, cancel = context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	_, err = Stream(ctx, srv.Client(), "p", http.MethodPost, srv.URL, nil, nil, StreamLimits{}, func([]byte) error { return nil })
	if llm.KindOf(err) != llm.ErrTimeout {
		t.Errorf("deadline: %v", err)
	}
}

func TestStreamTransportFailures(t *testing.T) {
	srv := httptest.NewServer(http.NotFoundHandler())
	url := srv.URL
	srv.Close()
	if _, err := Stream(context.Background(), http.DefaultClient, "p", http.MethodPost, url, nil, nil, StreamLimits{}, func([]byte) error { return nil }); llm.KindOf(err) != llm.ErrNetwork {
		t.Errorf("closed server: %v", err)
	}
	if _, err := Stream(context.Background(), http.DefaultClient, "p", http.MethodPost, "http://x", nil, func() {}, StreamLimits{}, nil); err == nil {
		t.Error("unencodable body accepted")
	}
	if _, err := Stream(context.Background(), http.DefaultClient, "p", "BAD METHOD", "http://x", nil, nil, StreamLimits{}, nil); err == nil {
		t.Error("bad method accepted")
	}
}

func TestStreamSizeLimit(t *testing.T) {
	big := strings.Repeat("x", 1<<20)
	srv := sse(t, func(w io.Writer, flush func(), done <-chan struct{}) {
		for range MaxResponseBytes/len(big) + 2 {
			if _, err := io.WriteString(w, "data: "+big+"\n\n"); err != nil {
				return
			}
		}
	})
	_, _, err := collect(t, srv, StreamLimits{})
	var le *llm.Error
	if !errors.As(err, &le) || le.Kind != llm.ErrServer || !strings.Contains(le.Message, "stream larger than") {
		t.Errorf("err %v", err)
	}
}
