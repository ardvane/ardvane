package openai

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

// streaming serves events as a Responses API stream and records the
// request body.
func streaming(t *testing.T, events ...string) (*Client, *[]byte) {
	t.Helper()
	var body []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		for _, e := range events {
			io.WriteString(w, "event: x\ndata: "+e+"\n\n")
		}
	}))
	t.Cleanup(srv.Close)
	c, err := New(testKey, WithBaseURL(srv.URL+"/v1"), WithHTTPClient(srv.Client()), WithStreaming(true))
	if err != nil {
		t.Fatal(err)
	}
	return c, &body
}

func hello() llm.Request {
	return llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}}
}

func TestStreamedReplyIsReadFromTheTerminalEvent(t *testing.T) {
	c, body := streaming(t,
		`{"type":"response.created","sequence_number":0,"response":{"status":"in_progress","output":[]}}`,
		`{"type":"response.reasoning_text.delta","delta":"think"}`,
		`{"type":"response.output_text.delta","delta":"Hel"}`,
		`{"type":"response.completed","sequence_number":9,"response":{"model":"m-1","status":"completed","output":[{"type":"reasoning","id":"r","content":[{"type":"reasoning_text","text":"think"}],"summary":[]},{"type":"message","content":[{"type":"output_text","text":"Hello!"}]}],"usage":{"input_tokens":12,"output_tokens":7,"output_tokens_details":{"reasoning_tokens":3}}}}`,
		`{"type":"response.output_text.delta","delta":"ignored after the end"}`,
	)
	resp, err := c.Chat(context.Background(), hello())
	if err != nil {
		t.Fatal(err)
	}
	if resp.Message.Text() != "Hello!" || resp.StopReason != llm.StopEndTurn || resp.Model != "m-1" {
		t.Errorf("resp %+v", resp)
	}
	if resp.Usage.ThinkingTokens != 3 || resp.Message.Parts[0].Thinking.Text != "think" {
		t.Errorf("usage %+v parts %+v", resp.Usage, resp.Message.Parts)
	}
	if !strings.Contains(string(*body), `"stream":true`) {
		t.Errorf("request did not ask for a stream: %s", *body)
	}
}

// The reply is complete at the terminal event; a server that keeps the
// connection open after it must not hold the call up.
func TestStreamEndsAtTheTerminalEvent(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `data: {"type":"response.completed","response":{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"done"}]}]}}`+"\n\n")
		w.(http.Flusher).Flush()
		select {
		case <-r.Context().Done():
		case <-time.After(3 * time.Second):
		}
	}))
	defer srv.Close()
	c, _ := New(testKey, WithBaseURL(srv.URL), WithHTTPClient(srv.Client()), WithStreaming(true), WithStreamLimits(time.Second, 5*time.Second))
	start := time.Now()
	resp, err := c.Chat(context.Background(), hello())
	if err != nil || resp.Message.Text() != "done" || time.Since(start) > time.Second {
		t.Errorf("%v %q after %s", err, resp.Message.Text(), time.Since(start))
	}
}

func TestStreamedIncompleteAndFailed(t *testing.T) {
	c, _ := streaming(t, `{"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[]}}`)
	if resp, err := c.Chat(context.Background(), hello()); err != nil || resp.StopReason != llm.StopMaxTokens {
		t.Errorf("incomplete: %v %+v", err, resp)
	}
	c, _ = streaming(t, `{"type":"response.failed","response":{"status":"failed","error":{"message":"boom"}}}`)
	if _, err := c.Chat(context.Background(), hello()); llm.KindOf(err) != llm.ErrServer || !strings.Contains(err.Error(), "boom") {
		t.Errorf("failed: %v", err)
	}
}

func TestStreamFailures(t *testing.T) {
	tests := []struct {
		name   string
		events []string
		want   string
	}{
		{"error event", []string{`{"type":"error","code":"server_error","message":"overloaded"}`}, "stream failed: overloaded"},
		{"ends early", []string{`{"type":"response.output_text.delta","delta":"Hel"}`}, "ended before the reply was complete"},
		{"terminal without response", []string{`{"type":"response.completed"}`}, "without a response"},
		{"malformed event", []string{`{`}, "malformed stream event"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, _ := streaming(t, tt.events...)
			_, err := c.Chat(context.Background(), hello())
			var e *llm.Error
			if !errors.As(err, &e) || e.Kind != llm.ErrServer || !strings.Contains(e.Message, tt.want) {
				t.Errorf("err = %v, want ErrServer containing %q", err, tt.want)
			}
		})
	}
}

func TestStreamedHTTPError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Retry-After", "3")
		w.WriteHeader(http.StatusTooManyRequests)
		io.WriteString(w, `{"error":{"message":"slow down"}}`)
	}))
	defer srv.Close()
	c, _ := New(testKey, WithBaseURL(srv.URL), WithHTTPClient(srv.Client()), WithStreaming(true))
	_, err := c.Chat(context.Background(), hello())
	var e *llm.Error
	if !errors.As(err, &e) || e.Kind != llm.ErrRateLimit || e.RetryAfter != 3*time.Second {
		t.Errorf("err = %v", err)
	}
}

func TestStreamedStallIsATimeout(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `data: {"type":"response.created","response":{"status":"in_progress"}}`+"\n\n")
		w.(http.Flusher).Flush()
		select {
		case <-r.Context().Done():
		case <-time.After(2 * time.Second):
		}
	}))
	defer srv.Close()
	c, _ := New(testKey, WithBaseURL(srv.URL), WithHTTPClient(srv.Client()), WithStreaming(true), WithStreamLimits(time.Second, 80*time.Millisecond))
	start := time.Now()
	_, err := c.Chat(context.Background(), hello())
	if llm.KindOf(err) != llm.ErrTimeout || !strings.Contains(err.Error(), "stalled") || time.Since(start) > time.Second {
		t.Errorf("%v after %s", err, time.Since(start))
	}
}

// Without WithStreaming the request has no stream field.
func TestStreamingIsOffByDefault(t *testing.T) {
	c, got := fake(t, 200, okBody)
	if _, err := c.Chat(context.Background(), hello()); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(got.body), "stream") {
		t.Errorf("request %s", got.body)
	}
}
