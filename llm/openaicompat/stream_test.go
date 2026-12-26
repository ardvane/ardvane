package openaicompat

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/ardvane/ardvane/llm"
)

// streaming serves events as a Chat Completions stream and records the
// request body.
func streaming(t *testing.T, p Preset, status int, events ...string) (*Client, *[]byte) {
	t.Helper()
	var body []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ = io.ReadAll(r.Body)
		if status != 200 {
			w.Header().Set("Retry-After", "3")
			w.WriteHeader(status)
			io.WriteString(w, events[0])
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		for _, e := range events {
			io.WriteString(w, "data: "+e+"\n\n")
		}
		io.WriteString(w, "data: [DONE]\n\n")
	}))
	t.Cleanup(srv.Close)
	c, err := New(p, testKey, WithBaseURL(srv.URL+"/v1"), WithHTTPClient(srv.Client()), WithStreaming(true))
	if err != nil {
		t.Fatal(err)
	}
	return c, &body
}

func hello() llm.Request {
	return llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}}
}

func TestStreamedTextAndUsage(t *testing.T) {
	c, body := streaming(t, DeepSeek(), 200,
		`{"model":"m-1","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}`,
		`{"choices":[{"index":0,"delta":{"reasoning_content":"think "}}]}`,
		`{"choices":[{"index":0,"delta":{"reasoning_content":"hard"}}]}`,
		`{"choices":[{"index":0,"delta":{"content":"Hel"}}]}`,
		`{"choices":[{"index":0,"delta":{"content":"lo!"},"finish_reason":"stop"}]}`,
		`{"choices":[{"index":0,"delta":{},"finish_reason":""}]}`,
		`{"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":7,"prompt_cache_hit_tokens":4,"completion_tokens_details":{"reasoning_tokens":3}}}`,
	)
	resp, err := c.Chat(context.Background(), hello())
	if err != nil {
		t.Fatal(err)
	}
	if resp.Message.Text() != "Hello!" || resp.StopReason != llm.StopEndTurn || resp.Model != "m-1" {
		t.Errorf("reply %+v", resp)
	}
	if resp.Usage.OutputTokens != 7 || resp.Usage.ThinkingTokens != 3 || resp.Usage.CacheReadTokens != 4 || resp.Usage.InputTokens != 8 {
		t.Errorf("usage %+v", resp.Usage)
	}
	var thinking string
	for _, p := range resp.Message.Parts {
		if p.Type == llm.PartThinking {
			thinking = p.Thinking.Text
		}
	}
	if thinking != "think hard" {
		t.Errorf("thinking %q in %+v", thinking, resp.Message.Parts)
	}
	var sent map[string]any
	json.Unmarshal(*body, &sent)
	if sent["stream"] != true || sent["stream_options"].(map[string]any)["include_usage"] != true {
		t.Errorf("request %s", *body)
	}
}

// Tool calls arrive in pieces, two of them interleaved by index; they are
// put back together in index order.
func TestStreamedToolCalls(t *testing.T) {
	c, _ := streaming(t, OpenAI(), 200,
		`{"choices":[{"index":0,"delta":{"role":"assistant","content":null,"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"find_","arguments":""}}]}}]}`,
		`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_b","type":"function","function":{"name":"list_orders","arguments":"{\"cus"}}]}}]}`,
		`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"order","arguments":"{\"order_id\":"}}]}}]}`,
		`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"7}"}},{"index":1,"function":{"arguments":"tomer\":\"c1\"}"}}]}}]}`,
		`{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`,
		`{"choices":[{"index":0,"delta":{},"finish_reason":""}],"usage":{"prompt_tokens":5,"completion_tokens":9}}`,
	)
	resp, err := c.Chat(context.Background(), hello())
	if err != nil {
		t.Fatal(err)
	}
	calls := resp.Message.ToolCalls()
	if resp.StopReason != llm.StopToolUse || len(calls) != 2 ||
		calls[0].ID != "call_a" || calls[0].Name != "find_order" || string(calls[0].Arguments) != `{"order_id":7}` ||
		calls[1].ID != "call_b" || calls[1].Name != "list_orders" || string(calls[1].Arguments) != `{"customer":"c1"}` {
		t.Fatalf("calls %+v (stop %s)", calls, resp.StopReason)
	}
	if resp.Message.Text() != "" {
		t.Errorf("text %q", resp.Message.Text())
	}
}

// Five calls announced out of order still come back in index order.
func TestStreamedToolCallsKeepIndexOrder(t *testing.T) {
	events := []string{}
	for _, i := range []string{"3", "0", "4", "1", "2"} {
		events = append(events, `{"choices":[{"index":0,"delta":{"tool_calls":[{"index":`+i+`,"id":"call_`+i+`","type":"function","function":{"name":"t`+i+`","arguments":"{}"}}]}}]}`)
	}
	events = append(events, `{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`)
	c, _ := streaming(t, OpenAI(), 200, events...)
	resp, err := c.Chat(context.Background(), hello())
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, call := range resp.Message.ToolCalls() {
		names = append(names, call.Name)
	}
	if strings.Join(names, ",") != "t0,t1,t2,t3,t4" {
		t.Errorf("order %v", names)
	}
}

func TestStreamedFailures(t *testing.T) {
	// An error status is decoded as without streaming (rate limit, Retry-After).
	c, _ := streaming(t, OpenAI(), 429, `{"error":{"message":"slow down","type":"rate_limit"}}`)
	_, err := c.Chat(context.Background(), hello())
	var le *llm.Error
	if !errors.As(err, &le) || le.Kind != llm.ErrRateLimit || le.RetryAfter != 3*time.Second {
		t.Errorf("429: %v", err)
	}
	for name, events := range map[string][]string{
		"error event":  {`{"choices":[{"index":0,"delta":{"content":"par"}}]}`, `{"error":{"message":"overloaded mid-reply"}}`},
		"malformed":    {`{"choices":[`},
		"no choices":   {`{"usage":{"prompt_tokens":1}}`},
		"ended early":  {`{"choices":[{"index":0,"delta":{"content":"Half an ans"}}]}`},
		"empty stream": {},
	} {
		c, _ := streaming(t, OpenAI(), 200, events...)
		_, err := c.Chat(context.Background(), hello())
		if llm.KindOf(err) != llm.ErrServer || !llm.IsRetryable(err) {
			t.Errorf("%s: %v", name, err)
		}
	}
	// A truncated reply says so.
	c, _ = streaming(t, OpenAI(), 200, `{"choices":[{"index":0,"delta":{"content":"cut"},"finish_reason":"length"}]}`)
	if resp, err := c.Chat(context.Background(), hello()); err != nil || resp.StopReason != llm.StopMaxTokens {
		t.Errorf("length: %v %+v", err, resp)
	}
}

func TestStreamedStallIsATimeout(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `data: {"choices":[{"index":0,"delta":{"content":"Hel"}}]}`+"\n\n")
		w.(http.Flusher).Flush()
		select {
		case <-r.Context().Done():
		case <-time.After(2 * time.Second):
		}
	}))
	defer srv.Close()
	c, _ := New(OpenAI(), testKey, WithBaseURL(srv.URL), WithHTTPClient(srv.Client()), WithStreaming(true), WithStreamLimits(time.Second, 80*time.Millisecond))
	start := time.Now()
	_, err := c.Chat(context.Background(), hello())
	if llm.KindOf(err) != llm.ErrTimeout || !strings.Contains(err.Error(), "stalled") || time.Since(start) > time.Second {
		t.Errorf("%v after %s", err, time.Since(start))
	}
}

// Without WithStreaming nothing changes: one JSON request, no stream fields.
func TestStreamingIsOffByDefault(t *testing.T) {
	c, got, _ := fake(t, OpenAI(), testKey, 200, okBody, nil)
	if _, err := c.Chat(context.Background(), hello()); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(got.body), "stream") || got.header.Get("Accept") != "application/json" {
		t.Errorf("request %s, accept %q", got.body, got.header.Get("Accept"))
	}
}
