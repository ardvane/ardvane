package anthropic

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

// streaming serves raw SSE text as a Messages API stream and records the
// request body.
func streaming(t *testing.T, status int, raw string) (*Client, *[]byte) {
	t.Helper()
	var body []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ = io.ReadAll(r.Body)
		if status != 200 {
			w.WriteHeader(status)
		}
		io.WriteString(w, raw)
	}))
	t.Cleanup(srv.Close)
	c, err := New(testKey, WithBaseURL(srv.URL), WithHTTPClient(srv.Client()), WithStreaming(true))
	if err != nil {
		t.Fatal(err)
	}
	return c, &body
}

func ev(name, data string) string { return "event: " + name + "\ndata: " + data + "\n\n" }

func hello() llm.Request {
	return llm.Request{Model: "claude-test", Messages: []llm.Message{llm.UserText("hi")}}
}

// The docs' basic example: text in deltas, a ping, cumulative usage.
func TestStreamedText(t *testing.T) {
	c, body := streaming(t, 200,
		ev("message_start", `{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"model":"claude-test-1","stop_reason":null,"usage":{"input_tokens":25,"output_tokens":1,"cache_read_input_tokens":10,"cache_creation_input_tokens":3}}}`)+
			ev("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`)+
			ev("ping", `{"type":"ping"}`)+
			ev("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}`)+
			ev("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"!"}}`)+
			ev("content_block_stop", `{"type":"content_block_stop","index":0}`)+
			ev("some_future_event", `{"type":"some_future_event","anything":true}`)+
			ev("message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":15}}`)+
			ev("message_stop", `{"type":"message_stop"}`))
	resp, err := c.Chat(context.Background(), hello())
	if err != nil {
		t.Fatal(err)
	}
	if resp.Message.Text() != "Hello!" || resp.StopReason != llm.StopEndTurn || resp.Model != "claude-test-1" {
		t.Errorf("reply %q %s %s", resp.Message.Text(), resp.StopReason, resp.Model)
	}
	if resp.Usage != (llm.Usage{InputTokens: 25, OutputTokens: 15, CacheReadTokens: 10, CacheWriteTokens: 3}) {
		t.Errorf("usage %+v", resp.Usage)
	}
	var sent map[string]any
	json.Unmarshal(*body, &sent)
	if sent["stream"] != true {
		t.Errorf("request %s", *body)
	}
}

// The docs' tool example: text, then a tool_use whose input arrives as
// partial JSON; and a thinking block with its signature, kept for the next
// turn.
func TestStreamedThinkingAndToolUse(t *testing.T) {
	c, body := streaming(t, 200,
		ev("message_start", `{"type":"message_start","message":{"model":"claude-test","usage":{"input_tokens":472,"output_tokens":2},"content":[]}}`)+
			ev("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}`)+
			ev("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":""}}`)+
			ev("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Need the "}}`)+
			ev("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"weather."}}`)+
			ev("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"EqQB-sig"}}`)+
			ev("content_block_stop", `{"type":"content_block_stop","index":0}`)+
			ev("content_block_start", `{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}`)+
			ev("content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Okay, checking:"}}`)+
			ev("content_block_stop", `{"type":"content_block_stop","index":1}`)+
			ev("content_block_start", `{"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_01","name":"get_weather","input":{}}}`)+
			ev("content_block_delta", `{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":""}}`)+
			ev("content_block_delta", `{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"location\":"}}`)+
			ev("content_block_delta", `{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":" \"San Francisco, CA\"}"}}`)+
			ev("content_block_stop", `{"type":"content_block_stop","index":2}`)+
			ev("content_block_start", `{"type":"content_block_start","index":3,"content_block":{"type":"tool_use","id":"toolu_02","name":"get_time","input":{}}}`)+
			ev("content_block_delta", `{"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":""}}`)+
			ev("content_block_stop", `{"type":"content_block_stop","index":3}`)+
			ev("message_delta", `{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":80}}`)+
			ev("message_delta", `{"type":"message_delta","delta":{},"usage":{"output_tokens":89}}`)+
			ev("message_stop", `{"type":"message_stop"}`))
	resp, err := c.Chat(context.Background(), hello())
	if err != nil {
		t.Fatal(err)
	}
	calls := resp.Message.ToolCalls()
	if resp.StopReason != llm.StopToolUse || len(calls) != 2 || calls[0].ID != "toolu_01" || string(calls[0].Arguments) != `{"location":"San Francisco, CA"}` ||
		calls[1].Name != "get_time" || string(calls[1].Arguments) != `{}` || resp.Message.Text() != "Okay, checking:" {
		t.Fatalf("reply %+v (stop %s)", resp.Message.Parts, resp.StopReason)
	}
	var thinking llm.Part
	for _, p := range resp.Message.Parts {
		if p.Type == llm.PartThinking {
			thinking = p
		}
	}
	if thinking.Thinking == nil || thinking.Thinking.Text != "Need the weather." || thinking.Thinking.Signature != "EqQB-sig" {
		t.Errorf("thinking %+v", thinking.Thinking)
	}
	// Sent back next turn, the thinking block and its signature are intact.
	next := hello()
	next.Messages = append(next.Messages, resp.Message, llm.Message{Role: llm.RoleTool, Parts: []llm.Part{
		llm.ToolResultPart(llm.ToolResult{CallID: "toolu_01", Name: "get_weather", Content: "sunny"}),
		llm.ToolResultPart(llm.ToolResult{CallID: "toolu_02", Name: "get_time", Content: "noon"})}})
	c.Chat(context.Background(), next)
	if !strings.Contains(string(*body), `"signature":"EqQB-sig"`) || !strings.Contains(string(*body), `"thinking":"Need the weather."`) {
		t.Errorf("thinking not sent back: %s", *body)
	}
}

func TestStreamedFailures(t *testing.T) {
	start := ev("message_start", `{"type":"message_start","message":{"model":"m","usage":{"input_tokens":1}}}`)
	// An error event maps like the same HTTP error.
	c, _ := streaming(t, 200, start+ev("error", `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`))
	_, err := c.Chat(context.Background(), hello())
	var le *llm.Error
	if !errors.As(err, &le) || le.Kind != llm.ErrOverloaded || le.Status != 200 || !llm.IsRetryable(err) {
		t.Errorf("overloaded event: %v", err)
	}
	c, _ = streaming(t, 200, start+ev("error", `{"type":"error","error":{"type":"some_new_error","message":"?"}}`))
	if _, err := c.Chat(context.Background(), hello()); llm.KindOf(err) != llm.ErrServer {
		t.Errorf("unknown error event: %v", err)
	}
	// An HTTP error status is decoded as without streaming.
	c, _ = streaming(t, 429, `{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}`)
	if _, err := c.Chat(context.Background(), hello()); llm.KindOf(err) != llm.ErrRateLimit {
		t.Errorf("429: %v", err)
	}
	for name, raw := range map[string]string{
		"ended early": start + ev("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`) +
			ev("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Half an ans"}}`),
		"malformed":    start + "data: {not json\n\n",
		"orphan delta": start + ev("content_block_delta", `{"type":"content_block_delta","index":3,"delta":{"type":"text_delta","text":"x"}}`),
		"blocks skipped": start + ev("content_block_start", `{"type":"content_block_start","index":2,"content_block":{"type":"text","text":""}}`) +
			ev("message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn"}}`) + ev("message_stop", `{"type":"message_stop"}`),
		"missing a block": start + ev("content_block_start", `{"type":"content_block_start","index":0}`),
	} {
		c, _ := streaming(t, 200, raw)
		_, err := c.Chat(context.Background(), hello())
		if llm.KindOf(err) != llm.ErrServer || !llm.IsRetryable(err) {
			t.Errorf("%s: %v", name, err)
		}
	}
	// A reply cut by max_tokens is complete as a stream, and says so.
	c, _ = streaming(t, 200, start+ev("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":"cut"}}`)+
		ev("message_delta", `{"type":"message_delta","delta":{"stop_reason":"max_tokens"}}`)+ev("message_stop", `{"type":"message_stop"}`))
	if resp, err := c.Chat(context.Background(), hello()); err != nil || resp.StopReason != llm.StopMaxTokens {
		t.Errorf("max tokens: %v %+v", err, resp)
	}
}

func TestStreamedStallAndPings(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		f := w.(http.Flusher)
		io.WriteString(w, ev("message_start", `{"type":"message_start","message":{"model":"m","usage":{}}}`))
		f.Flush()
		// Pings keep a thinking model's stream alive past the idle limit...
		for range 4 {
			time.Sleep(50 * time.Millisecond)
			io.WriteString(w, ev("ping", `{"type":"ping"}`))
			f.Flush()
		}
		if r.Header.Get("X-Stall") == "" {
			io.WriteString(w, ev("message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn"}}`)+ev("message_stop", `{"type":"message_stop"}`))
			return
		}
		// ...but silence is a stall.
		select {
		case <-r.Context().Done():
		case <-time.After(2 * time.Second):
		}
	}))
	defer srv.Close()
	c, _ := New(testKey, WithBaseURL(srv.URL), WithHTTPClient(srv.Client()), WithStreaming(true), WithStreamLimits(time.Second, 120*time.Millisecond))
	if resp, err := c.Chat(context.Background(), hello()); err != nil || resp.StopReason != llm.StopEndTurn {
		t.Fatalf("pings: %v %+v", err, resp)
	}
	stall := &http.Client{Transport: headerTransport{srv.Client().Transport}}
	c, _ = New(testKey, WithBaseURL(srv.URL), WithHTTPClient(stall), WithStreaming(true), WithStreamLimits(time.Second, 120*time.Millisecond))
	start := time.Now()
	_, err := c.Chat(context.Background(), hello())
	if llm.KindOf(err) != llm.ErrTimeout || !strings.Contains(err.Error(), "stalled") || time.Since(start) > time.Second {
		t.Errorf("stall: %v after %s", err, time.Since(start))
	}
}

type headerTransport struct{ rt http.RoundTripper }

func (h headerTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	r = r.Clone(r.Context())
	r.Header.Set("X-Stall", "1")
	return h.rt.RoundTrip(r)
}

// Without WithStreaming nothing changes.
func TestStreamingIsOffByDefault(t *testing.T) {
	c, got, _ := fake(t, 200, `{"model":"m","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{}}`, nil)
	if _, err := c.Chat(context.Background(), hello()); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(got.body), `"stream"`) {
		t.Errorf("request %s", got.body)
	}
}
