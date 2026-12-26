package gemini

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

// streaming serves events as a streamGenerateContent SSE stream and records
// the request.
func streaming(t *testing.T, status int, events ...string) (*Client, *captured) {
	t.Helper()
	var got captured
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		got = captured{r.Method, r.URL.Path, r.URL.RawQuery, r.Header.Clone(), b}
		if status != 200 {
			w.WriteHeader(status)
			io.WriteString(w, events[0])
			return
		}
		for _, e := range events {
			io.WriteString(w, "data: "+e+"\r\n\r\n")
		}
	}))
	t.Cleanup(srv.Close)
	c, err := New(testKey, WithBaseURL(srv.URL+"/v1beta"), WithHTTPClient(srv.Client()), WithStreaming(true))
	if err != nil {
		t.Fatal(err)
	}
	return c, &got
}

func TestStreamedReplyKeepsPartsAndSignatures(t *testing.T) {
	c, got := streaming(t, 200,
		`{"candidates":[{"content":{"role":"model","parts":[{"text":"Let me ","thought":true}]}}],"usageMetadata":{"promptTokenCount":20}}`,
		`{"candidates":[{"content":{"role":"model","parts":[{"text":"check.","thought":true}]}}]}`,
		`{"candidates":[{"content":{"role":"model","parts":[{"text":"","thoughtSignature":"sig-1"}]}}]}`,
		`{"candidates":[{"content":{"role":"model","parts":[{"text":"Order 7 "}]}}]}`,
		`{"candidates":[{"content":{"role":"model","parts":[{"text":"shipped."}]},"finishReason":"STOP"}]}`,
		`{"candidates":[{"content":{"role":"model","parts":[]}}],"usageMetadata":{"promptTokenCount":20,"candidatesTokenCount":9,"thoughtsTokenCount":4,"cachedContentTokenCount":5},"modelVersion":"gemini-x-001"}`,
	)
	resp, err := c.Chat(context.Background(), simpleRequest())
	if err != nil {
		t.Fatal(err)
	}
	if resp.Message.Text() != "Order 7 shipped." || resp.StopReason != llm.StopEndTurn || resp.Model != "gemini-x-001" {
		t.Errorf("reply %q %s %s", resp.Message.Text(), resp.StopReason, resp.Model)
	}
	if resp.Usage.CacheReadTokens != 5 || resp.Usage.InputTokens != 15 || resp.Usage.ThinkingTokens != 4 {
		t.Errorf("usage %+v", resp.Usage)
	}
	if got.path != "/v1beta/models/gemini-test:streamGenerateContent" || got.rawQuery != "alt=sse" || got.header.Get("x-goog-api-key") != testKey {
		t.Errorf("request %s?%s", got.path, got.rawQuery)
	}
	// Sent back next turn, the signature is still there.
	next := simpleRequest()
	next.Messages = append(next.Messages, resp.Message, llm.UserText("thanks"))
	if _, err := c.Chat(context.Background(), next); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(got.body), `"thoughtSignature":"sig-1"`) {
		t.Errorf("signature lost: %s", got.body)
	}
}

func TestStreamedFunctionCall(t *testing.T) {
	c, got := streaming(t, 200,
		`{"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"find_order","args":{"order_id":7}},"thoughtSignature":"sig-call"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":2}}`,
	)
	resp, err := c.Chat(context.Background(), simpleRequest())
	if err != nil {
		t.Fatal(err)
	}
	calls := resp.Message.ToolCalls()
	if len(calls) != 1 || calls[0].Name != "find_order" || string(calls[0].Arguments) != `{"order_id":7}` || resp.StopReason != llm.StopToolUse {
		t.Fatalf("%+v %s", calls, resp.StopReason)
	}
	next := simpleRequest()
	next.Messages = append(next.Messages, resp.Message, llm.Message{Role: llm.RoleTool, Parts: []llm.Part{
		llm.ToolResultPart(llm.ToolResult{CallID: calls[0].ID, Name: calls[0].Name, Content: "shipped"})}})
	c.Chat(context.Background(), next)
	if !strings.Contains(string(got.body), `"thoughtSignature":"sig-call"`) {
		t.Errorf("signature lost: %s", got.body)
	}
}

func TestStreamedFailures(t *testing.T) {
	c, _ := streaming(t, 429, `{"error":{"code":429,"message":"quota","status":"RESOURCE_EXHAUSTED"}}`)
	if _, err := c.Chat(context.Background(), simpleRequest()); llm.KindOf(err) != llm.ErrRateLimit {
		t.Errorf("429: %v", err)
	}
	c, _ = streaming(t, 200, `{"candidates":[{"content":{"role":"model","parts":[{"text":"Half an ans"}]}}]}`)
	if _, err := c.Chat(context.Background(), simpleRequest()); llm.KindOf(err) != llm.ErrServer || !strings.Contains(err.Error(), "ended before") {
		t.Errorf("ended early: %v", err)
	}
	c, _ = streaming(t, 200, `{"candidates":[`)
	if _, err := c.Chat(context.Background(), simpleRequest()); llm.KindOf(err) != llm.ErrServer {
		t.Errorf("malformed: %v", err)
	}
	// A blocked prompt comes as feedback without candidates.
	c, _ = streaming(t, 200, `{"promptFeedback":{"blockReason":"SAFETY"},"usageMetadata":{"promptTokenCount":4}}`)
	resp, err := c.Chat(context.Background(), simpleRequest())
	if err != nil || resp.StopReason != llm.StopRefusal {
		t.Errorf("blocked: %v %+v", err, resp)
	}
	c, _ = streaming(t, 200, `{"candidates":[{"content":{"role":"model","parts":[{"text":"cut"}]},"finishReason":"MAX_TOKENS"}]}`)
	if resp, err := c.Chat(context.Background(), simpleRequest()); err != nil || resp.StopReason != llm.StopMaxTokens {
		t.Errorf("max tokens: %v %+v", err, resp)
	}
}

func TestStreamedStallIsATimeout(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Hel"}]}}]}`+"\n\n")
		w.(http.Flusher).Flush()
		select {
		case <-r.Context().Done():
		case <-time.After(2 * time.Second):
		}
	}))
	defer srv.Close()
	c, _ := New(testKey, WithBaseURL(srv.URL), WithHTTPClient(srv.Client()), WithStreaming(true), WithStreamLimits(time.Second, 80*time.Millisecond))
	start := time.Now()
	_, err := c.Chat(context.Background(), simpleRequest())
	var le *llm.Error
	if !errors.As(err, &le) || le.Kind != llm.ErrTimeout || !strings.Contains(le.Message, "stalled") || time.Since(start) > time.Second {
		t.Errorf("%v after %s", err, time.Since(start))
	}
}
