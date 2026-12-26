package anthropic

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ardvane/ardvane/llm"
)

const testKey = "test-key-not-real"

type captured struct {
	method, path, query string
	header              http.Header
	body                []byte
}

// fake serves one canned reply per request and records what it received.
func fake(t *testing.T, status int, body string, header map[string]string) (*Client, *captured, *atomic.Int32) {
	t.Helper()
	var got captured
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		b, _ := io.ReadAll(r.Body)
		got = captured{r.Method, r.URL.Path, r.URL.RawQuery, r.Header.Clone(), b}
		for k, v := range header {
			w.Header().Set(k, v)
		}
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)
	c, err := New(testKey, WithBaseURL(srv.URL), WithHTTPClient(srv.Client()))
	if err != nil {
		t.Fatal(err)
	}
	return c, &got, &calls
}

func jsonEqual(t *testing.T, got []byte, want string) {
	t.Helper()
	var g, w any
	if err := json.Unmarshal(got, &g); err != nil {
		t.Fatalf("got invalid JSON: %v\n%s", err, got)
	}
	if err := json.Unmarshal([]byte(want), &w); err != nil {
		t.Fatalf("want invalid JSON: %v", err)
	}
	if !reflect.DeepEqual(g, w) {
		t.Errorf("JSON mismatch\n got: %s\nwant: %s", got, want)
	}
}

func toolLoopRequest() llm.Request {
	temp := 0.2
	return llm.Request{
		Model:       "claude-test",
		System:      "Be brief.",
		Temperature: &temp,
		Tools:       []llm.Tool{{Name: "list_issues", Description: "List issues", InputSchema: json.RawMessage(`{"type":"object","properties":{"state":{"type":"string"}}}`)}},
		Messages: []llm.Message{
			llm.UserText("Any open issues?"),
			{Role: llm.RoleAssistant, Parts: []llm.Part{
				llm.ThinkingPart(llm.Thinking{Text: "Check the tracker.", Signature: "sig-1"}),
				llm.ThinkingPart(llm.Thinking{Signature: "enc-1", Redacted: true}),
				llm.ThinkingPart(llm.Thinking{Signature: "sig-omitted"}), // display "omitted": text is empty
				llm.TextPart("Checking."),
				llm.ToolCallPart(llm.ToolCall{ID: "toolu_1", Name: "list_issues", Arguments: json.RawMessage(`{"state":"open"}`)}),
			}},
			{Role: llm.RoleTool, Parts: []llm.Part{llm.ToolResultPart(llm.ToolResult{CallID: "toolu_1", Name: "list_issues", Content: "[]", IsError: false})}},
			llm.UserText("Thanks."),
		},
	}
}

func TestChatEncodesRequest(t *testing.T) {
	c, got, _ := fake(t, 200, `{"model":"claude-test","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{}}`, nil)
	if _, err := c.Chat(context.Background(), toolLoopRequest()); err != nil {
		t.Fatal(err)
	}
	if got.method != http.MethodPost || got.path != "/v1/messages" {
		t.Errorf("request = %s %s", got.method, got.path)
	}
	if got.header.Get("x-api-key") != testKey || got.header.Get("anthropic-version") != APIVersion {
		t.Errorf("auth headers = %v", got.header)
	}
	jsonEqual(t, got.body, `{
		"model": "claude-test",
		"max_tokens": 4096,
		"system": "Be brief.",
		"temperature": 0.2,
		"tools": [{"name":"list_issues","description":"List issues","input_schema":{"type":"object","properties":{"state":{"type":"string"}}}}],
		"messages": [
			{"role":"user","content":[{"type":"text","text":"Any open issues?"}]},
			{"role":"assistant","content":[
				{"type":"thinking","thinking":"Check the tracker.","signature":"sig-1"},
				{"type":"redacted_thinking","data":"enc-1"},
				{"type":"thinking","thinking":"","signature":"sig-omitted"},
				{"type":"text","text":"Checking."},
				{"type":"tool_use","id":"toolu_1","name":"list_issues","input":{"state":"open"}}
			]},
			{"role":"user","content":[
				{"type":"tool_result","tool_use_id":"toolu_1","content":"[]"},
				{"type":"text","text":"Thanks."}
			]}
		]
	}`)
}

func TestChatDecodesResponse(t *testing.T) {
	c, _, _ := fake(t, 200, `{
		"model": "claude-test-20260101",
		"content": [
			{"type":"thinking","thinking":"Need data.","signature":"sig-2"},
			{"type":"redacted_thinking","data":"enc-2"},
			{"type":"text","text":"Let me check."},
			{"type":"tool_use","id":"toolu_9","name":"list_issues","input":null},
			{"type":"server_tool_use","id":"x","name":"web_search","input":{}}
		],
		"stop_reason": "tool_use",
		"usage": {"input_tokens":10,"output_tokens":20,"cache_creation_input_tokens":30,"cache_read_input_tokens":40}
	}`, nil)
	resp, err := c.Chat(context.Background(), llm.Request{Model: "claude-test", Messages: []llm.Message{llm.UserText("hi")}})
	if err != nil {
		t.Fatal(err)
	}
	want := llm.Response{
		Model:      "claude-test-20260101",
		StopReason: llm.StopToolUse,
		Usage:      llm.Usage{InputTokens: 10, OutputTokens: 20, CacheWriteTokens: 30, CacheReadTokens: 40},
		Message: llm.Message{Role: llm.RoleAssistant, Parts: []llm.Part{
			llm.ThinkingPart(llm.Thinking{Text: "Need data.", Signature: "sig-2"}),
			llm.ThinkingPart(llm.Thinking{Signature: "enc-2", Redacted: true}),
			llm.TextPart("Let me check."),
			llm.ToolCallPart(llm.ToolCall{ID: "toolu_9", Name: "list_issues", Arguments: json.RawMessage(`{}`)}),
		}},
	}
	if !reflect.DeepEqual(resp, want) {
		t.Errorf("response mismatch\n got: %+v\nwant: %+v", resp, want)
	}
	if err := resp.Message.Validate(); err != nil {
		t.Errorf("decoded message is invalid: %v", err)
	}
}

func TestStopReasons(t *testing.T) {
	cases := map[string]llm.StopReason{
		"end_turn": llm.StopEndTurn, "stop_sequence": llm.StopEndTurn, "tool_use": llm.StopToolUse,
		"max_tokens": llm.StopMaxTokens, "model_context_window_exceeded": llm.StopMaxTokens, "refusal": llm.StopRefusal, "pause_turn": llm.StopOther, "": llm.StopOther,
	}
	for in, want := range cases {
		if got := stopReason(in); got != want {
			t.Errorf("stopReason(%q) = %s, want %s", in, got, want)
		}
	}
}

func TestErrorMapping(t *testing.T) {
	cases := []struct {
		name   string
		status int
		body   string
		header map[string]string
		kind   llm.ErrorKind
		retry  time.Duration
	}{
		{"auth", 401, `{"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}`, nil, llm.ErrAuth, 0},
		{"permission", 403, `{"type":"error","error":{"type":"permission_error","message":"no access"}}`, nil, llm.ErrAuth, 0},
		{"not found", 404, `{"type":"error","error":{"type":"not_found_error","message":"model: claude-x"}}`, nil, llm.ErrModelNotFound, 0},
		{"rate limit", 429, `{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}`, map[string]string{"Retry-After": "7"}, llm.ErrRateLimit, 7 * time.Second},
		{"spend cap", 429, `{"type":"error","error":{"type":"rate_limit_error","message":"spend limit reached","details":{"error_code":"enforced_spend_limit_reached"}}}`, nil, llm.ErrQuota, 0},
		{"overloaded", 529, `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`, nil, llm.ErrOverloaded, 0},
		{"server", 500, `{"type":"error","error":{"type":"api_error","message":"oops"}}`, nil, llm.ErrServer, 0},
		{"invalid", 400, `{"type":"error","error":{"type":"invalid_request_error","message":"messages: bad"}}`, nil, llm.ErrInvalidRequest, 0},
		{"too long", 400, `{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 300000 tokens > 200000 maximum"}}`, nil, llm.ErrContextLength, 0},
		{"credit", 400, `{"type":"error","error":{"type":"invalid_request_error","message":"Your credit balance is too low"}}`, nil, llm.ErrQuota, 0},
		{"billing", 402, `{"type":"error","error":{"type":"billing_error","message":"payment required"}}`, nil, llm.ErrQuota, 0},
		{"not json", 502, `<html>bad gateway</html>`, nil, llm.ErrServer, 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			c, _, _ := fake(t, tc.status, tc.body, tc.header)
			_, err := c.Chat(context.Background(), llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}})
			var e *llm.Error
			if !errors.As(err, &e) {
				t.Fatalf("err = %v, want *llm.Error", err)
			}
			if e.Kind != tc.kind || e.Status != tc.status || e.RetryAfter != tc.retry {
				t.Errorf("got kind=%s status=%d retry=%s, want %s %d %s", e.Kind, e.Status, e.RetryAfter, tc.kind, tc.status, tc.retry)
			}
			if strings.Contains(err.Error(), testKey) {
				t.Error("error message contains the API key")
			}
		})
	}
}

func TestMalformedResponse(t *testing.T) {
	c, _, _ := fake(t, 200, `{not json`, nil)
	_, err := c.Chat(context.Background(), llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}})
	if llm.KindOf(err) != llm.ErrServer {
		t.Fatalf("err = %v, want server error", err)
	}
}

func TestInvalidRequestNeverSent(t *testing.T) {
	c, _, calls := fake(t, 200, `{}`, nil)
	_, err := c.Chat(context.Background(), llm.Request{Messages: []llm.Message{llm.UserText("hi")}})
	if err == nil || !strings.Contains(err.Error(), "no model") {
		t.Fatalf("err = %v, want missing model", err)
	}
	if calls.Load() != 0 {
		t.Error("an invalid request reached the network")
	}
}

func TestNewRequiresKey(t *testing.T) {
	if _, err := New("  "); err == nil {
		t.Fatal("empty key accepted")
	}
	// No format check: any non-empty key is accepted, because formats change.
	if _, err := New("any-format-at-all"); err != nil {
		t.Fatal(err)
	}
}

func TestListModelsPaginates(t *testing.T) {
	var page atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("x-api-key") != testKey {
			w.WriteHeader(401)
			return
		}
		if page.Add(1) == 1 {
			if r.URL.Query().Get("after_id") != "" {
				t.Error("first page sent after_id")
			}
			_, _ = io.WriteString(w, `{"data":[{"id":"claude-a","display_name":"A"}],"has_more":true,"last_id":"claude-a"}`)
			return
		}
		if r.URL.Query().Get("after_id") != "claude-a" {
			t.Errorf("second page after_id = %q", r.URL.Query().Get("after_id"))
		}
		_, _ = io.WriteString(w, `{"data":[{"id":"claude-b","display_name":"B"}],"has_more":false,"last_id":"claude-b"}`)
	}))
	defer srv.Close()
	c, _ := New(testKey, WithBaseURL(srv.URL))
	models, err := c.ListModels(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	tools := llm.Capabilities{Tools: llm.Supported}
	want := []llm.ModelInfo{{ID: "claude-a", DisplayName: "A", Capabilities: tools}, {ID: "claude-b", DisplayName: "B", Capabilities: tools}}
	if !reflect.DeepEqual(models, want) {
		t.Errorf("models = %+v", models)
	}
}

func TestListModelsError(t *testing.T) {
	c, _, _ := fake(t, 401, `{"type":"error","error":{"type":"authentication_error","message":"bad key"}}`, nil)
	if _, err := c.ListModels(context.Background()); llm.KindOf(err) != llm.ErrAuth {
		t.Fatalf("err = %v, want auth", err)
	}
}

func TestDeadlineAndCancel(t *testing.T) {
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-release:
		case <-r.Context().Done():
		}
	}))
	defer srv.Close()
	defer close(release)
	c, _ := New(testKey, WithBaseURL(srv.URL))
	req := llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}}

	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	start := time.Now()
	_, err := c.Chat(ctx, req)
	if llm.KindOf(err) != llm.ErrTimeout {
		t.Fatalf("err = %v, want timeout", err)
	}
	if time.Since(start) > 2*time.Second {
		t.Error("deadline was not honoured promptly")
	}

	ctx, cancel = context.WithCancel(context.Background())
	cancel()
	if _, err := c.Chat(ctx, req); !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
}

// The Models API's capability flags and limits become ModelInfo; flags it
// leaves out stay unknown.
func TestDescribeModelReadsCapabilities(t *testing.T) {
	c, got, _ := fake(t, 200, `{"id":"claude-x","display_name":"X","max_input_tokens":200000,"max_tokens":64000,
	 "capabilities":{"structured_outputs":{"supported":true},"thinking":{"supported":false,"types":{}},"image_input":{"supported":true},"batch":{"supported":true}}}`, nil)
	info, err := c.DescribeModel(context.Background(), "claude-x")
	if err != nil {
		t.Fatal(err)
	}
	want := llm.ModelInfo{ID: "claude-x", DisplayName: "X", InputTokenLimit: 200000, OutputTokenLimit: 64000, Capabilities: llm.Capabilities{
		Tools: llm.Supported, StructuredOutput: llm.Supported, Thinking: llm.Unsupported, ImageInput: llm.Supported}}
	if info != want {
		t.Errorf("info %+v", info)
	}
	if got.method != "GET" || got.path != "/v1/models/claude-x" || got.header.Get("x-api-key") != testKey {
		t.Errorf("request %s %s", got.method, got.path)
	}
	for status, kind := range map[int]llm.ErrorKind{404: llm.ErrModelNotFound, 200: llm.ErrServer} {
		body := `{"type":"error","error":{"type":"not_found_error","message":"model: claude-nope"}}`
		if status == 200 {
			body = `{not json`
		}
		c, _, _ := fake(t, status, body, nil)
		if _, err := c.DescribeModel(context.Background(), "claude-nope"); llm.KindOf(err) != kind {
			t.Errorf("status %d: %v", status, err)
		}
	}
}
