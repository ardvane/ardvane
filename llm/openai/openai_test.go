package openai

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/ardvane/ardvane/llm"
)

const testKey = "test-key-not-real"

type captured struct {
	method, path string
	header       http.Header
	body         []byte
}

func fake(t *testing.T, status int, body string, opts ...Option) (*Client, *captured) {
	t.Helper()
	var got captured
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		got = captured{r.Method, r.URL.Path, r.Header.Clone(), b}
		if strings.HasPrefix(body, "event:") || strings.HasPrefix(body, "data:") {
			w.Header().Set("Content-Type", "text/event-stream")
		}
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)
	c, err := New(testKey, append([]Option{WithBaseURL(srv.URL + "/v1"), WithHTTPClient(srv.Client())}, opts...)...)
	if err != nil {
		t.Fatal(err)
	}
	return c, &got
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

// An OpenAI-style reasoning item: summary text and encrypted content.
const openAIReasoning = `{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"Plan: list issues."}],"encrypted_content":"opaque=="}`

const okBody = `{"model":"m","status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}],"usage":{}}`

func TestRequestEncoding(t *testing.T) {
	temp := 0.2
	req := llm.Request{
		Model: "gpt-test", System: "Be brief.", MaxTokens: 500, Temperature: &temp, Effort: llm.EffortHigh,
		Tools: []llm.Tool{{Name: "list_issues", Description: "List issues", InputSchema: json.RawMessage(`{"type":"object"}`)}},
		Messages: []llm.Message{
			llm.UserText("Any open issues?"),
			{Role: llm.RoleAssistant, Parts: []llm.Part{
				llm.ThinkingPart(llm.Thinking{Text: "Plan: list issues.", Signature: openAIReasoning}),
				llm.ThinkingPart(llm.Thinking{Text: "from another provider", Signature: "c2ln"}),
				llm.ThinkingPart(llm.Thinking{Text: "no signature"}),
				llm.TextPart("Checking."),
				llm.ToolCallPart(llm.ToolCall{ID: "call_a", Name: "list_issues", Arguments: json.RawMessage(`{"state":"open"}`)}),
				llm.ToolCallPart(llm.ToolCall{ID: "call_b", Name: "list_issues", Arguments: json.RawMessage(`{}`), RawArguments: "{state: closed"}),
				llm.ToolCallPart(llm.ToolCall{ID: "call_c", Name: "list_issues"}),
			}},
			{Role: llm.RoleTool, Parts: []llm.Part{
				llm.ToolResultPart(llm.ToolResult{CallID: "call_a", Name: "list_issues", Content: "[]"}),
				llm.ToolResultPart(llm.ToolResult{CallID: "call_b", Name: "list_issues", Content: "bad arguments", IsError: true}),
				llm.ToolResultPart(llm.ToolResult{CallID: "call_c", Name: "list_issues", Content: "[]"}),
			}},
			{Role: llm.RoleAssistant, Parts: []llm.Part{llm.TextPart("None "), llm.TextPart("open.")}},
			{Role: llm.RoleAssistant, Parts: []llm.Part{llm.ThinkingPart(llm.Thinking{Text: "dropped"})}},
		},
	}
	c, got := fake(t, 200, okBody)
	if _, err := c.Chat(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	if got.method != http.MethodPost || got.path != "/v1/responses" {
		t.Errorf("sent %s %s", got.method, got.path)
	}
	if h := got.header.Get("Authorization"); h != "Bearer "+testKey {
		t.Errorf("Authorization = %q", h)
	}
	jsonEqual(t, got.body, `{
		"model":"gpt-test","instructions":"Be brief.","max_output_tokens":500,"temperature":0.2,
		"reasoning":{"effort":"high"},
		"store":false,
		"tools":[{"type":"function","name":"list_issues","description":"List issues","parameters":{"type":"object"},"strict":false}],
		"input":[
			{"role":"user","content":"Any open issues?"},
			`+openAIReasoning+`,
			{"role":"assistant","content":"Checking."},
			{"type":"function_call","call_id":"call_a","name":"list_issues","arguments":"{\"state\":\"open\"}"},
			{"type":"function_call","call_id":"call_b","name":"list_issues","arguments":"{state: closed"},
			{"type":"function_call","call_id":"call_c","name":"list_issues","arguments":"{}"},
			{"type":"function_call_output","call_id":"call_a","output":"[]"},
			{"type":"function_call_output","call_id":"call_b","output":"Tool error: bad arguments"},
			{"type":"function_call_output","call_id":"call_c","output":"[]"},
			{"role":"assistant","content":"None open."}
		]}`)
}

// Text written before a reasoning item goes before it, and only reasoning
// items from this API are sent back.
func TestAssistantItemsKeepTheirOrder(t *testing.T) {
	c, got := fake(t, 200, okBody)
	req := llm.Request{Model: "m", Messages: []llm.Message{
		llm.UserText("hi"),
		{Role: llm.RoleAssistant, Parts: []llm.Part{
			llm.TextPart("Let me check."),
			llm.ThinkingPart(llm.Thinking{Signature: `{"type":"reasoning","id":"rs_2","summary":[]}`}),
			llm.ThinkingPart(llm.Thinking{Text: "JSON, but not a reasoning item", Signature: `{"type":"thinking","signature":"x"}`}),
			llm.ToolCallPart(llm.ToolCall{ID: "c1", Name: "f", Arguments: json.RawMessage(`{}`)}),
		}},
		{Role: llm.RoleTool, Parts: []llm.Part{llm.ToolResultPart(llm.ToolResult{CallID: "c1", Name: "f", Content: "ok"})}},
	}}
	if _, err := c.Chat(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	jsonEqual(t, got.body, `{"model":"m","store":false,"input":[
		{"role":"user","content":"hi"},
		{"role":"assistant","content":"Let me check."},
		{"type":"reasoning","id":"rs_2","summary":[]},
		{"type":"function_call","call_id":"c1","name":"f","arguments":"{}"},
		{"type":"function_call_output","call_id":"c1","output":"ok"}]}`)
}

func TestMinimalRequestOmitsOptionalFields(t *testing.T) {
	c, got := fake(t, 200, okBody)
	if _, err := c.Chat(context.Background(), llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}}); err != nil {
		t.Fatal(err)
	}
	jsonEqual(t, got.body, `{"model":"m","store":false,"input":[{"role":"user","content":"hi"}]}`)
}

func TestStructuredOutputUsesTextFormat(t *testing.T) {
	c, got := fake(t, 200, okBody)
	req := llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")},
		Output: &llm.OutputFormat{Name: "answer", Schema: json.RawMessage(`{"type":"object"}`)}}
	if _, err := c.Chat(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	jsonEqual(t, got.body, `{"model":"m","store":false,"input":[{"role":"user","content":"hi"}],
		"text":{"format":{"type":"json_schema","name":"answer","schema":{"type":"object"},"strict":false}}}`)
}

func TestDecodeGroqToolCallReply(t *testing.T) {
	body := `{"model":"openai/gpt-oss-20b","status":"completed","output":[
		{"type": "reasoning", "id": "resp_r", "status": "completed",
		 "content": [{"type": "reasoning_text", "text": "Must call "}, {"type": "reasoning_text", "text": "add."}], "summary": []},
		{"type":"function_call","id":"fc_1","status":"completed","call_id":"fc_1","name":"add","arguments":"{\"a\": 17, \"b\": 25}"}],
		"usage":{"input_tokens":140,"input_tokens_details":{"cached_tokens":40},"output_tokens":33,"output_tokens_details":{"reasoning_tokens":7}}}`
	c, _ := fake(t, 200, body, WithName("groq"))
	resp, err := c.Chat(context.Background(), llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}})
	if err != nil {
		t.Fatal(err)
	}
	if resp.StopReason != llm.StopToolUse || resp.Model != "openai/gpt-oss-20b" {
		t.Errorf("stop %q model %q", resp.StopReason, resp.Model)
	}
	want := llm.Usage{InputTokens: 100, OutputTokens: 33, CacheReadTokens: 40, ThinkingTokens: 7}
	if resp.Usage != want {
		t.Errorf("usage %+v, want %+v", resp.Usage, want)
	}
	parts := resp.Message.Parts
	if len(parts) != 2 || parts[0].Type != llm.PartThinking || parts[1].Type != llm.PartToolCall {
		t.Fatalf("parts %+v", parts)
	}
	th := parts[0].Thinking
	if th.Text != "Must call add." || th.Redacted {
		t.Errorf("thinking %+v", th)
	}
	if th.Signature != `{"type":"reasoning","id":"resp_r","status":"completed","content":[{"type":"reasoning_text","text":"Must call "},{"type":"reasoning_text","text":"add."}],"summary":[]}` {
		t.Errorf("signature should be the compacted item, got %s", th.Signature)
	}
	call := parts[1].ToolCall
	if call.ID != "fc_1" || call.Name != "add" || string(call.Arguments) != `{"a":17,"b":25}` {
		t.Errorf("call %+v", call)
	}
}

func TestReasoningItemRoundTripsUnchanged(t *testing.T) {
	item := `{"type":"reasoning","id":"rs_9","summary":[],"encrypted_content":"abc=="}`
	body := `{"status":"completed","output":[` + item + `,{"type":"message","content":[{"type":"output_text","text":"done"}]}]}`
	c, got := fake(t, 200, body)
	resp, err := c.Chat(context.Background(), llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}})
	if err != nil {
		t.Fatal(err)
	}
	th := resp.Message.Parts[0].Thinking
	if !th.Redacted || th.Text != "" || th.Signature != item {
		t.Fatalf("thinking %+v", th)
	}
	if _, err := c.Chat(context.Background(), llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi"), resp.Message, llm.UserText("again")}}); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(got.body), item) {
		t.Errorf("reasoning item not sent back byte for byte:\n%s", got.body)
	}
}

func TestSummaryTextBecomesThinkingText(t *testing.T) {
	body := `{"status":"completed","output":[{"type":"reasoning","id":"rs","summary":[{"type":"summary_text","text":"One."},{"type":"summary_text","text":"Two."}],"encrypted_content":"x"}]}`
	c, _ := fake(t, 200, body)
	resp, err := c.Chat(context.Background(), llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}})
	if err != nil {
		t.Fatal(err)
	}
	if th := resp.Message.Parts[0].Thinking; th.Text != "One.\n\nTwo." || th.Redacted {
		t.Errorf("thinking %+v", th)
	}
}

func TestStopReasons(t *testing.T) {
	msg := `{"type":"message","content":[{"type":"output_text","text":"x"}]}`
	call := `{"type":"function_call","call_id":"c","name":"f","arguments":"{}"}`
	tests := []struct {
		name, body string
		want       llm.StopReason
	}{
		{"end turn", `{"status":"completed","output":[` + msg + `]}`, llm.StopEndTurn},
		{"tool use", `{"status":"completed","output":[` + msg + `,` + call + `]}`, llm.StopToolUse},
		{"refusal part", `{"status":"completed","output":[{"type":"message","content":[{"type":"refusal","refusal":"no"}]}]}`, llm.StopRefusal},
		{"max tokens", `{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[` + call + `]}`, llm.StopMaxTokens},
		{"content filter", `{"status":"incomplete","incomplete_details":{"reason":"content_filter"},"output":[]}`, llm.StopRefusal},
		{"other incomplete", `{"status":"incomplete","incomplete_details":{"reason":"max_messages"},"output":[]}`, llm.StopOther},
		{"incomplete without details", `{"status":"incomplete","output":[]}`, llm.StopOther},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, _ := fake(t, 200, tt.body)
			resp, err := c.Chat(context.Background(), llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}})
			if err != nil {
				t.Fatal(err)
			}
			if resp.StopReason != tt.want {
				t.Errorf("stop %q, want %q", resp.StopReason, tt.want)
			}
		})
	}
	c, _ := fake(t, 200, `{"status":"completed","output":[{"type":"message","content":[{"type":"refusal","refusal":"I can't help."}]}]}`)
	resp, _ := c.Chat(context.Background(), llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}})
	if resp.Message.Text() != "I can't help." {
		t.Errorf("refusal text %q", resp.Message.Text())
	}
}

func TestBadRepliesAreServerErrors(t *testing.T) {
	tests := []struct{ name, body, want string }{
		{"failed", `{"status":"failed","error":{"code":"server_error","message":"boom"}}`, "the response failed: boom"},
		{"failed without detail", `{"status":"failed"}`, "the response failed"},
		{"queued", `{"status":"queued"}`, `unexpected response status "queued"`},
		{"not JSON", `<html>`, "malformed response"},
		{"bad item", `{"status":"completed","output":[{"type":7}]}`, "malformed output item"},
		{"call without name", `{"status":"completed","output":[{"type":"function_call","call_id":"c","arguments":"{}"}]}`, "tool call without a name"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, _ := fake(t, 200, tt.body)
			_, err := c.Chat(context.Background(), llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}})
			var e *llm.Error
			if !errors.As(err, &e) || e.Kind != llm.ErrServer || !strings.Contains(e.Message, tt.want) {
				t.Errorf("err = %v, want ErrServer containing %q", err, tt.want)
			}
		})
	}
}

func TestErrorStatuses(t *testing.T) {
	tests := []struct {
		status int
		body   string
		want   llm.ErrorKind
	}{
		{429, `{"error":{"code":"insufficient_quota","message":"no credit"}}`, llm.ErrQuota},
		{429, `{"error":{"message":"slow down","type":"rate_limit"}}`, llm.ErrRateLimit},
		{401, `{"error":{"code":"invalid_api_key","message":"bad key"}}`, llm.ErrAuth},
		{400, `{"error":{"message":"Field 'reasoning.summary' is not supported","type":"invalid_request_error"}}`, llm.ErrInvalidRequest},
		{404, `{"error":{"code":"model_not_found","message":"no model"}}`, llm.ErrModelNotFound},
	}
	for _, tt := range tests {
		c, _ := fake(t, tt.status, tt.body, WithName("groq"))
		_, err := c.Chat(context.Background(), llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}})
		var e *llm.Error
		if !errors.As(err, &e) || e.Kind != tt.want || e.Provider != "groq" {
			t.Errorf("%d %s: err = %v, want kind %s from groq", tt.status, tt.body, err, tt.want)
		}
	}
}

func TestInvalidRequestIsRefusedBeforeSending(t *testing.T) {
	c, got := fake(t, 200, okBody)
	if _, err := c.Chat(context.Background(), llm.Request{Model: "m"}); err == nil {
		t.Fatal("want an error for a request without messages")
	}
	if got.body != nil {
		t.Error("request was sent")
	}
}

func TestNew(t *testing.T) {
	if _, err := New(" "); err == nil {
		t.Error("empty key accepted")
	}
	if _, err := New(testKey, WithName("")); err == nil {
		t.Error("empty name accepted")
	}
	if _, err := New(testKey, WithBaseURL("")); err == nil {
		t.Error("empty base URL accepted")
	}
	c, err := New(testKey, WithBaseURL(GroqBaseURL+"/"), WithName("groq"))
	if err != nil || c.baseURL != GroqBaseURL || c.name != "groq" {
		t.Errorf("New = %+v, %v", c, err)
	}
	if !c.NativeOutput("any") {
		t.Error("NativeOutput should be true")
	}
}

func TestListModels(t *testing.T) {
	c, got := fake(t, 200, `{"data":[{"id":"a"},{"id":"b"}]}`)
	models, err := c.ListModels(context.Background())
	if err != nil || len(models) != 2 || models[1].ID != "b" || got.path != "/v1/models" {
		t.Errorf("models %+v, err %v, path %s", models, err, got.path)
	}
	c, _ = fake(t, 401, `{"error":{"code":"invalid_api_key","message":"x"}}`)
	if _, err := c.ListModels(context.Background()); llm.KindOf(err) != llm.ErrAuth {
		t.Errorf("err = %v", err)
	}
	c, _ = fake(t, 200, `[`)
	if _, err := c.ListModels(context.Background()); llm.KindOf(err) != llm.ErrServer {
		t.Errorf("err = %v", err)
	}
}
