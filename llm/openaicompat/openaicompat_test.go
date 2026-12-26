package openaicompat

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
	method, path string
	header       http.Header
	body         []byte
}

func fake(t *testing.T, p Preset, key string, status int, body string, header map[string]string) (*Client, *captured, *atomic.Int32) {
	t.Helper()
	var got captured
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		b, _ := io.ReadAll(r.Body)
		got = captured{r.Method, r.URL.Path, r.Header.Clone(), b}
		for k, v := range header {
			w.Header().Set(k, v)
		}
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)
	c, err := New(p, key, WithBaseURL(srv.URL+"/v1"), WithHTTPClient(srv.Client()))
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

const okBody = `{"model":"m","choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{}}`

func toolLoopRequest() llm.Request {
	return llm.Request{
		Model:     "gpt-test",
		System:    "Be brief.",
		MaxTokens: 500,
		Tools:     []llm.Tool{{Name: "list_issues", Description: "List issues", InputSchema: json.RawMessage(`{"type":"object"}`)}},
		Messages: []llm.Message{
			llm.UserText("Any open issues?"),
			{Role: llm.RoleAssistant, Parts: []llm.Part{
				llm.ThinkingPart(llm.Thinking{Text: "hidden reasoning"}),
				llm.TextPart("Checking."),
				llm.ToolCallPart(llm.ToolCall{ID: "call_a", Name: "list_issues", Arguments: json.RawMessage(`{"state":"open"}`)}),
				llm.ToolCallPart(llm.ToolCall{ID: "call_b", Name: "list_issues", Arguments: json.RawMessage(`{}`), RawArguments: "{state: closed"}),
			}},
			{Role: llm.RoleTool, Parts: []llm.Part{
				llm.ToolResultPart(llm.ToolResult{CallID: "call_a", Name: "list_issues", Content: "[]"}),
				llm.ToolResultPart(llm.ToolResult{CallID: "call_b", Name: "list_issues", Content: "arguments were not valid JSON", IsError: true}),
			}},
		},
	}
}

func TestChatEncodesRequest(t *testing.T) {
	c, got, _ := fake(t, DeepSeek(), testKey, 200, okBody, nil)
	if _, err := c.Chat(context.Background(), toolLoopRequest()); err != nil {
		t.Fatal(err)
	}
	if got.method != http.MethodPost || got.path != "/v1/chat/completions" {
		t.Errorf("request = %s %s", got.method, got.path)
	}
	if got.header.Get("Authorization") != "Bearer "+testKey {
		t.Errorf("Authorization = %q", got.header.Get("Authorization"))
	}
	jsonEqual(t, got.body, `{
		"model": "gpt-test",
		"max_tokens": 500,
		"tools": [{"type":"function","function":{"name":"list_issues","description":"List issues","parameters":{"type":"object"}}}],
		"messages": [
			{"role":"system","content":"Be brief."},
			{"role":"user","content":"Any open issues?"},
			{"role":"assistant","content":"Checking.","reasoning_content":"hidden reasoning","tool_calls":[
				{"id":"call_a","type":"function","function":{"name":"list_issues","arguments":"{\"state\":\"open\"}"}},
				{"id":"call_b","type":"function","function":{"name":"list_issues","arguments":"{state: closed"}}
			]},
			{"role":"tool","tool_call_id":"call_a","content":"[]"},
			{"role":"tool","tool_call_id":"call_b","content":"Tool error: arguments were not valid JSON"}
		]
	}`)
}

func TestOpenAIPresetUsesMaxCompletionTokens(t *testing.T) {
	c, got, _ := fake(t, OpenAI(), testKey, 200, okBody, nil)
	req := llm.Request{Model: "m", MaxTokens: 100, Messages: []llm.Message{llm.UserText("hi")}}
	if _, err := c.Chat(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	jsonEqual(t, got.body, `{"model":"m","max_completion_tokens":100,"messages":[{"role":"user","content":"hi"}]}`)
}

// Only DeepSeek wants reasoning back; other servers reject or ignore it.
func TestReasoningEchoedOnlyWherePresetAsks(t *testing.T) {
	for _, p := range []Preset{OpenAI(), Qwen(), Ollama()} {
		c, got, _ := fake(t, p, testKey, 200, okBody, nil)
		if _, err := c.Chat(context.Background(), toolLoopRequest()); err != nil {
			t.Fatal(err)
		}
		if strings.Contains(string(got.body), "reasoning_content") || strings.Contains(string(got.body), "hidden reasoning") {
			t.Errorf("%s: reasoning sent back: %s", p.Name, got.body)
		}
	}
}

func TestOllamaNeedsNoKey(t *testing.T) {
	c, got, _ := fake(t, Ollama(), "", 200, okBody, nil)
	if _, err := c.Chat(context.Background(), llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}}); err != nil {
		t.Fatal(err)
	}
	if got.header.Get("Authorization") != "" {
		t.Error("sent an Authorization header without a key")
	}
}

func TestNewValidation(t *testing.T) {
	if _, err := New(OpenAI(), ""); err == nil {
		t.Error("empty key accepted for a provider that needs one")
	}
	if _, err := New(Preset{}, testKey); err == nil {
		t.Error("empty preset accepted")
	}
	for _, p := range []Preset{OpenAI(), DeepSeek(), Qwen(), Ollama()} {
		if p.Name == "" || !strings.HasPrefix(p.BaseURL, "http") {
			t.Errorf("bad preset %+v", p)
		}
	}
}

func TestChatDecodesResponse(t *testing.T) {
	c, _, _ := fake(t, DeepSeek(), testKey, 200, `{
		"model": "deepseek-test",
		"choices": [{"message": {
			"role": "assistant",
			"content": null,
			"reasoning_content": "Think first.",
			"tool_calls": [
				{"id":"call_1","type":"function","function":{"name":"search","arguments":"{ \"q\" : \"go\" }"}},
				{"id":"","type":"function","function":{"name":"search","arguments":"{q: broken"}},
				{"id":"call_3","type":"function","function":{"name":"noargs","arguments":""}}
			]
		}, "finish_reason": "stop"}],
		"usage": {"prompt_tokens":100,"completion_tokens":40,"prompt_cache_hit_tokens":60,"completion_tokens_details":{"reasoning_tokens":25}}
	}`, nil)
	resp, err := c.Chat(context.Background(), llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}})
	if err != nil {
		t.Fatal(err)
	}
	want := llm.Response{
		Model:      "deepseek-test",
		StopReason: llm.StopToolUse, // tool calls win over a reported "stop"
		Usage:      llm.Usage{InputTokens: 40, OutputTokens: 40, CacheReadTokens: 60, ThinkingTokens: 25},
		Message: llm.Message{Role: llm.RoleAssistant, Parts: []llm.Part{
			llm.ThinkingPart(llm.Thinking{Text: "Think first."}),
			llm.ToolCallPart(llm.ToolCall{ID: "call_1", Name: "search", Arguments: json.RawMessage(`{"q":"go"}`)}),
			llm.ToolCallPart(llm.ToolCall{ID: "call_1", Name: "search", Arguments: json.RawMessage(`{}`), RawArguments: "{q: broken"}),
			llm.ToolCallPart(llm.ToolCall{ID: "call_3", Name: "noargs", Arguments: json.RawMessage(`{}`)}),
		}},
	}
	// The second call had no ID: it gets a random, unique one.
	synth := resp.Message.Parts[2].ToolCall.ID
	if !strings.HasPrefix(synth, "call_") || synth == "call_1" || synth == "call_3" {
		t.Errorf("synthesised id %q is not unique", synth)
	}
	want.Message.Parts[2].ToolCall.ID = synth
	if !reflect.DeepEqual(resp, want) {
		t.Errorf("response mismatch\n got: %+v\nwant: %+v", resp, want)
	}
	if err := resp.Message.Validate(); err != nil {
		t.Errorf("decoded message is invalid: %v", err)
	}
}

func TestFinishReasons(t *testing.T) {
	cases := map[string]llm.StopReason{
		"stop": llm.StopEndTurn, "length": llm.StopMaxTokens, "tool_calls": llm.StopToolUse,
		"function_call": llm.StopToolUse, "content_filter": llm.StopRefusal, "weird": llm.StopOther,
	}
	for in, want := range cases {
		w := chatResponse{}
		w.Choices = append(w.Choices, struct {
			Message      chatMessage `json:"message"`
			FinishReason string      `json:"finish_reason"`
		}{Message: chatMessage{Content: ptr("x")}, FinishReason: in})
		if got, _ := decodeResponse(w, "test"); got.StopReason != want {
			t.Errorf("finish %q -> %s, want %s", in, got.StopReason, want)
		}
	}
}

func TestErrorMapping(t *testing.T) {
	cases := []struct {
		name   string
		status int
		body   string
		kind   llm.ErrorKind
	}{
		{"auth", 401, `{"error":{"message":"Incorrect API key","type":"invalid_request_error","code":"invalid_api_key"}}`, llm.ErrAuth},
		{"quota is not a rate limit", 429, `{"error":{"message":"You exceeded your current quota","type":"insufficient_quota","code":"insufficient_quota"}}`, llm.ErrQuota},
		{"credit exhausted", 429, `{"error":{"message":"Credit balance exhausted","code":"credit_balance_exhausted"}}`, llm.ErrQuota},
		{"spend limit", 429, `{"error":{"message":"Project spend limit reached","code":"project_spend_limit_exceeded"}}`, llm.ErrQuota},
		{"rate limit", 429, `{"error":{"message":"Rate limit reached","type":"requests","code":"rate_limit_exceeded"}}`, llm.ErrRateLimit},
		{"context length", 400, `{"error":{"message":"This model's maximum context length is 8192 tokens","code":"context_length_exceeded"}}`, llm.ErrContextLength},
		{"model not found", 404, `{"error":{"message":"The model does not exist","code":"model_not_found"}}`, llm.ErrModelNotFound},
		{"ollama string error", 404, `{"error":"model 'llama9' not found"}`, llm.ErrModelNotFound},
		{"numeric code", 400, `{"error":{"message":"bad","code":400}}`, llm.ErrInvalidRequest},
		{"server", 500, `{"error":{"message":"internal"}}`, llm.ErrServer},
		{"overloaded", 503, `not json`, llm.ErrOverloaded},
		{"payment", 402, `{"error":{"message":"Insufficient Balance"}}`, llm.ErrQuota},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			c, _, _ := fake(t, DeepSeek(), testKey, tc.status, tc.body, map[string]string{"Retry-After": "3"})
			_, err := c.Chat(context.Background(), llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}})
			var e *llm.Error
			if !errors.As(err, &e) {
				t.Fatalf("err = %v, want *llm.Error", err)
			}
			if e.Kind != tc.kind || e.Status != tc.status || e.Provider != "deepseek" {
				t.Errorf("got kind=%s status=%d provider=%s, want %s %d", e.Kind, e.Status, e.Provider, tc.kind, tc.status)
			}
			if e.RetryAfter != 3*time.Second {
				t.Errorf("RetryAfter = %s", e.RetryAfter)
			}
			if strings.Contains(err.Error(), testKey) {
				t.Error("error message contains the API key")
			}
		})
	}
}

func TestNoChoicesAndMalformed(t *testing.T) {
	for _, body := range []string{`{"choices":[]}`, `{oops`} {
		c, _, _ := fake(t, OpenAI(), testKey, 200, body, nil)
		_, err := c.Chat(context.Background(), llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}})
		if llm.KindOf(err) != llm.ErrServer {
			t.Errorf("body %s: err = %v, want server error", body, err)
		}
	}
}

func TestInvalidRequestNeverSent(t *testing.T) {
	c, _, calls := fake(t, OpenAI(), testKey, 200, okBody, nil)
	if _, err := c.Chat(context.Background(), llm.Request{Model: "m"}); err == nil {
		t.Fatal("invalid request accepted")
	}
	if calls.Load() != 0 {
		t.Error("an invalid request reached the network")
	}
}

func TestListModels(t *testing.T) {
	c, got, _ := fake(t, OpenAI(), testKey, 200, `{"object":"list","data":[{"id":"m-1"},{"id":"m-2"}]}`, nil)
	models, err := c.ListModels(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if got.path != "/v1/models" || !reflect.DeepEqual(models, []llm.ModelInfo{{ID: "m-1"}, {ID: "m-2"}}) {
		t.Errorf("path=%s models=%+v", got.path, models)
	}

	c, _, _ = fake(t, OpenAI(), testKey, 401, `{"error":{"message":"bad key","code":"invalid_api_key"}}`, nil)
	if _, err := c.ListModels(context.Background()); llm.KindOf(err) != llm.ErrAuth {
		t.Errorf("err = %v, want auth", err)
	}
}

func TestNetworkFailure(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	url := srv.URL
	srv.Close() // nothing listens any more
	c, _ := New(OpenAI(), testKey, WithBaseURL(url))
	_, err := c.Chat(context.Background(), llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}})
	if llm.KindOf(err) != llm.ErrNetwork || !llm.IsRetryable(err) {
		t.Fatalf("err = %v, want retryable network error", err)
	}
}

func TestStructuredOutputWhereThePresetSupportsIt(t *testing.T) {
	schema := json.RawMessage(`{"type":"object","properties":{"a":{"type":"integer"}}}`)
	req := llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}, Output: &llm.OutputFormat{Name: "my_format", Schema: schema}}
	c, got, _ := fake(t, OpenAI(), testKey, 200, okBody, nil)
	if !c.NativeOutput("m") {
		t.Error("OpenAI preset should report native output")
	}
	if _, err := c.Chat(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	var body struct {
		ResponseFormat json.RawMessage `json:"response_format"`
	}
	json.Unmarshal(got.body, &body)
	jsonEqual(t, body.ResponseFormat, `{"type":"json_schema","json_schema":{"name":"my_format","schema":{"type":"object","properties":{"a":{"type":"integer"}}},"strict":false}}`)

	for _, p := range []Preset{DeepSeek(), Qwen(), Ollama()} {
		c, _, calls := fake(t, p, testKey, 200, okBody, nil)
		_, err := c.Chat(context.Background(), req)
		if c.NativeOutput("m") || llm.KindOf(err) != llm.ErrInvalidRequest || calls.Load() != 0 {
			t.Errorf("%s: native %v, err %v, %d calls", p.Name, c.NativeOutput("m"), err, calls.Load())
		}
	}
	// No output format, no response_format field.
	c, got, _ = fake(t, OpenAI(), testKey, 200, okBody, nil)
	req.Output = nil
	c.Chat(context.Background(), req)
	if strings.Contains(string(got.body), "response_format") {
		t.Errorf("response_format sent without an output format: %s", got.body)
	}
}

func TestDescribeModel(t *testing.T) {
	// Ollama: /api/show next to the /v1 base, without loading the model.
	c, got, _ := fake(t, Ollama(), "", 200, `{"capabilities":["completion","tools","vision"],"model_info":{"llama.context_length":131072}}`, nil)
	info, err := c.DescribeModel(context.Background(), "llama3.2:latest")
	want := llm.ModelInfo{ID: "llama3.2:latest", Capabilities: llm.Capabilities{Tools: llm.Supported, Thinking: llm.Unsupported, ImageInput: llm.Supported}}
	if err != nil || info != want {
		t.Fatalf("%v %+v", err, info)
	}
	if got.method != "POST" || got.path != "/api/show" || string(got.body) != `{"model":"llama3.2:latest"}` {
		t.Errorf("request %s %s %s", got.method, got.path, got.body)
	}
	// A model without tools says so.
	c, _, _ = fake(t, Ollama(), "", 200, `{"capabilities":["completion","thinking"]}`, nil)
	if info, _ := c.DescribeModel(context.Background(), "deepseek-r1"); info.Capabilities.Tools != llm.Unsupported || info.Capabilities.Thinking != llm.Supported {
		t.Errorf("no tools: %+v", info)
	}
	// An old Ollama without the capabilities field: unknown, not "no".
	c, _, _ = fake(t, Ollama(), "", 200, `{"model_info":{}}`, nil)
	if info, _ := c.DescribeModel(context.Background(), "old"); info.Capabilities != (llm.Capabilities{}) {
		t.Errorf("old ollama: %+v", info)
	}
	for status, kind := range map[int]llm.ErrorKind{404: llm.ErrModelNotFound, 500: llm.ErrServer} {
		c, _, _ := fake(t, Ollama(), "", status, `{"error":"model 'nope' not found"}`, nil)
		if _, err := c.DescribeModel(context.Background(), "nope"); llm.KindOf(err) != kind {
			t.Errorf("status %d: %v", status, err)
		}
	}
	c, _, _ = fake(t, Ollama(), "", 200, `{not json`, nil)
	if _, err := c.DescribeModel(context.Background(), "x"); llm.KindOf(err) != llm.ErrServer {
		t.Errorf("malformed: %v", err)
	}
	// Other servers: found in the list, capabilities unknown; or not found.
	c, _, _ = fake(t, OpenAI(), testKey, 200, `{"data":[{"id":"gpt-x"},{"id":"gpt-y"}]}`, nil)
	if info, err := c.DescribeModel(context.Background(), "gpt-y"); err != nil || info != (llm.ModelInfo{ID: "gpt-y"}) {
		t.Errorf("listed: %v %+v", err, info)
	}
	if _, err := c.DescribeModel(context.Background(), "gpt-z"); llm.KindOf(err) != llm.ErrModelNotFound {
		t.Errorf("unlisted: %v", err)
	}
	c, _, _ = fake(t, OpenAI(), testKey, 401, `{"error":{"message":"bad key"}}`, nil)
	if _, err := c.DescribeModel(context.Background(), "gpt-y"); llm.KindOf(err) != llm.ErrAuth {
		t.Errorf("list error: %v", err)
	}
}
