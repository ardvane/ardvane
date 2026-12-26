package gemini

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
	method, path, rawQuery string
	header                 http.Header
	body                   []byte
}

func fake(t *testing.T, status int, body string) (*Client, *captured, *atomic.Int32) {
	t.Helper()
	var got captured
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		b, _ := io.ReadAll(r.Body)
		got = captured{r.Method, r.URL.Path, r.URL.RawQuery, r.Header.Clone(), b}
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)
	c, err := New(testKey, WithBaseURL(srv.URL+"/v1beta"), WithHTTPClient(srv.Client()))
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

const okBody = `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`

func simpleRequest() llm.Request {
	return llm.Request{Model: "gemini-test", Messages: []llm.Message{llm.UserText("hi")}}
}

// Lesson: the key goes in the x-goog-api-key header, never the URL (URLs end
// up in logs and error messages).
func TestKeyInHeaderNeverInURL(t *testing.T) {
	c, got, _ := fake(t, 200, okBody)
	if _, err := c.Chat(context.Background(), simpleRequest()); err != nil {
		t.Fatal(err)
	}
	if got.header.Get("x-goog-api-key") != testKey {
		t.Error("key not sent in x-goog-api-key")
	}
	if strings.Contains(got.rawQuery, testKey) || strings.Contains(got.path, testKey) {
		t.Error("key leaked into the URL")
	}
	if got.path != "/v1beta/models/gemini-test:generateContent" {
		t.Errorf("path = %s", got.path)
	}
}

// Lesson: no key-prefix gating; Gemini has changed key formats before.
func TestAnyNonEmptyKeyAccepted(t *testing.T) {
	if _, err := New("whatever-format"); err != nil {
		t.Fatal(err)
	}
	if _, err := New(""); err == nil {
		t.Fatal("empty key accepted")
	}
}

func TestModelsPrefixIsAccepted(t *testing.T) {
	c, got, _ := fake(t, 200, okBody)
	req := simpleRequest()
	req.Model = "models/gemini-test"
	if _, err := c.Chat(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	if got.path != "/v1beta/models/gemini-test:generateContent" {
		t.Errorf("path = %s", got.path)
	}
}

// Lesson: Gemini 3 needs each functionCall's thought signature sent back in
// the tool loop, and tool schemas must not carry $schema/additionalProperties.
// A step Gemini didn't write has no signed call; Gemini 3 refuses it unless
// the first call carries Google's stand-in signature. Steps Gemini wrote
// are left as they are.
func TestForeignToolCallsGetTheStandInSignature(t *testing.T) {
	c, got, _ := fake(t, 200, okBody)
	call := func(id, sig string) llm.Part {
		return llm.ToolCallPart(llm.ToolCall{ID: id, Name: "f", Arguments: json.RawMessage(`{}`), Signature: sig})
	}
	req := llm.Request{Model: "gemini-test", Messages: []llm.Message{
		llm.UserText("go"),
		{Role: llm.RoleAssistant, Parts: []llm.Part{llm.TextPart("Two calls."), call("a", ""), call("b", "")}},
		{Role: llm.RoleTool, Parts: []llm.Part{
			llm.ToolResultPart(llm.ToolResult{CallID: "a", Name: "f", Content: "1"}),
			llm.ToolResultPart(llm.ToolResult{CallID: "b", Name: "f", Content: "2"}),
		}},
		{Role: llm.RoleAssistant, Parts: []llm.Part{call("c", "real-sig"), call("d", "")}},
		{Role: llm.RoleTool, Parts: []llm.Part{
			llm.ToolResultPart(llm.ToolResult{CallID: "c", Name: "f", Content: "3"}),
			llm.ToolResultPart(llm.ToolResult{CallID: "d", Name: "f", Content: "4"}),
		}},
	}}
	if _, err := c.Chat(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	var w struct {
		Contents []struct {
			Parts []struct {
				FunctionCall *struct {
					Name string `json:"name"`
				} `json:"functionCall"`
				ThoughtSignature string `json:"thoughtSignature"`
			} `json:"parts"`
		} `json:"contents"`
	}
	if err := json.Unmarshal(got.body, &w); err != nil {
		t.Fatal(err)
	}
	var sigs []string
	for _, c := range w.Contents {
		for _, p := range c.Parts {
			if p.FunctionCall != nil {
				sigs = append(sigs, p.ThoughtSignature)
			}
		}
	}
	want := []string{"skip_thought_signature_validator", "", "real-sig", ""}
	if !reflect.DeepEqual(sigs, want) {
		t.Errorf("call signatures %q, want %q", sigs, want)
	}
}

func TestChatEncodesToolLoop(t *testing.T) {
	c, got, _ := fake(t, 200, okBody)
	temp := 0.5
	req := llm.Request{
		Model:       "gemini-test",
		System:      "Be brief.",
		MaxTokens:   256,
		Temperature: &temp,
		Tools: []llm.Tool{{Name: "list_issues", Description: "List issues", InputSchema: json.RawMessage(`{
			"$schema":"https://json-schema.org/draft/2020-12/schema",
			"type":"object",
			"additionalProperties":false,
			"properties":{"state":{"type":"string","enum":["open","closed"]}},
			"required":["state"]
		}`)}},
		Messages: []llm.Message{
			llm.UserText("Any open issues?"),
			{Role: llm.RoleAssistant, Parts: []llm.Part{
				llm.ThinkingPart(llm.Thinking{Text: "Check the tracker.", Signature: "sig-thought"}),
				llm.ThinkingPart(llm.Thinking{Signature: "sig-only", Redacted: true}),
				llm.TextPart("Checking."),
				llm.ToolCallPart(llm.ToolCall{ID: "gemini-call-abc", Name: "list_issues", Arguments: json.RawMessage(`{"state":"open"}`), Signature: "sig-call"}),
				llm.ToolCallPart(llm.ToolCall{ID: "real-id-7", Name: "list_issues", Arguments: json.RawMessage(`{"state":"closed"}`)}),
			}},
			{Role: llm.RoleTool, Parts: []llm.Part{
				llm.ToolResultPart(llm.ToolResult{CallID: "gemini-call-abc", Name: "list_issues", Content: "[]"}),
				llm.ToolResultPart(llm.ToolResult{CallID: "real-id-7", Name: "list_issues", Content: "tracker down", IsError: true}),
			}},
			llm.UserText("Thanks."),
		},
	}
	if _, err := c.Chat(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	jsonEqual(t, got.body, `{
		"systemInstruction": {"parts":[{"text":"Be brief."}]},
		"generationConfig": {"maxOutputTokens":256,"temperature":0.5},
		"tools": [{"functionDeclarations":[{"name":"list_issues","description":"List issues","parameters":{
			"type":"object",
			"properties":{"state":{"type":"string","enum":["open","closed"]}},
			"required":["state"]
		}}]}],
		"contents": [
			{"role":"user","parts":[{"text":"Any open issues?"}]},
			{"role":"model","parts":[
				{"text":"Check the tracker.","thought":true,"thoughtSignature":"sig-thought"},
				{"text":"","thoughtSignature":"sig-only"},
				{"text":"Checking."},
				{"functionCall":{"name":"list_issues","args":{"state":"open"}},"thoughtSignature":"sig-call"},
				{"functionCall":{"id":"real-id-7","name":"list_issues","args":{"state":"closed"}}}
			]},
			{"role":"user","parts":[
				{"functionResponse":{"name":"list_issues","response":{"content":"[]"}}},
				{"functionResponse":{"id":"real-id-7","name":"list_issues","response":{"error":"tracker down"}}},
				{"text":"Thanks."}
			]}
		]
	}`)
}

func TestChatDecodesResponse(t *testing.T) {
	c, _, _ := fake(t, 200, `{
		"candidates": [{"content": {"role":"model","parts":[
			{"text":"Thinking it over.","thought":true,"thoughtSignature":"sig-t"},
			{"text":"Here you go.","thoughtSignature":"sig-text"},
			{"functionCall":{"name":"list_issues","args":{"state":"open"}},"thoughtSignature":"sig-c"},
			{"functionCall":{"id":"fc-2","name":"noargs"}}
		]}, "finishReason":"STOP"}],
		"usageMetadata": {"promptTokenCount":100,"cachedContentTokenCount":30,"candidatesTokenCount":20,"thoughtsTokenCount":15},
		"modelVersion": "gemini-test-001"
	}`)
	resp, err := c.Chat(context.Background(), simpleRequest())
	if err != nil {
		t.Fatal(err)
	}
	parts := resp.Message.Parts
	if len(parts) != 5 {
		t.Fatalf("got %d parts: %+v", len(parts), parts)
	}
	if !reflect.DeepEqual(parts[0], llm.ThinkingPart(llm.Thinking{Text: "Thinking it over.", Signature: "sig-t"})) ||
		!reflect.DeepEqual(parts[1], llm.ThinkingPart(llm.Thinking{Signature: "sig-text", Redacted: true})) ||
		!reflect.DeepEqual(parts[2], llm.TextPart("Here you go.")) {
		t.Errorf("thinking/text parts = %+v", parts[:3])
	}
	c1, c2 := parts[3].ToolCall, parts[4].ToolCall
	if !strings.HasPrefix(c1.ID, syntheticIDPrefix) || c1.Signature != "sig-c" || string(c1.Arguments) != `{"state":"open"}` {
		t.Errorf("first call = %+v", c1)
	}
	if c2.ID != "fc-2" || string(c2.Arguments) != `{}` {
		t.Errorf("second call = %+v", c2)
	}
	if resp.StopReason != llm.StopToolUse {
		t.Errorf("StopReason = %s, want tool_use (Gemini says STOP with calls)", resp.StopReason)
	}
	wantUsage := llm.Usage{InputTokens: 70, CacheReadTokens: 30, OutputTokens: 35, ThinkingTokens: 15}
	if resp.Usage != wantUsage || resp.Model != "gemini-test-001" {
		t.Errorf("usage=%+v model=%s", resp.Usage, resp.Model)
	}
	if err := resp.Message.Validate(); err != nil {
		t.Errorf("decoded message is invalid: %v", err)
	}
}

// Round trip: a decoded reply, sent back as history, carries the same
// signatures (the bug that broke Gemini 3 tool loops).
func TestSignaturesSurviveRoundTrip(t *testing.T) {
	reply := `{"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"t","args":{}},"thoughtSignature":"sig-keep"}]},"finishReason":"STOP"}]}`
	c, got, _ := fake(t, 200, reply)
	resp, err := c.Chat(context.Background(), simpleRequest())
	if err != nil {
		t.Fatal(err)
	}
	call := resp.Message.ToolCalls()[0]
	next := simpleRequest()
	next.Messages = append(next.Messages, resp.Message, llm.Message{Role: llm.RoleTool, Parts: []llm.Part{
		llm.ToolResultPart(llm.ToolResult{CallID: call.ID, Name: call.Name, Content: "done"}),
	}})
	if _, err := c.Chat(context.Background(), next); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(got.body), `"thoughtSignature":"sig-keep"`) {
		t.Errorf("signature not sent back: %s", got.body)
	}
	if strings.Contains(string(got.body), syntheticIDPrefix) {
		t.Errorf("synthetic call id sent to the API: %s", got.body)
	}
}

func TestFinishReasonsAndBlocks(t *testing.T) {
	for reason, want := range map[string]llm.StopReason{
		"STOP": llm.StopEndTurn, "MAX_TOKENS": llm.StopMaxTokens, "SAFETY": llm.StopRefusal,
		"PROHIBITED_CONTENT": llm.StopRefusal, "MALFORMED_FUNCTION_CALL": llm.StopOther,
	} {
		c, _, _ := fake(t, 200, `{"candidates":[{"content":{"parts":[{"text":"x"}]},"finishReason":"`+reason+`"}]}`)
		resp, err := c.Chat(context.Background(), simpleRequest())
		if err != nil || resp.StopReason != want {
			t.Errorf("%s -> %s, %v; want %s", reason, resp.StopReason, err, want)
		}
	}

	c, _, _ := fake(t, 200, `{"promptFeedback":{"blockReason":"SAFETY"}}`)
	resp, err := c.Chat(context.Background(), simpleRequest())
	if err != nil || resp.StopReason != llm.StopRefusal || resp.Model != "gemini-test" {
		t.Errorf("blocked prompt = %+v, %v", resp, err)
	}

	c, _, _ = fake(t, 200, `{}`)
	if _, err := c.Chat(context.Background(), simpleRequest()); llm.KindOf(err) != llm.ErrServer {
		t.Errorf("empty response err = %v, want server", err)
	}
	c, _, _ = fake(t, 200, `{bad`)
	if _, err := c.Chat(context.Background(), simpleRequest()); llm.KindOf(err) != llm.ErrServer {
		t.Errorf("malformed response err = %v, want server", err)
	}
}

func TestErrorMapping(t *testing.T) {
	cases := []struct {
		name   string
		status int
		body   string
		kind   llm.ErrorKind
		retry  time.Duration
	}{
		{"invalid key", 400, `{"error":{"code":400,"message":"API key not valid.","status":"INVALID_ARGUMENT","details":[{"@type":"type.googleapis.com/google.rpc.ErrorInfo","reason":"API_KEY_INVALID"}]}}`, llm.ErrAuth, 0},
		{"permission", 403, `{"error":{"code":403,"message":"denied","status":"PERMISSION_DENIED"}}`, llm.ErrAuth, 0},
		{"retired model", 404, `{"error":{"code":404,"message":"This model models/gemini-old is no longer available to new users.","status":"NOT_FOUND"}}`, llm.ErrModelNotFound, 0},
		{"quota", 429, `{"error":{"code":429,"message":"Quota exceeded","status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"31s"}]}}`, llm.ErrRateLimit, 31 * time.Second},
		{"overloaded", 503, `{"error":{"code":503,"message":"The model is overloaded.","status":"UNAVAILABLE"}}`, llm.ErrOverloaded, 0},
		{"deadline", 504, `{"error":{"code":504,"message":"Deadline expired","status":"DEADLINE_EXCEEDED"}}`, llm.ErrTimeout, 0},
		{"internal", 500, `{"error":{"code":500,"message":"Internal error","status":"INTERNAL"}}`, llm.ErrServer, 0},
		{"too long", 400, `{"error":{"code":400,"message":"The input token count (2000000) exceeds the maximum number of tokens allowed (1048576).","status":"INVALID_ARGUMENT"}}`, llm.ErrContextLength, 0},
		{"bad schema", 400, `{"error":{"code":400,"message":"Invalid JSON payload","status":"INVALID_ARGUMENT"}}`, llm.ErrInvalidRequest, 0},
		{"not json", 502, `upstream error`, llm.ErrServer, 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			c, _, _ := fake(t, tc.status, tc.body)
			_, err := c.Chat(context.Background(), simpleRequest())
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

func TestInvalidRequestNeverSent(t *testing.T) {
	c, _, calls := fake(t, 200, okBody)
	if _, err := c.Chat(context.Background(), llm.Request{Model: "m"}); err == nil {
		t.Fatal("invalid request accepted")
	}
	if calls.Load() != 0 {
		t.Error("an invalid request reached the network")
	}
}

func TestListModelsFiltersAndPaginates(t *testing.T) {
	var page atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("x-goog-api-key") != testKey || strings.Contains(r.URL.RawQuery, testKey) {
			w.WriteHeader(401)
			return
		}
		if page.Add(1) == 1 {
			_, _ = io.WriteString(w, `{"models":[
				{"name":"models/gemini-a","displayName":"A","inputTokenLimit":1000,"outputTokenLimit":100,"supportedGenerationMethods":["generateContent","countTokens"]},
				{"name":"models/embed-x","supportedGenerationMethods":["embedContent"]}
			],"nextPageToken":"p2"}`)
			return
		}
		if r.URL.Query().Get("pageToken") != "p2" {
			t.Errorf("pageToken = %q", r.URL.Query().Get("pageToken"))
		}
		_, _ = io.WriteString(w, `{"models":[{"name":"models/gemini-b","supportedGenerationMethods":["generateContent"]}]}`)
	}))
	defer srv.Close()
	c, _ := New(testKey, WithBaseURL(srv.URL))
	models, err := c.ListModels(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	want := []llm.ModelInfo{{ID: "gemini-a", DisplayName: "A", InputTokenLimit: 1000, OutputTokenLimit: 100}, {ID: "gemini-b"}}
	if !reflect.DeepEqual(models, want) {
		t.Errorf("models = %+v", models)
	}

	c, _, _ = fake(t, 403, `{"error":{"code":403,"message":"denied","status":"PERMISSION_DENIED"}}`)
	if _, err := c.ListModels(context.Background()); llm.KindOf(err) != llm.ErrAuth {
		t.Errorf("err = %v, want auth", err)
	}
}

func TestStructuredOutputIsSentAsResponseJSONSchema(t *testing.T) {
	c, got, _ := fake(t, 200, okBody)
	if !c.NativeOutput("any") {
		t.Error("NativeOutput false")
	}
	req := simpleRequest()
	req.Output = &llm.OutputFormat{Name: "x", Schema: json.RawMessage(`{"$schema":"s","$id":"i","type":"object","properties":{"a":{"type":"integer","minimum":1}}}`)}
	if _, err := c.Chat(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	var body struct {
		GenerationConfig json.RawMessage `json:"generationConfig"`
	}
	json.Unmarshal(got.body, &body)
	jsonEqual(t, body.GenerationConfig, `{"responseMimeType":"application/json","responseJsonSchema":{"type":"object","properties":{"a":{"type":"integer","minimum":1}}}}`)
}

func TestDescribeModel(t *testing.T) {
	c, got, _ := fake(t, 200, `{"name":"models/gemini-x","displayName":"X","inputTokenLimit":1048576,"outputTokenLimit":65536,"thinking":true,"supportedGenerationMethods":["generateContent"]}`)
	info, err := c.DescribeModel(context.Background(), "models/gemini-x")
	want := llm.ModelInfo{ID: "gemini-x", DisplayName: "X", InputTokenLimit: 1048576, OutputTokenLimit: 65536, Capabilities: llm.Capabilities{Thinking: llm.Supported}}
	if err != nil || info != want {
		t.Fatalf("%v %+v", err, info)
	}
	if got.method != "GET" || got.path != "/v1beta/models/gemini-x" || strings.Contains(got.rawQuery, testKey) {
		t.Errorf("request %s %s?%s", got.method, got.path, got.rawQuery)
	}
	// No thinking field: unknown, not "no".
	c, _, _ = fake(t, 200, `{"name":"models/old","thinking":false}`)
	if info, _ := c.DescribeModel(context.Background(), "old"); info.Capabilities.Thinking != llm.Unsupported {
		t.Errorf("thinking false: %+v", info)
	}
	c, _, _ = fake(t, 200, `{"name":"models/plain"}`)
	if info, _ := c.DescribeModel(context.Background(), "plain"); info.Capabilities.Thinking != llm.SupportUnknown {
		t.Errorf("thinking absent: %+v", info)
	}
	for status, kind := range map[int]llm.ErrorKind{404: llm.ErrModelNotFound, 200: llm.ErrServer} {
		body := `{"error":{"code":404,"message":"models/nope is not found","status":"NOT_FOUND"}}`
		if status == 200 {
			body = `{not json`
		}
		c, _, _ := fake(t, status, body)
		if _, err := c.DescribeModel(context.Background(), "nope"); llm.KindOf(err) != kind {
			t.Errorf("status %d: %v", status, err)
		}
	}
}
