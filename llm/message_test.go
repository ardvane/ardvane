package llm

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"
)

func call(id, name string) ToolCall {
	return ToolCall{ID: id, Name: name, Arguments: json.RawMessage(`{}`)}
}

func TestPartValidate(t *testing.T) {
	c := call("c1", "search")
	cases := []struct {
		name    string
		part    Part
		wantErr string
	}{
		{"text", TextPart("hi"), ""},
		{"empty text is allowed", TextPart(""), ""},
		{"tool call", ToolCallPart(c), ""},
		{"tool call without arguments", ToolCallPart(ToolCall{ID: "c", Name: "t"}), ""},
		{"tool result", ToolResultPart(ToolResult{CallID: "c1", Name: "search"}), ""},
		{"thinking", ThinkingPart(Thinking{Text: "hmm"}), ""},
		{"unknown type", Part{Type: "image"}, "unknown part type"},
		{"text with tool call", Part{Type: PartText, ToolCall: &c}, "text part must not"},
		{"tool call missing payload", Part{Type: PartToolCall}, "must set only tool_call"},
		{"tool call with text", Part{Type: PartToolCall, ToolCall: &c, Text: "x"}, "must set only tool_call"},
		{"tool call missing id", ToolCallPart(ToolCall{Name: "t"}), "needs an id"},
		{"tool call array arguments", ToolCallPart(ToolCall{ID: "c", Name: "t", Arguments: json.RawMessage(`[1]`)}), "must be a JSON object"},
		{"tool call null arguments", ToolCallPart(ToolCall{ID: "c", Name: "t", Arguments: json.RawMessage(`null`)}), "must be a JSON object"},
		{"tool result missing name", ToolResultPart(ToolResult{CallID: "c1"}), "needs a call_id and a name"},
		{"thinking with tool result", Part{Type: PartThinking, Thinking: &Thinking{}, ToolResult: &ToolResult{}}, "must set only thinking"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			checkErr(t, tc.part.Validate(), tc.wantErr)
		})
	}
}

func TestMessageValidateRolePartRules(t *testing.T) {
	c := call("c1", "search")
	cases := []struct {
		name    string
		msg     Message
		wantErr string
	}{
		{"user text", UserText("hi"), ""},
		{"assistant mixes thinking, text and calls", Message{Role: RoleAssistant, Parts: []Part{ThinkingPart(Thinking{Text: "x"}), TextPart("ok"), ToolCallPart(c)}}, ""},
		{"tool results", Message{Role: RoleTool, Parts: []Part{ToolResultPart(ToolResult{CallID: "c1", Name: "search"})}}, ""},
		{"no parts", Message{Role: RoleUser}, "has no parts"},
		{"system role", Message{Role: "system", Parts: []Part{TextPart("x")}}, "unknown role"},
		{"user cannot call tools", Message{Role: RoleUser, Parts: []Part{ToolCallPart(c)}}, "not allowed in user messages"},
		{"user cannot send thinking", Message{Role: RoleUser, Parts: []Part{ThinkingPart(Thinking{})}}, "not allowed in user messages"},
		{"assistant cannot send results", Message{Role: RoleAssistant, Parts: []Part{ToolResultPart(ToolResult{CallID: "c", Name: "t"})}}, "not allowed in assistant messages"},
		{"tool message cannot have text", Message{Role: RoleTool, Parts: []Part{TextPart("x")}}, "not allowed in tool messages"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			checkErr(t, tc.msg.Validate(), tc.wantErr)
		})
	}
}

func TestMessageHelpers(t *testing.T) {
	m := Message{Role: RoleAssistant, Parts: []Part{
		ThinkingPart(Thinking{Text: "secret reasoning"}),
		TextPart("Hello, "),
		ToolCallPart(call("a", "one")),
		TextPart("world"),
		ToolCallPart(call("b", "two")),
	}}
	if got := m.Text(); got != "Hello, world" {
		t.Errorf("Text() = %q, want only text parts joined", got)
	}
	calls := m.ToolCalls()
	if len(calls) != 2 || calls[0].ID != "a" || calls[1].ID != "b" {
		t.Errorf("ToolCalls() = %+v, want calls a, b in order", calls)
	}
	if (Message{}).ToolCalls() != nil {
		t.Error("ToolCalls() on empty message should be nil")
	}
}

func validRequest() Request {
	return Request{
		Model:    "test-model",
		Messages: []Message{UserText("hi")},
		Tools:    []Tool{{Name: "search", InputSchema: json.RawMessage(`{"type":"object"}`)}},
	}
}

func TestRequestValidate(t *testing.T) {
	cases := []struct {
		name    string
		mutate  func(*Request)
		wantErr string
	}{
		{"valid", func(*Request) {}, ""},
		{"tool loop", func(r *Request) {
			r.Messages = append(r.Messages,
				Message{Role: RoleAssistant, Parts: []Part{ToolCallPart(call("c1", "search"))}},
				Message{Role: RoleTool, Parts: []Part{ToolResultPart(ToolResult{CallID: "c1", Name: "search", Content: "[]"})}},
			)
		}, ""},
		{"no model", func(r *Request) { r.Model = "" }, "no model"},
		{"no messages", func(r *Request) { r.Messages = nil }, "no messages"},
		{"negative max tokens", func(r *Request) { r.MaxTokens = -1 }, "must not be negative"},
		{"effort", func(r *Request) { r.Effort = EffortMax }, ""},
		{"unknown effort", func(r *Request) { r.Effort = "xhigh" }, `effort "xhigh" must be one of [none low medium high max]`},
		{"tool without name", func(r *Request) { r.Tools[0].Name = "" }, "empty name"},
		{"duplicate tool", func(r *Request) { r.Tools = append(r.Tools, r.Tools[0]) }, "duplicate tool"},
		{"tool schema not object", func(r *Request) { r.Tools[0].InputSchema = json.RawMessage(`"string"`) }, "must be a JSON object"},
		{"tool schema missing", func(r *Request) { r.Tools[0].InputSchema = nil }, "must be a JSON object"},
		{"invalid message", func(r *Request) { r.Messages[0].Parts = nil }, "message 0"},
		{"result for unknown call", func(r *Request) {
			r.Messages = append(r.Messages,
				Message{Role: RoleTool, Parts: []Part{ToolResultPart(ToolResult{CallID: "ghost", Name: "search"})}},
			)
		}, `unknown call "ghost"`},
		{"duplicate call id", func(r *Request) {
			r.Messages = append(r.Messages,
				Message{Role: RoleAssistant, Parts: []Part{ToolCallPart(call("c1", "search")), ToolCallPart(call("c1", "search"))}},
			)
		}, `duplicate tool call id "c1"`},
		{"output format", func(r *Request) {
			r.Tools = nil
			r.Output = &OutputFormat{Name: "order_summary-2", Schema: json.RawMessage(`{"type":"object"}`)}
		}, ""},
		{"output name bad", func(r *Request) {
			r.Tools = nil
			r.Output = &OutputFormat{Name: "has space", Schema: json.RawMessage(`{"type":"object"}`)}
		}, "output name"},
		{"output name empty", func(r *Request) { r.Tools = nil; r.Output = &OutputFormat{Schema: json.RawMessage(`{}`)} }, "output name"},
		{"output name too long", func(r *Request) {
			r.Tools = nil
			r.Output = &OutputFormat{Name: strings.Repeat("a", 65), Schema: json.RawMessage(`{}`)}
		}, "output name"},
		{"output schema not object", func(r *Request) {
			r.Tools = nil
			r.Output = &OutputFormat{Name: "x", Schema: json.RawMessage(`[]`)}
		}, "output schema must be a JSON object"},
		{"output with tools", func(r *Request) { r.Output = &OutputFormat{Name: "x", Schema: json.RawMessage(`{}`)} }, "both tools and an output format"},
		{"starts with assistant", func(r *Request) {
			r.Messages = []Message{{Role: RoleAssistant, Parts: []Part{TextPart("hi")}}}
		}, "first message must be from the user"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := validRequest()
			tc.mutate(&r)
			checkErr(t, r.Validate(), tc.wantErr)
		})
	}
}

func TestUsageAdd(t *testing.T) {
	a := Usage{InputTokens: 1, OutputTokens: 2, CacheReadTokens: 3, CacheWriteTokens: 4, ThinkingTokens: 5}
	b := Usage{InputTokens: 10, OutputTokens: 20, CacheReadTokens: 30, CacheWriteTokens: 40, ThinkingTokens: 50}
	want := Usage{InputTokens: 11, OutputTokens: 22, CacheReadTokens: 33, CacheWriteTokens: 44, ThinkingTokens: 55}
	if got := a.Add(b); got != want {
		t.Errorf("Add = %+v, want %+v", got, want)
	}
}

func TestErrorClassification(t *testing.T) {
	retryable := []ErrorKind{ErrRateLimit, ErrOverloaded, ErrTimeout, ErrServer, ErrNetwork}
	final := []ErrorKind{ErrAuth, ErrQuota, ErrInvalidRequest, ErrContextLength, ErrModelNotFound}
	for _, k := range retryable {
		if !(&Error{Kind: k}).Retryable() {
			t.Errorf("%s should be retryable", k)
		}
	}
	for _, k := range final {
		if (&Error{Kind: k}).Retryable() {
			t.Errorf("%s should not be retryable", k)
		}
	}

	cause := errors.New("connection reset")
	wrapped := fmt.Errorf("calling model: %w", &Error{Provider: "p", Kind: ErrNetwork, Err: cause})
	if KindOf(wrapped) != ErrNetwork {
		t.Errorf("KindOf(wrapped) = %q", KindOf(wrapped))
	}
	if !IsRetryable(wrapped) {
		t.Error("wrapped network error should be retryable")
	}
	if !errors.Is(wrapped, cause) {
		t.Error("Error should unwrap to its cause")
	}

	// Fail closed: errors we can't classify are never retried.
	plain := errors.New("something odd")
	if IsRetryable(plain) || KindOf(plain) != "" {
		t.Error("unclassified errors must not be retryable")
	}
}

func TestErrorString(t *testing.T) {
	e := &Error{Provider: "gemini", Kind: ErrRateLimit, Status: 429, Message: "quota exceeded", RetryAfter: 2 * time.Second}
	if got, want := e.Error(), "gemini: rate_limit (HTTP 429): quota exceeded"; got != want {
		t.Errorf("Error() = %q, want %q", got, want)
	}
	e = &Error{Provider: "openai", Kind: ErrNetwork, Err: errors.New("dial tcp: refused")}
	if got, want := e.Error(), "openai: network: dial tcp: refused"; got != want {
		t.Errorf("Error() = %q, want %q", got, want)
	}
}

func checkErr(t *testing.T, err error, want string) {
	t.Helper()
	switch {
	case want == "" && err != nil:
		t.Fatalf("unexpected error: %v", err)
	case want != "" && err == nil:
		t.Fatalf("expected error containing %q, got nil", want)
	case want != "" && !strings.Contains(err.Error(), want):
		t.Fatalf("error %q does not contain %q", err, want)
	}
}

func TestWithoutProviderState(t *testing.T) {
	m := Message{Role: RoleAssistant, Origin: "primary", Parts: []Part{
		ThinkingPart(Thinking{Text: "plan", Signature: "sig-a"}),
		TextPart("Checking."),
		ToolCallPart(ToolCall{ID: "c1", Name: "f", Arguments: json.RawMessage(`{}`), Signature: "sig-b"}),
		ToolCallPart(ToolCall{ID: "c2", Name: "f", Arguments: json.RawMessage(`{}`)}),
	}}
	got := m.WithoutProviderState()
	if got.Origin != "primary" || got.Role != RoleAssistant || len(got.Parts) != 3 {
		t.Fatalf("got %+v", got)
	}
	if got.Parts[0].Text != "Checking." || got.Parts[1].ToolCall.Signature != "" || got.Parts[1].ToolCall.ID != "c1" || got.Parts[2].ToolCall.ID != "c2" {
		t.Errorf("parts %+v", got.Parts)
	}
	if m.Parts[2].ToolCall.Signature != "sig-b" || len(m.Parts) != 4 {
		t.Error("the original message was changed")
	}
	if only := (Message{Role: RoleAssistant, Parts: []Part{ThinkingPart(Thinking{Signature: "s", Redacted: true})}}).WithoutProviderState(); len(only.Parts) != 0 {
		t.Errorf("thinking-only message kept parts: %+v", only.Parts)
	}
}

func TestMediaParts(t *testing.T) {
	png := []byte{0x89, 'P', 'N', 'G'}
	valid := []Part{
		ImagePart("image/png", png),
		PDFPart("report.pdf", []byte("%PDF-1.4")),
		MediaPart(Media{MIMEType: "image/webp", URL: "https://example.com/a.webp"}),
	}
	for i, p := range valid {
		if err := p.Validate(); err != nil {
			t.Errorf("valid part %d: %v", i, err)
		}
	}
	bad := map[string]Part{
		"unknown type":    ImagePart("image/tiff", png),
		"no source":       MediaPart(Media{MIMEType: "image/png"}),
		"both sources":    MediaPart(Media{MIMEType: "image/png", Data: png, URL: "https://example.com/a.png"}),
		"file url":        MediaPart(Media{MIMEType: "image/png", URL: "file:///etc/passwd"}),
		"ftp url":         MediaPart(Media{MIMEType: "image/png", URL: "ftp://example.com/a.png"}),
		"no host":         MediaPart(Media{MIMEType: "image/png", URL: "https:///a.png"}),
		"nil media":       {Type: PartMedia},
		"media and text":  {Type: PartMedia, Text: "x", Media: &Media{MIMEType: "image/png", Data: png}},
		"text with media": {Type: PartText, Text: "x", Media: &Media{MIMEType: "image/png", Data: png}},
	}
	for name, p := range bad {
		if err := p.Validate(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	user := Message{Role: RoleUser, Parts: []Part{TextPart("What is this?"), ImagePart("image/png", png)}}
	if err := user.Validate(); err != nil {
		t.Errorf("user message with media: %v", err)
	}
	if user.Text() != "What is this?" {
		t.Errorf("Text() = %q", user.Text())
	}
	for _, role := range []Role{RoleAssistant, RoleTool} {
		if err := (Message{Role: role, Parts: []Part{ImagePart("image/png", png)}}).Validate(); err == nil {
			t.Errorf("media accepted in a %s message", role)
		}
	}
	if got := (Media{MIMEType: "image/png", Data: []byte("hi")}).DataURL(); got != "data:image/png;base64,aGk=" {
		t.Errorf("DataURL = %q", got)
	}
	if !(Media{MIMEType: "application/pdf"}).IsPDF() || (Media{MIMEType: "image/png"}).IsPDF() {
		t.Error("IsPDF wrong")
	}
	// Bytes travel as base64 in JSON and come back unchanged.
	b, _ := json.Marshal(user)
	var back Message
	if err := json.Unmarshal(b, &back); err != nil || string(back.Parts[1].Media.Data) != string(png) {
		t.Errorf("round trip: %v %s", err, b)
	}
}
