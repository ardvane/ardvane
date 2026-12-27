package llm

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/url"
	"slices"
	"strings"
)

// Role is who authored a message.
//
// There is no system role: the system prompt is Request.System, because
// providers carry it in different places (a top-level field, a system message,
// or a system instruction).
type Role string

const (
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	// RoleTool messages carry the results of the assistant's tool calls.
	RoleTool Role = "tool"
)

// PartType says which field of a Part is set.
type PartType string

const (
	PartText       PartType = "text"
	PartToolCall   PartType = "tool_call"
	PartToolResult PartType = "tool_result"
	PartThinking   PartType = "thinking"
	// PartMedia is an image or a PDF, in user messages.
	PartMedia PartType = "media"
)

// Message is one turn in a conversation, made of ordered parts.
type Message struct {
	Role  Role   `json:"role"`
	Parts []Part `json:"parts"`
	// Origin names who produced an assistant message, when more than one
	// model can answer in a conversation (route.Fallback sets it to the
	// name of the entry that answered). Provider state in the message,
	// thinking and tool-call signatures, is only valid for that origin;
	// see WithoutProviderState.
	Origin string `json:"origin,omitempty"`
}

// Part is one piece of a message. Exactly the field matching Type is set.
type Part struct {
	Type       PartType    `json:"type"`
	Text       string      `json:"text,omitempty"`
	ToolCall   *ToolCall   `json:"tool_call,omitempty"`
	ToolResult *ToolResult `json:"tool_result,omitempty"`
	Thinking   *Thinking   `json:"thinking,omitempty"`
	Media      *Media      `json:"media,omitempty"`
}

// Media is an image or a PDF given to the model, as its bytes or a URL.
//
// Providers differ in what they take: every adapter takes bytes; URLs are
// fetched by Anthropic and OpenAI, while Gemini refuses them (download the
// file and pass Data); PDFs over Chat Completions only reach servers known
// to read them. An adapter refuses what its provider can't take, before
// sending, with an ErrInvalidRequest that says so.
type Media struct {
	// MIMEType is one of MediaTypes.
	MIMEType string `json:"mime_type"`
	// Data is the file's bytes (base64 in JSON). Set Data or URL, not both.
	Data []byte `json:"data,omitempty"`
	// URL is an http or https address the provider fetches itself.
	URL string `json:"url,omitempty"`
	// Name is the file name, sent where a provider wants one (OpenAI PDFs).
	Name string `json:"name,omitempty"`
}

// MediaTypes returns the MIME types a Media part may have: the images every
// provider with vision reads, and PDF.
func MediaTypes() []string {
	return []string{"image/png", "image/jpeg", "image/gif", "image/webp", "application/pdf"}
}

// IsPDF reports whether the media is a PDF document (else an image).
func (m Media) IsPDF() bool { return m.MIMEType == "application/pdf" }

// DataURL returns the bytes as a data: URL, the form OpenAI-style APIs take
// inline files in.
func (m Media) DataURL() string {
	return "data:" + m.MIMEType + ";base64," + base64.StdEncoding.EncodeToString(m.Data)
}

// ToolCall is the model asking to run a tool.
type ToolCall struct {
	// ID links the call to its ToolResult. Adapters synthesise one when the
	// provider doesn't supply it.
	ID   string `json:"id"`
	Name string `json:"name"`
	// Arguments is the JSON object the model produced. It is untrusted model
	// output: validate it against the tool's schema before use.
	Arguments json.RawMessage `json:"arguments"`
	// Signature is opaque provider state that must be sent back unchanged with
	// this call in later requests (for example Gemini's thought_signature on
	// function calls). Never shown to the model or edited.
	Signature string `json:"signature,omitempty"`
	// RawArguments holds the model's original arguments text when it was not
	// a valid JSON object (weaker models do this). Arguments is then {} and the
	// agent loop must answer the call with an error result instead of running
	// it. Adapters send RawArguments back as-is so the history stays faithful.
	RawArguments string `json:"raw_arguments,omitempty"`
}

// ToolResult answers one ToolCall.
type ToolResult struct {
	CallID string `json:"call_id"`
	// Name repeats the tool name; some providers require it on results.
	Name    string `json:"name"`
	Content string `json:"content"`
	// IsError marks a failed call. Content should then say what went wrong and
	// what input was expected, so the model can correct itself.
	IsError bool `json:"is_error,omitempty"`
}

// Thinking is model reasoning returned by a provider. During a tool loop it
// must be sent back exactly as received, with its signature, or the next call
// may be rejected.
type Thinking struct {
	Text      string `json:"text,omitempty"`
	Signature string `json:"signature,omitempty"`
	// Redacted is true when the provider returned encrypted reasoning only
	// (carried in Signature) and no readable text.
	Redacted bool `json:"redacted,omitempty"`
}

// TextPart returns a text part.
func TextPart(text string) Part { return Part{Type: PartText, Text: text} }

// ToolCallPart returns a tool-call part.
func ToolCallPart(c ToolCall) Part { return Part{Type: PartToolCall, ToolCall: &c} }

// ToolResultPart returns a tool-result part.
func ToolResultPart(r ToolResult) Part { return Part{Type: PartToolResult, ToolResult: &r} }

// ThinkingPart returns a thinking part.
func ThinkingPart(t Thinking) Part { return Part{Type: PartThinking, Thinking: &t} }

// MediaPart returns a media part.
func MediaPart(m Media) Part { return Part{Type: PartMedia, Media: &m} }

// ImagePart returns an image part from its bytes; mimeType is one of the
// image types in MediaTypes.
func ImagePart(mimeType string, data []byte) Part {
	return MediaPart(Media{MIMEType: mimeType, Data: data})
}

// PDFPart returns a PDF part from its bytes; name is its file name.
func PDFPart(name string, data []byte) Part {
	return MediaPart(Media{MIMEType: "application/pdf", Data: data, Name: name})
}

// UserText returns a user message with a single text part.
func UserText(text string) Message {
	return Message{Role: RoleUser, Parts: []Part{TextPart(text)}}
}

// Text joins the message's text parts, ignoring all other parts.
func (m Message) Text() string {
	var b strings.Builder
	for _, p := range m.Parts {
		if p.Type == PartText {
			b.WriteString(p.Text)
		}
	}
	return b.String()
}

// ToolCalls returns the message's tool calls in order.
func (m Message) ToolCalls() []ToolCall {
	var calls []ToolCall
	for _, p := range m.Parts {
		if p.Type == PartToolCall && p.ToolCall != nil {
			calls = append(calls, *p.ToolCall)
		}
	}
	return calls
}

// WithoutProviderState returns a copy of m without the state only the
// provider that wrote it can use: thinking parts are dropped and tool-call
// signatures cleared. Send this to a different model: providers refuse
// signatures they didn't issue (Anthropic) or that don't match their own
// format, while text and tool calls carry over. The copy may have no parts
// left; callers drop such messages.
func (m Message) WithoutProviderState() Message {
	out := Message{Role: m.Role, Origin: m.Origin}
	for _, p := range m.Parts {
		switch {
		case p.Type == PartThinking:
			continue
		case p.Type == PartToolCall && p.ToolCall != nil && p.ToolCall.Signature != "":
			c := *p.ToolCall
			c.Signature = ""
			p.ToolCall = &c
		}
		out.Parts = append(out.Parts, p)
	}
	return out
}

// Validate checks that the part is well formed: exactly the field matching
// its Type is set, and required fields are present.
func (p Part) Validate() error {
	set := 0
	if p.ToolCall != nil {
		set++
	}
	if p.ToolResult != nil {
		set++
	}
	if p.Thinking != nil {
		set++
	}
	if p.Media != nil {
		set++
	}
	switch p.Type {
	case PartText:
		if set != 0 {
			return fmt.Errorf("text part must not carry tool_call, tool_result, thinking or media")
		}
	case PartToolCall:
		if p.ToolCall == nil || set != 1 || p.Text != "" {
			return fmt.Errorf("tool_call part must set only tool_call")
		}
		if p.ToolCall.ID == "" || p.ToolCall.Name == "" {
			return fmt.Errorf("tool_call needs an id and a name")
		}
		if len(p.ToolCall.Arguments) > 0 && !isJSONObject(p.ToolCall.Arguments) {
			return fmt.Errorf("tool_call %q arguments must be a JSON object", p.ToolCall.Name)
		}
	case PartToolResult:
		if p.ToolResult == nil || set != 1 || p.Text != "" {
			return fmt.Errorf("tool_result part must set only tool_result")
		}
		if p.ToolResult.CallID == "" || p.ToolResult.Name == "" {
			return fmt.Errorf("tool_result needs a call_id and a name")
		}
	case PartThinking:
		if p.Thinking == nil || set != 1 || p.Text != "" {
			return fmt.Errorf("thinking part must set only thinking")
		}
	case PartMedia:
		if p.Media == nil || set != 1 || p.Text != "" {
			return fmt.Errorf("media part must set only media")
		}
		return p.Media.validate()
	default:
		return fmt.Errorf("unknown part type %q", p.Type)
	}
	return nil
}

// Validate checks the message's role and parts, and that each part type is
// allowed for the role: tool calls and thinking only from the assistant, tool
// results only in tool messages.
func (m Message) Validate() error {
	if len(m.Parts) == 0 {
		return fmt.Errorf("%s message has no parts", m.Role)
	}
	for i, p := range m.Parts {
		if err := p.Validate(); err != nil {
			return fmt.Errorf("%s message part %d: %w", m.Role, i, err)
		}
		ok := false
		switch m.Role {
		case RoleUser:
			ok = p.Type == PartText || p.Type == PartMedia
		case RoleAssistant:
			ok = p.Type == PartText || p.Type == PartToolCall || p.Type == PartThinking
		case RoleTool:
			ok = p.Type == PartToolResult
		default:
			return fmt.Errorf("unknown role %q", m.Role)
		}
		if !ok {
			return fmt.Errorf("%s message part %d: %s parts are not allowed in %s messages", m.Role, i, p.Type, m.Role)
		}
	}
	return nil
}

func isJSONObject(raw json.RawMessage) bool {
	var obj map[string]json.RawMessage
	return json.Unmarshal(raw, &obj) == nil && obj != nil
}

func (m Media) validate() error {
	if !slices.Contains(MediaTypes(), m.MIMEType) {
		return fmt.Errorf("media type %q must be one of %v", m.MIMEType, MediaTypes())
	}
	switch {
	case len(m.Data) > 0 && m.URL != "":
		return fmt.Errorf("media must set data or url, not both")
	case len(m.Data) == 0 && m.URL == "":
		return fmt.Errorf("media needs data or a url")
	case m.URL != "":
		u, err := url.Parse(m.URL)
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
			return fmt.Errorf("media url %q must be an http or https address", m.URL)
		}
	}
	return nil
}
