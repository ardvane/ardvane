// Package anthropic is an llm.Client for Anthropic's Messages API, written on
// plain net/http.
package anthropic

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/llm/internal/httpx"
)

const (
	// DefaultBaseURL is Anthropic's API endpoint.
	DefaultBaseURL = "https://api.anthropic.com"
	// APIVersion is the anthropic-version header this adapter speaks.
	APIVersion = "2023-06-01"
	// DefaultMaxTokens is used when a request sets no MaxTokens (the API
	// requires a value).
	DefaultMaxTokens = 4096
	// HighEffortMaxTokens and MaxEffortMaxTokens are the least output
	// room a request without MaxTokens gets at EffortHigh and EffortMax:
	// thinking counts against max_tokens, and a high effort with the
	// plain default would often be cut off before it answers.
	HighEffortMaxTokens = 16000
	MaxEffortMaxTokens  = 32000

	providerName = "anthropic"
)

// Client talks to the Messages API. It is safe for concurrent use.
type Client struct {
	key       string
	baseURL   string
	hc        *http.Client
	maxTokens int
	stream    bool
	limits    httpx.StreamLimits
}

var (
	_ llm.Client      = (*Client)(nil)
	_ llm.ModelLister = (*Client)(nil)
)

// Option configures a Client.
type Option func(*Client)

// WithBaseURL points the client at another endpoint (a proxy or a test server).
func WithBaseURL(u string) Option { return func(c *Client) { c.baseURL = strings.TrimRight(u, "/") } }

// WithHTTPClient sets the HTTP client. Use it for timeouts and transports.
func WithHTTPClient(hc *http.Client) Option { return func(c *Client) { c.hc = hc } }

// WithStreaming makes Chat read the reply as a stream (it still returns the
// complete reply). A stream lets a stalled model be noticed in about a
// minute (WithStreamLimits) instead of when the call's deadline runs out;
// the API's ping events keep a healthy stream from looking idle.
func WithStreaming(on bool) Option { return func(c *Client) { c.stream = on } }

// WithStreamLimits sets how long the API may take to start answering a
// stream, and the longest silence once it has (defaults 30s and 60s). Zero
// turns a limit off.
func WithStreamLimits(start, idle time.Duration) Option {
	return func(c *Client) { c.limits = httpx.StreamLimits{Start: start, Idle: idle} }
}

// WithDefaultMaxTokens sets the output cap used when a request has none.
func WithDefaultMaxTokens(n int) Option { return func(c *Client) { c.maxTokens = n } }

// New returns a client. The key is only checked for presence: key formats
// change, so the first real call is the only reliable check.
func New(apiKey string, opts ...Option) (*Client, error) {
	if strings.TrimSpace(apiKey) == "" {
		return nil, errors.New("anthropic: API key is empty")
	}
	c := &Client{key: apiKey, baseURL: DefaultBaseURL, hc: http.DefaultClient, maxTokens: DefaultMaxTokens,
		limits: httpx.StreamLimits{Start: httpx.DefaultStartTimeout, Idle: httpx.DefaultIdleTimeout}}
	for _, o := range opts {
		o(c)
	}
	return c, nil
}

func (c *Client) header() http.Header {
	h := http.Header{}
	h.Set("x-api-key", c.key)
	h.Set("anthropic-version", APIVersion)
	return h
}

// Chat sends one Messages API request.
func (c *Client) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	if err := req.Validate(); err != nil {
		return llm.Response{}, fmt.Errorf("anthropic: %w", err)
	}
	body := encodeRequest(req, c.maxTokens)
	if req.Output != nil {
		schema, err := strictSchema(req.Output.Schema)
		if err != nil {
			return llm.Response{}, &llm.Error{Provider: providerName, Kind: llm.ErrInvalidRequest, Message: err.Error()}
		}
		if body.OutputConfig == nil {
			body.OutputConfig = &wireOutputConfig{}
		}
		body.OutputConfig.Format = &wireFormat{Type: "json_schema", Schema: schema}
	}
	if c.stream {
		w, err := c.chatStream(ctx, body)
		if err != nil {
			return llm.Response{}, err
		}
		return decodeResponse(w)
	}
	resp, err := httpx.Do(ctx, c.hc, providerName, http.MethodPost, c.baseURL+"/v1/messages", c.header(), body)
	if err != nil {
		return llm.Response{}, err
	}
	if resp.Status != http.StatusOK {
		return llm.Response{}, decodeError(resp)
	}
	var w wireResponse
	if err := json.Unmarshal(resp.Body, &w); err != nil {
		return llm.Response{}, &llm.Error{Provider: providerName, Kind: llm.ErrServer, Status: resp.Status,
			Message: "malformed response: " + httpx.Snippet(resp.Body, 200), Err: err}
	}
	return decodeResponse(w)
}

// ListModels returns every model the key can use, following pagination.
func (c *Client) ListModels(ctx context.Context) ([]llm.ModelInfo, error) {
	var models []llm.ModelInfo
	after := ""
	for page := 0; page < 100; page++ {
		q := url.Values{"limit": {"1000"}}
		if after != "" {
			q.Set("after_id", after)
		}
		resp, err := httpx.Do(ctx, c.hc, providerName, http.MethodGet, c.baseURL+"/v1/models?"+q.Encode(), c.header(), nil)
		if err != nil {
			return nil, err
		}
		if resp.Status != http.StatusOK {
			return nil, decodeError(resp)
		}
		var w struct {
			Data    []wireModel `json:"data"`
			HasMore bool        `json:"has_more"`
			LastID  string      `json:"last_id"`
		}
		if err := json.Unmarshal(resp.Body, &w); err != nil {
			return nil, &llm.Error{Provider: providerName, Kind: llm.ErrServer, Message: "malformed model list", Err: err}
		}
		for _, m := range w.Data {
			models = append(models, m.info())
		}
		if !w.HasMore || w.LastID == "" {
			return models, nil
		}
		after = w.LastID
	}
	return models, nil
}

// DescribeModel looks one model up: its limits and the capabilities the
// Models API reports.
func (c *Client) DescribeModel(ctx context.Context, model string) (llm.ModelInfo, error) {
	resp, err := httpx.Do(ctx, c.hc, providerName, http.MethodGet, c.baseURL+"/v1/models/"+url.PathEscape(model), c.header(), nil)
	if err != nil {
		return llm.ModelInfo{}, err
	}
	if resp.Status != http.StatusOK {
		return llm.ModelInfo{}, decodeError(resp)
	}
	var w wireModel
	if err := json.Unmarshal(resp.Body, &w); err != nil {
		return llm.ModelInfo{}, &llm.Error{Provider: providerName, Kind: llm.ErrServer, Message: "malformed model", Err: err}
	}
	return w.info(), nil
}

// wireModel is a Models API entry. Capability flags the API leaves out
// stay unknown.
type wireModel struct {
	ID             string `json:"id"`
	DisplayName    string `json:"display_name"`
	MaxInputTokens int    `json:"max_input_tokens"`
	MaxTokens      int    `json:"max_tokens"`
	Capabilities   *struct {
		StructuredOutputs wireFlag `json:"structured_outputs"`
		Thinking          wireFlag `json:"thinking"`
		ImageInput        wireFlag `json:"image_input"`
		PDFInput          wireFlag `json:"pdf_input"`
	} `json:"capabilities"`
}

type wireFlag struct {
	Supported *bool `json:"supported"`
}

func (f wireFlag) support() llm.Support {
	if f.Supported == nil {
		return llm.SupportUnknown
	}
	return llm.SupportOf(*f.Supported)
}

func (m wireModel) info() llm.ModelInfo {
	// Every Messages API model takes client tools; the Models API doesn't
	// list that because it is never false.
	info := llm.ModelInfo{ID: m.ID, DisplayName: m.DisplayName, InputTokenLimit: m.MaxInputTokens, OutputTokenLimit: m.MaxTokens,
		Capabilities: llm.Capabilities{Tools: llm.Supported}}
	if c := m.Capabilities; c != nil {
		info.Capabilities.StructuredOutput = c.StructuredOutputs.support()
		info.Capabilities.Thinking = c.Thinking.support()
		info.Capabilities.ImageInput = c.ImageInput.support()
		info.Capabilities.PDFInput = c.PDFInput.support()
	}
	return info
}

// --- wire format ---

type wireRequest struct {
	Model       string        `json:"model"`
	MaxTokens   int           `json:"max_tokens"`
	System      string        `json:"system,omitempty"`
	Messages    []wireMessage `json:"messages"`
	Tools       []wireTool    `json:"tools,omitempty"`
	Temperature *float64      `json:"temperature,omitempty"`
	// OutputConfig carries structured output (Request.Output) and effort.
	OutputConfig *wireOutputConfig `json:"output_config,omitempty"`
	Thinking     *wireThinking     `json:"thinking,omitempty"`
	Stream       bool              `json:"stream,omitempty"`
}

// wireThinking turns thinking on or off. It is sent only to turn it off
// (EffortNone); otherwise each model's default applies, which on current
// models is adaptive thinking steered by effort.
type wireThinking struct {
	Type string `json:"type"`
}

type wireMessage struct {
	Role    string      `json:"role"`
	Content []wireBlock `json:"content"`
}

type wireBlock struct {
	Type      string          `json:"type"`
	Text      string          `json:"text,omitempty"`
	ID        string          `json:"id,omitempty"`
	Name      string          `json:"name,omitempty"`
	Input     json.RawMessage `json:"input,omitempty"`
	ToolUseID string          `json:"tool_use_id,omitempty"`
	Content   string          `json:"content,omitempty"`
	IsError   bool            `json:"is_error,omitempty"`
	// Thinking is a pointer so a thinking block always carries the field,
	// even when empty: current models omit the text by default, and the API
	// rejects a thinking block without it.
	Thinking  *string `json:"thinking,omitempty"`
	Signature string  `json:"signature,omitempty"`
	Data      string  `json:"data,omitempty"`
	// Source is an image's or a document's content.
	Source *wireSource `json:"source,omitempty"`
}

// wireSource is the content of an image or document block: inline base64
// or a URL Anthropic fetches.
type wireSource struct {
	Type      string `json:"type"` // base64 or url
	MediaType string `json:"media_type,omitempty"`
	Data      string `json:"data,omitempty"`
	URL       string `json:"url,omitempty"`
}

type wireTool struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	InputSchema json.RawMessage `json:"input_schema"`
}

type wireResponse struct {
	Model      string      `json:"model"`
	Content    []wireBlock `json:"content"`
	StopReason string      `json:"stop_reason"`
	Usage      struct {
		InputTokens              int `json:"input_tokens"`
		OutputTokens             int `json:"output_tokens"`
		CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
		CacheReadInputTokens     int `json:"cache_read_input_tokens"`
		OutputTokensDetails      struct {
			ThinkingTokens int `json:"thinking_tokens"`
		} `json:"output_tokens_details"`
	} `json:"usage"`
}

func encodeRequest(req llm.Request, defaultMax int) wireRequest {
	w := wireRequest{
		Model:       req.Model,
		MaxTokens:   req.MaxTokens,
		System:      req.System,
		Temperature: req.Temperature,
	}
	if w.MaxTokens == 0 {
		w.MaxTokens = defaultMax
		switch req.Effort {
		case llm.EffortHigh:
			w.MaxTokens = max(w.MaxTokens, HighEffortMaxTokens)
		case llm.EffortMax:
			w.MaxTokens = max(w.MaxTokens, MaxEffortMaxTokens)
		}
	}
	switch req.Effort {
	case "":
	case llm.EffortNone:
		// Effort has no "none"; thinking is turned off instead. Models
		// that always think refuse this with a 400 (ErrInvalidRequest).
		w.Thinking = &wireThinking{Type: "disabled"}
	default:
		w.OutputConfig = &wireOutputConfig{Effort: string(req.Effort)}
	}
	for _, t := range req.Tools {
		w.Tools = append(w.Tools, wireTool{Name: t.Name, Description: t.Description, InputSchema: t.InputSchema})
	}
	for _, m := range req.Messages {
		// Tool results travel in user messages.
		role := "user"
		if m.Role == llm.RoleAssistant {
			role = "assistant"
		}
		blocks := encodeParts(m.Parts)
		if len(blocks) == 0 {
			continue
		}
		// The API wants alternating roles, so merge consecutive same-role
		// messages. Tool results come first in a merged user turn, as required.
		if n := len(w.Messages); n > 0 && w.Messages[n-1].Role == role {
			w.Messages[n-1].Content = append(w.Messages[n-1].Content, blocks...)
			continue
		}
		w.Messages = append(w.Messages, wireMessage{Role: role, Content: blocks})
	}
	return w
}

func encodeParts(parts []llm.Part) []wireBlock {
	var blocks []wireBlock
	for _, p := range parts {
		switch p.Type {
		case llm.PartText:
			if p.Text != "" { // the API rejects empty text blocks
				blocks = append(blocks, wireBlock{Type: "text", Text: p.Text})
			}
		case llm.PartToolCall:
			input := p.ToolCall.Arguments
			if len(input) == 0 {
				input = json.RawMessage(`{}`)
			}
			blocks = append(blocks, wireBlock{Type: "tool_use", ID: p.ToolCall.ID, Name: p.ToolCall.Name, Input: input})
		case llm.PartToolResult:
			r := p.ToolResult
			blocks = append(blocks, wireBlock{Type: "tool_result", ToolUseID: r.CallID, Content: r.Content, IsError: r.IsError})
		case llm.PartMedia:
			m := p.Media
			b := wireBlock{Type: "image"}
			if m.IsPDF() {
				b.Type = "document"
			}
			if m.URL != "" {
				b.Source = &wireSource{Type: "url", URL: m.URL}
			} else {
				b.Source = &wireSource{Type: "base64", MediaType: m.MIMEType, Data: base64.StdEncoding.EncodeToString(m.Data)}
			}
			blocks = append(blocks, b)
		case llm.PartThinking:
			t := p.Thinking
			if t.Redacted {
				blocks = append(blocks, wireBlock{Type: "redacted_thinking", Data: t.Signature})
			} else {
				blocks = append(blocks, wireBlock{Type: "thinking", Thinking: &t.Text, Signature: t.Signature})
			}
		}
	}
	return blocks
}

func decodeResponse(w wireResponse) (llm.Response, error) {
	msg := llm.Message{Role: llm.RoleAssistant}
	seen := make(map[string]bool)
	for _, b := range w.Content {
		switch b.Type {
		case "text":
			msg.Parts = append(msg.Parts, llm.TextPart(b.Text))
		case "tool_use":
			tc, err := httpx.ToolCall(providerName, "toolu_av_", b.ID, b.Name, b.Input, seen)
			if err != nil {
				return llm.Response{}, err
			}
			msg.Parts = append(msg.Parts, llm.ToolCallPart(tc))
		case "thinking":
			msg.Parts = append(msg.Parts, llm.ThinkingPart(llm.Thinking{Text: deref(b.Thinking), Signature: b.Signature}))
		case "redacted_thinking":
			msg.Parts = append(msg.Parts, llm.ThinkingPart(llm.Thinking{Signature: b.Data, Redacted: true}))
		}
		// Other block types (server-side tools) aren't supported yet and are
		// dropped; they only appear when such tools are enabled.
	}
	return llm.Response{
		Message:    msg,
		StopReason: stopReason(w.StopReason),
		Model:      w.Model,
		Usage: llm.Usage{
			InputTokens:      w.Usage.InputTokens,
			OutputTokens:     w.Usage.OutputTokens,
			CacheReadTokens:  w.Usage.CacheReadInputTokens,
			CacheWriteTokens: w.Usage.CacheCreationInputTokens,
			ThinkingTokens:   w.Usage.OutputTokensDetails.ThinkingTokens,
		},
	}, nil
}

func stopReason(s string) llm.StopReason {
	switch s {
	case "end_turn", "stop_sequence":
		return llm.StopEndTurn
	case "tool_use":
		return llm.StopToolUse
	case "max_tokens", "model_context_window_exceeded":
		// Both mean the output was cut off before the model finished.
		return llm.StopMaxTokens
	case "refusal":
		return llm.StopRefusal
	default:
		return llm.StopOther
	}
}

func decodeError(resp httpx.Response) error {
	e := &llm.Error{
		Provider:   providerName,
		Status:     resp.Status,
		Kind:       httpx.KindForStatus(resp.Status),
		RetryAfter: httpx.RetryAfter(resp.Header, time.Now()),
	}
	var w struct {
		Error struct {
			Type    string `json:"type"`
			Message string `json:"message"`
			Details struct {
				ErrorCode string `json:"error_code"`
			} `json:"details"`
		} `json:"error"`
	}
	if json.Unmarshal(resp.Body, &w) != nil || w.Error.Type == "" {
		e.Message = httpx.Snippet(resp.Body, 200)
		return e
	}
	e.Message = w.Error.Message
	msg := strings.ToLower(w.Error.Message)
	switch w.Error.Type {
	case "authentication_error", "permission_error":
		e.Kind = llm.ErrAuth
	case "not_found_error":
		e.Kind = llm.ErrModelNotFound
	case "rate_limit_error":
		e.Kind = llm.ErrRateLimit
		// A monthly spend cap is also a 429, but waiting doesn't help.
		if w.Error.Details.ErrorCode == "enforced_spend_limit_reached" {
			e.Kind = llm.ErrQuota
		}
	case "overloaded_error":
		e.Kind = llm.ErrOverloaded
	case "api_error":
		e.Kind = llm.ErrServer
	case "billing_error":
		e.Kind = llm.ErrQuota
	case "invalid_request_error", "request_too_large":
		e.Kind = llm.ErrInvalidRequest
		switch {
		case strings.Contains(msg, "prompt is too long"), strings.Contains(msg, "context window"):
			e.Kind = llm.ErrContextLength
		case strings.Contains(msg, "credit balance"):
			e.Kind = llm.ErrQuota
		}
	}
	return e
}

func deref(s *string) string {
	if s == nil {
		return ""
	}
	return *s
}
