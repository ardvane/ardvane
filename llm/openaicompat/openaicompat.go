// Package openaicompat is an llm.Client for the OpenAI Chat Completions wire
// format, which many providers and local runtimes speak: OpenAI, DeepSeek,
// Qwen (DashScope), Ollama, vLLM, OpenRouter and others.
//
// OpenAI's reasoning models need their reasoning items carried across tool
// calls, which this format can't do: use llm/openai (the Responses API) for
// them.
package openaicompat

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/llm/internal/httpx"
	"github.com/ardvane/ardvane/llm/internal/oaierr"
)

// Preset describes one provider that speaks this wire format.
type Preset struct {
	// Name is used in errors and as llm.Error.Provider.
	Name    string
	BaseURL string
	// MaxCompletionTokens sends the output cap as max_completion_tokens
	// (OpenAI's newer field) instead of max_tokens.
	MaxCompletionTokens bool
	// KeyOptional allows an empty API key (local runtimes).
	KeyOptional bool
	// EchoReasoning sends the model's reasoning back as reasoning_content on
	// assistant messages. DeepSeek requires this in thinking mode when the
	// request has tools (400 otherwise); other servers reject or ignore it.
	EchoReasoning bool
	// JSONSchemaOutput means the server accepts response_format
	// {"type":"json_schema"} (structured output). Off for servers that only
	// document json_object (DeepSeek) or don't document it clearly; those
	// use llm/structured's portable mode.
	JSONSchemaOutput bool
	// PDFInput means the server reads PDFs sent as "file" content parts
	// (OpenAI). Images are sent to every server, as image_url parts.
	PDFInput bool
	// OllamaShow means the server is Ollama, whose native /api/show (next
	// to the /v1 base URL) reports each model's capabilities and context
	// length without loading it.
	OllamaShow bool
}

// OpenAI is api.openai.com.
func OpenAI() Preset {
	return Preset{Name: "openai", BaseURL: "https://api.openai.com/v1", MaxCompletionTokens: true, JSONSchemaOutput: true, PDFInput: true}
}

// DeepSeek is api.deepseek.com.
func DeepSeek() Preset {
	return Preset{Name: "deepseek", BaseURL: "https://api.deepseek.com/v1", EchoReasoning: true}
}

// Qwen is Alibaba Cloud Model Studio's OpenAI-compatible endpoint
// (international region; use WithBaseURL for others).
func Qwen() Preset {
	return Preset{Name: "qwen", BaseURL: "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"}
}

// Groq is api.groq.com's OpenAI-compatible endpoint. Its reasoning models
// return their reasoning in "reasoning", which is read like
// reasoning_content.
func Groq() Preset {
	return Preset{Name: "groq", BaseURL: "https://api.groq.com/openai/v1"}
}

// Ollama is a local Ollama server on its default port.
func Ollama() Preset {
	return Preset{Name: "ollama", BaseURL: "http://localhost:11434/v1", KeyOptional: true, OllamaShow: true}
}

// Client talks to a Chat Completions endpoint. It is safe for concurrent use.
type Client struct {
	p      Preset
	key    string
	hc     *http.Client
	stream bool
	limits httpx.StreamLimits
}

var (
	_ llm.Client      = (*Client)(nil)
	_ llm.ModelLister = (*Client)(nil)
)

// Option configures a Client.
type Option func(*Client)

// WithBaseURL overrides the preset's endpoint (another region, a proxy, a
// self-hosted server or a test server).
func WithBaseURL(u string) Option { return func(c *Client) { c.p.BaseURL = strings.TrimRight(u, "/") } }

// WithHTTPClient sets the HTTP client. Use it for timeouts and transports.
func WithHTTPClient(hc *http.Client) Option { return func(c *Client) { c.hc = hc } }

// WithStreaming makes Chat read the reply as a stream (it still returns the
// complete reply). A stream lets a stalled server be noticed in about a
// minute (WithStreamLimits) instead of when the call's deadline runs out.
func WithStreaming(on bool) Option { return func(c *Client) { c.stream = on } }

// WithStreamLimits sets how long a streaming server may take to start
// answering, and the longest silence once it has (defaults 30s and 60s).
// Zero turns a limit off.
func WithStreamLimits(start, idle time.Duration) Option {
	return func(c *Client) { c.limits = httpx.StreamLimits{Start: start, Idle: idle} }
}

// New returns a client for preset p. The key is only checked for presence
// (unless the preset allows none): formats change, so the first real call is
// the only reliable check.
func New(p Preset, apiKey string, opts ...Option) (*Client, error) {
	if p.Name == "" || p.BaseURL == "" {
		return nil, errors.New("openaicompat: preset needs a name and a base URL")
	}
	if strings.TrimSpace(apiKey) == "" && !p.KeyOptional {
		return nil, fmt.Errorf("%s: API key is empty", p.Name)
	}
	c := &Client{p: p, key: apiKey, hc: http.DefaultClient,
		limits: httpx.StreamLimits{Start: httpx.DefaultStartTimeout, Idle: httpx.DefaultIdleTimeout}}
	c.p.BaseURL = strings.TrimRight(c.p.BaseURL, "/")
	for _, o := range opts {
		o(c)
	}
	return c, nil
}

func (c *Client) header() http.Header {
	h := http.Header{}
	if c.key != "" {
		h.Set("Authorization", "Bearer "+c.key)
	}
	return h
}

// Chat sends one chat completion request.
func (c *Client) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	if err := req.Validate(); err != nil {
		return llm.Response{}, fmt.Errorf("%s: %w", c.p.Name, err)
	}
	if err := c.checkMedia(req); err != nil {
		return llm.Response{}, err
	}
	if req.Output != nil && !c.p.JSONSchemaOutput {
		return llm.Response{}, &llm.Error{Provider: c.p.Name, Kind: llm.ErrInvalidRequest,
			Message: "this server isn't known to accept JSON Schema output; use llm/structured, which falls back to its portable mode"}
	}
	var w chatResponse
	if c.stream {
		var err error
		if w, err = c.chatStream(ctx, req); err != nil {
			return llm.Response{}, err
		}
	} else {
		resp, err := httpx.Do(ctx, c.hc, c.p.Name, http.MethodPost, c.p.BaseURL+"/chat/completions", c.header(), encodeRequest(req, c.p))
		if err != nil {
			return llm.Response{}, err
		}
		if resp.Status != http.StatusOK {
			return llm.Response{}, c.decodeError(resp)
		}
		if err := json.Unmarshal(resp.Body, &w); err != nil {
			return llm.Response{}, &llm.Error{Provider: c.p.Name, Kind: llm.ErrServer, Status: resp.Status,
				Message: "malformed response: " + httpx.Snippet(resp.Body, 200), Err: err}
		}
	}
	if len(w.Choices) == 0 {
		return llm.Response{}, &llm.Error{Provider: c.p.Name, Kind: llm.ErrServer, Status: http.StatusOK, Message: "response has no choices"}
	}
	return decodeResponse(w, c.p.Name)
}

// ListModels returns the models the endpoint reports.
func (c *Client) ListModels(ctx context.Context) ([]llm.ModelInfo, error) {
	resp, err := httpx.Do(ctx, c.hc, c.p.Name, http.MethodGet, c.p.BaseURL+"/models", c.header(), nil)
	if err != nil {
		return nil, err
	}
	if resp.Status != http.StatusOK {
		return nil, c.decodeError(resp)
	}
	var w struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.Unmarshal(resp.Body, &w); err != nil {
		return nil, &llm.Error{Provider: c.p.Name, Kind: llm.ErrServer, Message: "malformed model list", Err: err}
	}
	models := make([]llm.ModelInfo, 0, len(w.Data))
	for _, m := range w.Data {
		models = append(models, llm.ModelInfo{ID: m.ID})
	}
	return models, nil
}

// --- wire format ---

type chatRequest struct {
	Model               string        `json:"model"`
	Messages            []chatMessage `json:"messages"`
	Tools               []chatTool    `json:"tools,omitempty"`
	MaxTokens           int           `json:"max_tokens,omitempty"`
	MaxCompletionTokens int           `json:"max_completion_tokens,omitempty"`
	Temperature         *float64      `json:"temperature,omitempty"`
	ResponseFormat      *chatFormat   `json:"response_format,omitempty"`
	// ReasoningEffort is Request.Effort as is: OpenAI takes every level;
	// other servers take fewer (Groq's gpt-oss models only low, medium and
	// high) and refuse the rest.
	ReasoningEffort string `json:"reasoning_effort,omitempty"`
	Stream          bool   `json:"stream,omitempty"`
	StreamOptions   *struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options,omitempty"`
}

type chatFormat struct {
	Type       string         `json:"type"`
	JSONSchema chatJSONSchema `json:"json_schema"`
}

type chatJSONSchema struct {
	Name   string          `json:"name"`
	Schema json.RawMessage `json:"schema"`
	// Strict stays false: strict mode refuses schemas with optional
	// fields, and llm/structured validates the reply either way.
	Strict bool `json:"strict"`
}

type chatMessage struct {
	Role             string         `json:"role"`
	Content          *string        `json:"content,omitempty"`
	ToolCalls        []chatToolCall `json:"tool_calls,omitempty"`
	ToolCallID       string         `json:"tool_call_id,omitempty"`
	ReasoningContent string         `json:"reasoning_content,omitempty"`
	// Reasoning is where Groq returns reasoning; it is only read.
	Reasoning string `json:"reasoning,omitempty"`
	// Parts, when set, is sent as the content instead of Content: a user
	// message with images or files.
	Parts []chatContentPart `json:"-"`
}

// MarshalJSON sends Parts as the content array when there are any.
func (m chatMessage) MarshalJSON() ([]byte, error) {
	type plain chatMessage
	if m.Parts == nil {
		return json.Marshal(plain(m))
	}
	return json.Marshal(struct {
		plain
		Content []chatContentPart `json:"content"`
	}{plain(m), m.Parts})
}

// chatContentPart is one part of a user message's content array.
type chatContentPart struct {
	Type     string `json:"type"` // text, image_url or file
	Text     string `json:"text,omitempty"`
	ImageURL *struct {
		URL string `json:"url"`
	} `json:"image_url,omitempty"`
	File *struct {
		Filename string `json:"filename,omitempty"`
		FileData string `json:"file_data"`
	} `json:"file,omitempty"`
}

type chatToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type chatTool struct {
	Type     string       `json:"type"`
	Function chatFunction `json:"function"`
}

type chatFunction struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters"`
}

type chatResponse struct {
	Model   string `json:"model"`
	Choices []struct {
		Message      chatMessage `json:"message"`
		FinishReason string      `json:"finish_reason"`
	} `json:"choices"`
	Usage chatUsage `json:"usage"`
}

// chatUsage is the token count of a reply (or of a stream's last chunk).
type chatUsage struct {
	PromptTokens        int `json:"prompt_tokens"`
	CompletionTokens    int `json:"completion_tokens"`
	PromptTokensDetails struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
	CompletionTokensDetails struct {
		ReasoningTokens int `json:"reasoning_tokens"`
	} `json:"completion_tokens_details"`
	// DeepSeek reports cache hits under its own name.
	PromptCacheHitTokens int `json:"prompt_cache_hit_tokens"`
}

// toolErrorPrefix marks failed tool results, since this wire format has no
// error flag on tool messages.
const toolErrorPrefix = "Tool error: "

func encodeRequest(req llm.Request, p Preset) chatRequest {
	w := chatRequest{Model: req.Model, Temperature: req.Temperature, ReasoningEffort: string(req.Effort)}
	if p.MaxCompletionTokens {
		w.MaxCompletionTokens = req.MaxTokens
	} else {
		w.MaxTokens = req.MaxTokens
	}
	if o := req.Output; o != nil {
		w.ResponseFormat = &chatFormat{Type: "json_schema", JSONSchema: chatJSONSchema{Name: o.Name, Schema: o.Schema}}
	}
	for _, t := range req.Tools {
		w.Tools = append(w.Tools, chatTool{Type: "function", Function: chatFunction{
			Name: t.Name, Description: t.Description, Parameters: t.InputSchema,
		}})
	}
	if req.System != "" {
		w.Messages = append(w.Messages, chatMessage{Role: "system", Content: ptr(req.System)})
	}
	for _, m := range req.Messages {
		switch m.Role {
		case llm.RoleUser:
			w.Messages = append(w.Messages, userMessage(m))
		case llm.RoleAssistant:
			cm := chatMessage{Role: "assistant"}
			if text := m.Text(); text != "" {
				cm.Content = ptr(text)
			}
			// Reasoning goes back only where the preset says the server
			// wants it; most compatible servers reject or ignore it.
			if p.EchoReasoning {
				cm.ReasoningContent = reasoningText(m)
			}
			for _, call := range m.ToolCalls() {
				var tc chatToolCall
				tc.ID, tc.Type = call.ID, "function"
				tc.Function.Name = call.Name
				tc.Function.Arguments = argumentsText(call)
				cm.ToolCalls = append(cm.ToolCalls, tc)
			}
			if cm.Content == nil && len(cm.ToolCalls) == 0 && cm.ReasoningContent == "" {
				continue // nothing to send
			}
			w.Messages = append(w.Messages, cm)
		case llm.RoleTool:
			for _, part := range m.Parts {
				r := part.ToolResult
				content := r.Content
				if r.IsError {
					content = toolErrorPrefix + content
				}
				w.Messages = append(w.Messages, chatMessage{Role: "tool", ToolCallID: r.CallID, Content: ptr(content)})
			}
		}
	}
	return w
}

func argumentsText(c llm.ToolCall) string {
	if c.RawArguments != "" {
		return c.RawArguments
	}
	if len(c.Arguments) == 0 {
		return "{}"
	}
	return string(c.Arguments)
}

func decodeResponse(w chatResponse, provider string) (llm.Response, error) {
	choice := w.Choices[0]
	msg := llm.Message{Role: llm.RoleAssistant}
	if r := cmp.Or(choice.Message.ReasoningContent, choice.Message.Reasoning); r != "" {
		msg.Parts = append(msg.Parts, llm.ThinkingPart(llm.Thinking{Text: r}))
	}
	if choice.Message.Content != nil && *choice.Message.Content != "" {
		msg.Parts = append(msg.Parts, llm.TextPart(*choice.Message.Content))
	}
	seen := make(map[string]bool)
	for _, tc := range choice.Message.ToolCalls {
		call, err := httpx.ToolCall(provider, "call_", tc.ID, tc.Function.Name, []byte(tc.Function.Arguments), seen)
		if err != nil {
			return llm.Response{}, err
		}
		msg.Parts = append(msg.Parts, llm.ToolCallPart(call))
	}

	stop := llm.StopOther
	switch choice.FinishReason {
	case "stop":
		stop = llm.StopEndTurn
	case "length":
		stop = llm.StopMaxTokens
	case "tool_calls", "function_call":
		stop = llm.StopToolUse
	case "content_filter":
		stop = llm.StopRefusal
	}
	if len(choice.Message.ToolCalls) > 0 && stop != llm.StopMaxTokens {
		stop = llm.StopToolUse // some servers report "stop" alongside tool calls
	}

	u := w.Usage
	cached := max(u.PromptTokensDetails.CachedTokens, u.PromptCacheHitTokens)
	return llm.Response{
		Message:    msg,
		StopReason: stop,
		Model:      w.Model,
		Usage: llm.Usage{
			InputTokens:     max(u.PromptTokens-cached, 0),
			OutputTokens:    u.CompletionTokens,
			CacheReadTokens: cached,
			ThinkingTokens:  u.CompletionTokensDetails.ReasoningTokens,
		},
	}, nil
}

func (c *Client) decodeError(resp httpx.Response) error { return oaierr.Decode(c.p.Name, resp) }

// reasoningText joins the message's thinking text.
func reasoningText(m llm.Message) string {
	var b strings.Builder
	for _, p := range m.Parts {
		if p.Type == llm.PartThinking && p.Thinking.Text != "" {
			b.WriteString(p.Thinking.Text)
		}
	}
	return b.String()
}

func ptr(s string) *string { return &s }

// NativeOutput reports whether the preset's server accepts JSON Schema
// structured output (Preset.JSONSchemaOutput).
func (c *Client) NativeOutput(string) bool { return c.p.JSONSchemaOutput }

// DescribeModel looks one model up. Ollama reports capabilities
// (/api/show); other servers only list model IDs, so their capabilities
// stay unknown.
//
// Ollama's reported context_length is what the model was trained for, not
// the window the server runs it with (OLLAMA_CONTEXT_LENGTH, 4096 by
// default), so InputTokenLimit is left unknown rather than overstated.
func (c *Client) DescribeModel(ctx context.Context, model string) (llm.ModelInfo, error) {
	if !c.p.OllamaShow {
		list, err := c.ListModels(ctx)
		if err != nil {
			return llm.ModelInfo{}, err
		}
		for _, m := range list {
			if m.ID == model {
				return m, nil
			}
		}
		return llm.ModelInfo{}, &llm.Error{Provider: c.p.Name, Kind: llm.ErrModelNotFound, Message: "model " + model + " is not listed"}
	}
	root := strings.TrimSuffix(c.p.BaseURL, "/v1")
	resp, err := httpx.Do(ctx, c.hc, c.p.Name, http.MethodPost, root+"/api/show", c.header(), map[string]string{"model": model})
	if err != nil {
		return llm.ModelInfo{}, err
	}
	if resp.Status != http.StatusOK {
		e := c.decodeError(resp)
		if resp.Status == http.StatusNotFound {
			e = &llm.Error{Provider: c.p.Name, Kind: llm.ErrModelNotFound, Status: resp.Status, Message: "model " + model + " is not pulled"}
		}
		return llm.ModelInfo{}, e
	}
	var w struct {
		Capabilities []string `json:"capabilities"`
	}
	if err := json.Unmarshal(resp.Body, &w); err != nil {
		return llm.ModelInfo{}, &llm.Error{Provider: c.p.Name, Kind: llm.ErrServer, Message: "malformed model details", Err: err}
	}
	info := llm.ModelInfo{ID: model}
	if w.Capabilities != nil {
		has := func(s string) llm.Support { return llm.SupportOf(slices.Contains(w.Capabilities, s)) }
		info.Capabilities = llm.Capabilities{Tools: has("tools"), Thinking: has("thinking"), ImageInput: has("vision")}
	}
	return info, nil
}

// userMessage is a user message as plain text, or as a content array when
// it has images or files.
func userMessage(m llm.Message) chatMessage {
	if !slices.ContainsFunc(m.Parts, func(p llm.Part) bool { return p.Type == llm.PartMedia }) {
		return chatMessage{Role: "user", Content: ptr(m.Text())}
	}
	cm := chatMessage{Role: "user"}
	for _, p := range m.Parts {
		switch {
		case p.Type == llm.PartText:
			cm.Parts = append(cm.Parts, chatContentPart{Type: "text", Text: p.Text})
		case p.Type == llm.PartMedia && p.Media.IsPDF():
			part := chatContentPart{Type: "file"}
			part.File = &struct {
				Filename string `json:"filename,omitempty"`
				FileData string `json:"file_data"`
			}{p.Media.Name, p.Media.DataURL()}
			cm.Parts = append(cm.Parts, part)
		case p.Type == llm.PartMedia:
			u := p.Media.URL
			if u == "" {
				u = p.Media.DataURL()
			}
			part := chatContentPart{Type: "image_url"}
			part.ImageURL = &struct {
				URL string `json:"url"`
			}{u}
			cm.Parts = append(cm.Parts, part)
		}
	}
	return cm
}

// checkMedia refuses PDFs the server can't take: on servers not known to
// read them, and by URL anywhere (the file part takes only inline data).
func (c *Client) checkMedia(req llm.Request) error {
	for _, m := range req.Messages {
		for _, p := range m.Parts {
			if p.Type != llm.PartMedia || !p.Media.IsPDF() {
				continue
			}
			switch {
			case !c.p.PDFInput:
				return &llm.Error{Provider: c.p.Name, Kind: llm.ErrInvalidRequest,
					Message: c.p.Name + " isn't known to read PDFs over Chat Completions; extract the text, or use a provider that reads them"}
			case p.Media.URL != "":
				return &llm.Error{Provider: c.p.Name, Kind: llm.ErrInvalidRequest,
					Message: "Chat Completions takes PDFs as bytes, not URLs: download " + p.Media.URL + " and pass it as Media.Data"}
			}
		}
	}
	return nil
}
