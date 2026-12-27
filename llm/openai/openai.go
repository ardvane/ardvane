// Package openai is an llm.Client for OpenAI's Responses API
// (POST /v1/responses). Use it for OpenAI's reasoning models: they need
// their reasoning items sent back with tool results, which the Chat
// Completions format has no place for (ADR-0015). Servers that copy the
// Responses API (Groq) work with WithBaseURL and WithName.
//
// The client is stateless: it sends store=false and the whole conversation
// every call, and never relies on previous_response_id. Reasoning items
// come back as Thinking parts whose Signature holds the item exactly as
// received, and are sent back unchanged.
//
// Other servers that speak only Chat Completions (DeepSeek, Qwen, Ollama,
// vLLM) use llm/openaicompat.
package openai

import (
	"bytes"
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

// DefaultBaseURL is OpenAI's API.
const DefaultBaseURL = "https://api.openai.com/v1"

// GroqBaseURL is Groq's OpenAI-compatible API, which serves the Responses
// API too (in beta: no reasoning summaries, no stored responses).
const GroqBaseURL = "https://api.groq.com/openai/v1"

// Client talks to a Responses API endpoint. It is safe for concurrent use.
type Client struct {
	name    string
	baseURL string
	key     string
	hc      *http.Client
	stream  bool
	limits  httpx.StreamLimits
	noPDF   bool
}

var (
	_ llm.Client       = (*Client)(nil)
	_ llm.ModelLister  = (*Client)(nil)
	_ llm.NativeOutput = (*Client)(nil)
)

// Option configures a Client.
type Option func(*Client)

// WithBaseURL overrides the endpoint (Groq, a proxy or a test server).
func WithBaseURL(u string) Option { return func(c *Client) { c.baseURL = strings.TrimRight(u, "/") } }

// WithName sets the provider name used in errors and llm.Error.Provider
// (default "openai"), for servers other than OpenAI.
func WithName(name string) Option { return func(c *Client) { c.name = name } }

// WithPDFInput says whether the server reads PDFs (input_file parts).
// OpenAI does, so the default is on; Groq's Responses API refuses them
// (400, checked 2026-12-27), so pass false for it to have PDFs refused
// before sending, with a clearer message.
func WithPDFInput(on bool) Option { return func(c *Client) { c.noPDF = !on } }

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

// New returns a client. The key is only checked for presence: formats
// change, so the first real call is the only reliable check.
func New(apiKey string, opts ...Option) (*Client, error) {
	c := &Client{name: "openai", baseURL: DefaultBaseURL, key: apiKey, hc: http.DefaultClient,
		limits: httpx.StreamLimits{Start: httpx.DefaultStartTimeout, Idle: httpx.DefaultIdleTimeout}}
	for _, o := range opts {
		o(c)
	}
	if c.name == "" || c.baseURL == "" {
		return nil, errors.New("openai: name and base URL must not be empty")
	}
	if strings.TrimSpace(apiKey) == "" {
		return nil, fmt.Errorf("%s: API key is empty", c.name)
	}
	return c, nil
}

func (c *Client) header() http.Header {
	h := http.Header{}
	h.Set("Authorization", "Bearer "+c.key)
	return h
}

// Chat sends one Responses API request.
func (c *Client) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	if err := req.Validate(); err != nil {
		return llm.Response{}, fmt.Errorf("%s: %w", c.name, err)
	}
	for _, m := range req.Messages {
		for _, p := range m.Parts {
			if p.Type != llm.PartMedia || !p.Media.IsPDF() {
				continue
			}
			switch {
			case c.noPDF:
				return llm.Response{}, &llm.Error{Provider: c.name, Kind: llm.ErrInvalidRequest,
					Message: c.name + " doesn't read PDFs; extract the text, or use a provider that reads them"}
			case p.Media.URL != "":
				return llm.Response{}, &llm.Error{Provider: c.name, Kind: llm.ErrInvalidRequest,
					Message: "PDFs are sent as bytes, not URLs: download " + p.Media.URL + " and pass it as Media.Data"}
			}
		}
	}
	body := encodeRequest(req)
	var w wireResponse
	if c.stream {
		var err error
		if w, err = c.chatStream(ctx, body); err != nil {
			return llm.Response{}, err
		}
	} else {
		resp, err := httpx.Do(ctx, c.hc, c.name, http.MethodPost, c.baseURL+"/responses", c.header(), body)
		if err != nil {
			return llm.Response{}, err
		}
		if resp.Status != http.StatusOK {
			return llm.Response{}, oaierr.Decode(c.name, resp)
		}
		if err := json.Unmarshal(resp.Body, &w); err != nil {
			return llm.Response{}, &llm.Error{Provider: c.name, Kind: llm.ErrServer, Status: resp.Status,
				Message: "malformed response: " + httpx.Snippet(resp.Body, 200), Err: err}
		}
	}
	return decodeResponse(w, c.name)
}

// ListModels returns the models the endpoint reports.
func (c *Client) ListModels(ctx context.Context) ([]llm.ModelInfo, error) {
	resp, err := httpx.Do(ctx, c.hc, c.name, http.MethodGet, c.baseURL+"/models", c.header(), nil)
	if err != nil {
		return nil, err
	}
	if resp.Status != http.StatusOK {
		return nil, oaierr.Decode(c.name, resp)
	}
	var w struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.Unmarshal(resp.Body, &w); err != nil {
		return nil, &llm.Error{Provider: c.name, Kind: llm.ErrServer, Message: "malformed model list", Err: err}
	}
	models := make([]llm.ModelInfo, 0, len(w.Data))
	for _, m := range w.Data {
		models = append(models, llm.ModelInfo{ID: m.ID})
	}
	return models, nil
}

// NativeOutput reports JSON Schema structured output support (text.format),
// which the Responses API has for every model.
func (c *Client) NativeOutput(string) bool { return true }

// --- wire format ---

type wireRequest struct {
	Model           string            `json:"model"`
	Instructions    string            `json:"instructions,omitempty"`
	Input           []json.RawMessage `json:"input"`
	Tools           []wireTool        `json:"tools,omitempty"`
	MaxOutputTokens int               `json:"max_output_tokens,omitempty"`
	Temperature     *float64          `json:"temperature,omitempty"`
	Reasoning       *wireReasoning    `json:"reasoning,omitempty"`
	Text            *wireText         `json:"text,omitempty"`
	// Store is always false: the conversation is sent in full every call,
	// so nothing has to live on the provider's side (and reasoning comes
	// back encrypted, ready to be sent back).
	Store  bool `json:"store"`
	Stream bool `json:"stream,omitempty"`
}

type wireReasoning struct {
	// Effort is Request.Effort as is. OpenAI takes every level on some
	// models and fewer on others; Groq's gpt-oss models take low, medium
	// and high. Unsupported levels are refused by the server.
	Effort string `json:"effort"`
}

type wireText struct {
	Format wireFormat `json:"format"`
}

type wireFormat struct {
	Type   string          `json:"type"`
	Name   string          `json:"name"`
	Schema json.RawMessage `json:"schema"`
	// Strict stays false: strict mode refuses schemas with optional
	// fields, and llm/structured validates the reply either way.
	Strict bool `json:"strict"`
}

type wireTool struct {
	Type        string          `json:"type"`
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters"`
	// Strict is sent as false for the same reason as wireFormat.Strict;
	// tool arguments are validated against the schema by the harness.
	Strict bool `json:"strict"`
}

// Input items. Each is marshalled to its own JSON object so reasoning items
// can be sent back byte for byte.
type inputMessage struct {
	Role string `json:"role"`
	// Content is a string, or []inputContent for a user message with
	// images or files.
	Content any `json:"content"`
}

// inputContent is one part of a user message's content.
type inputContent struct {
	Type     string `json:"type"` // input_text, input_image or input_file
	Text     string `json:"text,omitempty"`
	ImageURL string `json:"image_url,omitempty"`
	Filename string `json:"filename,omitempty"`
	FileData string `json:"file_data,omitempty"`
}

type inputFunctionCall struct {
	Type      string `json:"type"` // function_call
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type inputFunctionOutput struct {
	Type   string `json:"type"` // function_call_output
	CallID string `json:"call_id"`
	Output string `json:"output"`
}

type wireResponse struct {
	Model             string            `json:"model"`
	Status            string            `json:"status"`
	Output            []json.RawMessage `json:"output"`
	IncompleteDetails *struct {
		Reason string `json:"reason"`
	} `json:"incomplete_details"`
	Error *struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
	Usage struct {
		InputTokens        int `json:"input_tokens"`
		OutputTokens       int `json:"output_tokens"`
		InputTokensDetails struct {
			CachedTokens int `json:"cached_tokens"`
		} `json:"input_tokens_details"`
		OutputTokensDetails struct {
			ReasoningTokens int `json:"reasoning_tokens"`
		} `json:"output_tokens_details"`
	} `json:"usage"`
}

// outputItem is the part of an output item the decoder reads.
type outputItem struct {
	Type string `json:"type"`
	// message
	Content []struct {
		Type    string `json:"type"` // output_text, refusal, reasoning_text
		Text    string `json:"text"`
		Refusal string `json:"refusal"`
	} `json:"content"`
	// reasoning
	Summary []struct {
		Text string `json:"text"`
	} `json:"summary"`
	// function_call
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// toolErrorPrefix marks failed tool results, since function_call_output has
// no error flag.
const toolErrorPrefix = "Tool error: "

func encodeRequest(req llm.Request) wireRequest {
	w := wireRequest{Model: req.Model, Instructions: req.System, MaxOutputTokens: req.MaxTokens, Temperature: req.Temperature}
	if req.Effort != "" {
		w.Reasoning = &wireReasoning{Effort: string(req.Effort)}
	}
	if o := req.Output; o != nil {
		w.Text = &wireText{Format: wireFormat{Type: "json_schema", Name: o.Name, Schema: o.Schema}}
	}
	for _, t := range req.Tools {
		w.Tools = append(w.Tools, wireTool{Type: "function", Name: t.Name, Description: t.Description, Parameters: t.InputSchema})
	}
	add := func(v any) {
		b, _ := json.Marshal(v) // plain structs of strings: never fails
		w.Input = append(w.Input, b)
	}
	for _, m := range req.Messages {
		switch m.Role {
		case llm.RoleUser:
			add(inputMessage{Role: "user", Content: userContent(m)})
		case llm.RoleAssistant:
			// Items go back in the order they came: a reasoning item must
			// precede the function call it led to.
			var text strings.Builder
			flush := func() {
				if text.Len() > 0 {
					add(inputMessage{Role: "assistant", Content: text.String()})
					text.Reset()
				}
			}
			for _, p := range m.Parts {
				switch p.Type {
				case llm.PartText:
					text.WriteString(p.Text)
				case llm.PartThinking:
					// Only reasoning items this API produced can be sent
					// back; thinking from another provider is dropped.
					if item, ok := reasoningItem(p.Thinking.Signature); ok {
						flush()
						w.Input = append(w.Input, item)
					}
				case llm.PartToolCall:
					flush()
					add(inputFunctionCall{Type: "function_call", CallID: p.ToolCall.ID, Name: p.ToolCall.Name, Arguments: argumentsText(*p.ToolCall)})
				}
			}
			flush()
		case llm.RoleTool:
			for _, p := range m.Parts {
				r := p.ToolResult
				out := r.Content
				if r.IsError {
					out = toolErrorPrefix + out
				}
				add(inputFunctionOutput{Type: "function_call_output", CallID: r.CallID, Output: out})
			}
		}
	}
	return w
}

// reasoningItem returns sig as an input item if it is a reasoning item
// from this API (a JSON object with "type":"reasoning").
func reasoningItem(sig string) (json.RawMessage, bool) {
	var probe struct {
		Type string `json:"type"`
	}
	if json.Unmarshal([]byte(sig), &probe) != nil || probe.Type != "reasoning" {
		return nil, false
	}
	return json.RawMessage(sig), true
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

func decodeResponse(w wireResponse, provider string) (llm.Response, error) {
	switch w.Status {
	case "completed", "incomplete":
	case "failed":
		msg := "the response failed"
		if w.Error != nil && w.Error.Message != "" {
			msg += ": " + w.Error.Message
		}
		return llm.Response{}, &llm.Error{Provider: provider, Kind: llm.ErrServer, Status: http.StatusOK, Message: msg}
	default:
		return llm.Response{}, &llm.Error{Provider: provider, Kind: llm.ErrServer, Status: http.StatusOK,
			Message: fmt.Sprintf("unexpected response status %q", w.Status)}
	}

	msg := llm.Message{Role: llm.RoleAssistant}
	seen := make(map[string]bool)
	var calls, refused bool
	for _, raw := range w.Output {
		var it outputItem
		if err := json.Unmarshal(raw, &it); err != nil {
			return llm.Response{}, &llm.Error{Provider: provider, Kind: llm.ErrServer, Status: http.StatusOK,
				Message: "malformed output item: " + httpx.Snippet(raw, 200), Err: err}
		}
		switch it.Type {
		case "reasoning":
			var text strings.Builder
			for _, c := range it.Content {
				text.WriteString(c.Text) // Groq: reasoning_text
			}
			if text.Len() == 0 {
				for _, s := range it.Summary {
					if text.Len() > 0 {
						text.WriteString("\n\n")
					}
					text.WriteString(s.Text) // OpenAI: summaries only
				}
			}
			var compact bytes.Buffer
			if err := json.Compact(&compact, raw); err != nil {
				return llm.Response{}, &llm.Error{Provider: provider, Kind: llm.ErrServer, Status: http.StatusOK, Message: "malformed reasoning item", Err: err}
			}
			msg.Parts = append(msg.Parts, llm.ThinkingPart(llm.Thinking{
				Text: text.String(), Signature: compact.String(), Redacted: text.Len() == 0,
			}))
		case "message":
			for _, c := range it.Content {
				switch c.Type {
				case "output_text":
					if c.Text != "" {
						msg.Parts = append(msg.Parts, llm.TextPart(c.Text))
					}
				case "refusal":
					refused = true
					if c.Refusal != "" {
						msg.Parts = append(msg.Parts, llm.TextPart(c.Refusal))
					}
				}
			}
		case "function_call":
			call, err := httpx.ToolCall(provider, "call_", it.CallID, it.Name, []byte(it.Arguments), seen)
			if err != nil {
				return llm.Response{}, err
			}
			calls = true
			msg.Parts = append(msg.Parts, llm.ToolCallPart(call))
		}
	}

	stop := llm.StopEndTurn
	switch {
	case w.Status == "incomplete":
		stop = llm.StopOther
		if w.IncompleteDetails != nil {
			switch w.IncompleteDetails.Reason {
			case "max_output_tokens":
				stop = llm.StopMaxTokens
			case "content_filter":
				stop = llm.StopRefusal
			}
		}
	case refused:
		stop = llm.StopRefusal
	case calls:
		stop = llm.StopToolUse
	}

	u := w.Usage
	cached := u.InputTokensDetails.CachedTokens
	return llm.Response{
		Message:    msg,
		StopReason: stop,
		Model:      w.Model,
		Usage: llm.Usage{
			InputTokens:     max(u.InputTokens-cached, 0),
			OutputTokens:    u.OutputTokens,
			CacheReadTokens: cached,
			ThinkingTokens:  u.OutputTokensDetails.ReasoningTokens,
		},
	}, nil
}

// userContent is a user message's text, or its parts when it has images or
// files.
func userContent(m llm.Message) any {
	if !slices.ContainsFunc(m.Parts, func(p llm.Part) bool { return p.Type == llm.PartMedia }) {
		return m.Text()
	}
	var out []inputContent
	for _, p := range m.Parts {
		switch {
		case p.Type == llm.PartText:
			out = append(out, inputContent{Type: "input_text", Text: p.Text})
		case p.Type == llm.PartMedia && p.Media.IsPDF():
			out = append(out, inputContent{Type: "input_file", Filename: cmp.Or(p.Media.Name, "document.pdf"), FileData: p.Media.DataURL()})
		case p.Type == llm.PartMedia:
			out = append(out, inputContent{Type: "input_image", ImageURL: cmp.Or(p.Media.URL, p.Media.DataURL())})
		}
	}
	return out
}
