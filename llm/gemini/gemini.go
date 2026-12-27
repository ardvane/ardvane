// Package gemini is an llm.Client for the Gemini API (generateContent),
// written on plain net/http.
//
// Gemini specifics handled here: the API key travels in the x-goog-api-key
// header (never the URL); tool schemas are reduced to the subset Gemini
// accepts; thought signatures are returned to the API unchanged during tool
// loops.
package gemini

import (
	"context"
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

// foreignCallSignature is Google's documented stand-in signature for
// function calls Gemini didn't produce.
const foreignCallSignature = "skip_thought_signature_validator"

const (
	// DefaultBaseURL is the Gemini API endpoint, including the API version.
	DefaultBaseURL = "https://generativelanguage.googleapis.com/v1beta"

	providerName = "gemini"
	// syntheticIDPrefix marks call IDs we made up because Gemini sent none;
	// they are never sent back to the API.
	syntheticIDPrefix = "gemini-call-"
)

// Client talks to the Gemini API. It is safe for concurrent use.
type Client struct {
	key     string
	baseURL string
	hc      *http.Client
	stream  bool
	limits  httpx.StreamLimits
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

// WithStreaming makes Chat read the reply as a stream (streamGenerateContent;
// it still returns the complete reply). A stream lets a stalled model be
// noticed in about a minute (WithStreamLimits) instead of when the call's
// deadline runs out.
func WithStreaming(on bool) Option { return func(c *Client) { c.stream = on } }

// WithStreamLimits sets how long the server may take to start answering a
// stream, and the longest silence once it has (defaults 30s and 60s). Zero
// turns a limit off.
func WithStreamLimits(start, idle time.Duration) Option {
	return func(c *Client) { c.limits = httpx.StreamLimits{Start: start, Idle: idle} }
}

// New returns a client. The key is only checked for presence: Gemini has
// changed key formats before, so prefix checks would reject valid keys.
func New(apiKey string, opts ...Option) (*Client, error) {
	if strings.TrimSpace(apiKey) == "" {
		return nil, errors.New("gemini: API key is empty")
	}
	c := &Client{key: apiKey, baseURL: DefaultBaseURL, hc: http.DefaultClient,
		limits: httpx.StreamLimits{Start: httpx.DefaultStartTimeout, Idle: httpx.DefaultIdleTimeout}}
	for _, o := range opts {
		o(c)
	}
	return c, nil
}

func (c *Client) header() http.Header {
	h := http.Header{}
	h.Set("x-goog-api-key", c.key)
	return h
}

// Chat sends one generateContent request.
func (c *Client) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	if err := req.Validate(); err != nil {
		return llm.Response{}, fmt.Errorf("gemini: %w", err)
	}
	body, err := encodeRequest(req)
	if err != nil {
		return llm.Response{}, err
	}
	model := strings.TrimPrefix(req.Model, "models/")
	if c.stream {
		w, err := c.chatStream(ctx, model, body)
		if err != nil {
			return llm.Response{}, err
		}
		return decodeResponse(w, model)
	}
	endpoint := c.baseURL + "/models/" + url.PathEscape(model) + ":generateContent"
	resp, err := httpx.Do(ctx, c.hc, providerName, http.MethodPost, endpoint, c.header(), body)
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
	return decodeResponse(w, model)
}

// ListModels returns the models that support generateContent, following
// pagination.
func (c *Client) ListModels(ctx context.Context) ([]llm.ModelInfo, error) {
	var models []llm.ModelInfo
	token := ""
	for page := 0; page < 100; page++ {
		q := url.Values{"pageSize": {"1000"}}
		if token != "" {
			q.Set("pageToken", token)
		}
		resp, err := httpx.Do(ctx, c.hc, providerName, http.MethodGet, c.baseURL+"/models?"+q.Encode(), c.header(), nil)
		if err != nil {
			return nil, err
		}
		if resp.Status != http.StatusOK {
			return nil, decodeError(resp)
		}
		var w struct {
			Models        []wireModel `json:"models"`
			NextPageToken string      `json:"nextPageToken"`
		}
		if err := json.Unmarshal(resp.Body, &w); err != nil {
			return nil, &llm.Error{Provider: providerName, Kind: llm.ErrServer, Message: "malformed model list", Err: err}
		}
		for _, m := range w.Models {
			if !contains(m.SupportedGenerationMethods, "generateContent") {
				continue
			}
			models = append(models, m.info())
		}
		if w.NextPageToken == "" {
			return models, nil
		}
		token = w.NextPageToken
	}
	return models, nil
}

// --- wire format ---

type wireRequest struct {
	Contents          []wireContent     `json:"contents"`
	SystemInstruction *wireContent      `json:"systemInstruction,omitempty"`
	Tools             []wireTool        `json:"tools,omitempty"`
	GenerationConfig  *generationConfig `json:"generationConfig,omitempty"`
}

type wireContent struct {
	Role  string     `json:"role,omitempty"`
	Parts []wirePart `json:"parts"`
}

type wirePart struct {
	// Text is a pointer so an empty text part that only carries a thought
	// signature is still sent with "text": "".
	Text             *string           `json:"text,omitempty"`
	Thought          bool              `json:"thought,omitempty"`
	ThoughtSignature string            `json:"thoughtSignature,omitempty"`
	FunctionCall     *functionCall     `json:"functionCall,omitempty"`
	FunctionResponse *functionResponse `json:"functionResponse,omitempty"`
	InlineData       *inlineData       `json:"inlineData,omitempty"`
}

// inlineData is a file sent with the request (an image or a PDF).
type inlineData struct {
	MIMEType string `json:"mimeType"`
	Data     []byte `json:"data"` // base64 in JSON
}

type functionCall struct {
	ID   string          `json:"id,omitempty"`
	Name string          `json:"name"`
	Args json.RawMessage `json:"args,omitempty"`
}

type functionResponse struct {
	ID       string         `json:"id,omitempty"`
	Name     string         `json:"name"`
	Response map[string]any `json:"response"`
}

type wireTool struct {
	FunctionDeclarations []functionDeclaration `json:"functionDeclarations"`
}

type functionDeclaration struct {
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	Parameters  map[string]any `json:"parameters,omitempty"`
}

type generationConfig struct {
	MaxOutputTokens int      `json:"maxOutputTokens,omitempty"`
	Temperature     *float64 `json:"temperature,omitempty"`
	// ResponseMIMEType and ResponseJSONSchema carry structured output
	// (Request.Output). responseJsonSchema takes JSON Schema; the older
	// responseSchema takes an OpenAPI subset.
	ResponseMIMEType   string          `json:"responseMimeType,omitempty"`
	ResponseJSONSchema json.RawMessage `json:"responseJsonSchema,omitempty"`
	ThinkingConfig     *thinkingConfig `json:"thinkingConfig,omitempty"`
}

// thinkingConfig carries Request.Effort: thinkingLevel on Gemini 3 and
// later, thinkingBudget (tokens) on Gemini 2.5, which has no levels.
// Sending both is refused, so exactly one is set.
type thinkingConfig struct {
	ThinkingLevel  string `json:"thinkingLevel,omitempty"`
	ThinkingBudget *int   `json:"thinkingBudget,omitempty"`
}

// thinkingLevel maps an effort to a Gemini 3+ level. Not every model has
// every level (Flash-Lite has no xhigh, some Pro models no minimal); the
// API refuses a level the model lacks.
func thinkingLevel(e llm.Effort) string {
	switch e {
	case llm.EffortNone:
		return "minimal"
	case llm.EffortMax:
		return "xhigh"
	default:
		return string(e) // low, medium, high
	}
}

// thinkingBudget maps an effort to a Gemini 2.5 token budget. 24576 is the
// most Flash and Flash-Lite accept; Pro can't turn thinking off (0).
func thinkingBudget(e llm.Effort) int {
	switch e {
	case llm.EffortLow:
		return 1024
	case llm.EffortMedium:
		return 8192
	case llm.EffortHigh:
		return 16384
	case llm.EffortMax:
		return 24576
	default:
		return 0 // EffortNone
	}
}

func thinkingFor(model string, e llm.Effort) *thinkingConfig {
	if e == "" {
		return nil
	}
	if strings.HasPrefix(strings.TrimPrefix(model, "models/"), "gemini-2.") {
		b := thinkingBudget(e)
		return &thinkingConfig{ThinkingBudget: &b}
	}
	return &thinkingConfig{ThinkingLevel: thinkingLevel(e)}
}

type wireResponse struct {
	Candidates []struct {
		Content      wireContent `json:"content"`
		FinishReason string      `json:"finishReason"`
	} `json:"candidates"`
	PromptFeedback struct {
		BlockReason string `json:"blockReason"`
	} `json:"promptFeedback"`
	UsageMetadata struct {
		PromptTokenCount        int `json:"promptTokenCount"`
		CandidatesTokenCount    int `json:"candidatesTokenCount"`
		CachedContentTokenCount int `json:"cachedContentTokenCount"`
		ThoughtsTokenCount      int `json:"thoughtsTokenCount"`
	} `json:"usageMetadata"`
	ModelVersion string `json:"modelVersion"`
}

func encodeRequest(req llm.Request) (wireRequest, error) {
	var w wireRequest
	if req.System != "" {
		w.SystemInstruction = &wireContent{Parts: []wirePart{{Text: ptr(req.System)}}}
	}
	if req.MaxTokens > 0 || req.Temperature != nil || req.Output != nil || req.Effort != "" {
		w.GenerationConfig = &generationConfig{MaxOutputTokens: req.MaxTokens, Temperature: req.Temperature,
			ThinkingConfig: thinkingFor(req.Model, req.Effort)}
	}
	if req.Output != nil {
		schema, err := outputSchema(req.Output.Schema)
		if err != nil {
			return w, err
		}
		w.GenerationConfig.ResponseMIMEType = "application/json"
		w.GenerationConfig.ResponseJSONSchema = schema
	}
	if len(req.Tools) > 0 {
		var decls []functionDeclaration
		for _, t := range req.Tools {
			params, err := SanitizeSchema(t.InputSchema)
			if err != nil {
				return w, fmt.Errorf("gemini: tool %q: %w", t.Name, err)
			}
			decls = append(decls, functionDeclaration{Name: t.Name, Description: t.Description, Parameters: params})
		}
		w.Tools = []wireTool{{FunctionDeclarations: decls}}
	}

	for _, m := range req.Messages {
		for _, p := range m.Parts {
			if p.Type == llm.PartMedia && p.Media.URL != "" {
				// fileData only takes files uploaded to Google, so a web
				// URL is refused here rather than by the API.
				return w, &llm.Error{Provider: "gemini", Kind: llm.ErrInvalidRequest,
					Message: "Gemini takes images and PDFs as bytes, not URLs: download " + p.Media.URL + " and pass it as Media.Data"}
			}
		}
		role := "user" // tool results travel in user turns
		if m.Role == llm.RoleAssistant {
			role = "model"
		}
		parts := encodeParts(m.Parts)
		if len(parts) == 0 {
			continue
		}
		if n := len(w.Contents); n > 0 && w.Contents[n-1].Role == role {
			w.Contents[n-1].Parts = append(w.Contents[n-1].Parts, parts...)
			continue
		}
		w.Contents = append(w.Contents, wireContent{Role: role, Parts: parts})
	}
	return w, nil
}

func encodeParts(parts []llm.Part) []wirePart {
	// Gemini signs the first function call of each step. A step with no
	// signed call wasn't written by Gemini (another model wrote it, or its
	// signatures were stripped for a model switch), and Gemini 3 refuses it
	// (400, checked 2026-12-26) unless its first call carries Google's
	// documented stand-in signature.
	foreign := true
	for _, p := range parts {
		if p.Type == llm.PartToolCall && p.ToolCall.Signature != "" {
			foreign = false
		}
	}
	var out []wirePart
	for _, p := range parts {
		switch p.Type {
		case llm.PartText:
			if p.Text != "" {
				out = append(out, wirePart{Text: ptr(p.Text)})
			}
		case llm.PartMedia:
			out = append(out, wirePart{InlineData: &inlineData{MIMEType: p.Media.MIMEType, Data: p.Media.Data}})
		case llm.PartThinking:
			t := p.Thinking
			switch {
			case t.Text != "":
				out = append(out, wirePart{Text: ptr(t.Text), Thought: true, ThoughtSignature: t.Signature})
			case t.Signature != "":
				out = append(out, wirePart{Text: ptr(""), ThoughtSignature: t.Signature})
			}
		case llm.PartToolCall:
			c := p.ToolCall
			args := c.Arguments
			if len(args) == 0 {
				args = json.RawMessage(`{}`)
			}
			sig := c.Signature // required back on Gemini 3 tool loops
			if foreign {
				sig, foreign = foreignCallSignature, false
			}
			out = append(out, wirePart{
				FunctionCall:     &functionCall{ID: realID(c.ID), Name: c.Name, Args: args},
				ThoughtSignature: sig,
			})
		case llm.PartToolResult:
			r := p.ToolResult
			key := "content"
			if r.IsError {
				key = "error"
			}
			out = append(out, wirePart{FunctionResponse: &functionResponse{
				ID: realID(r.CallID), Name: r.Name, Response: map[string]any{key: r.Content},
			}})
		}
	}
	return out
}

func realID(id string) string {
	if strings.HasPrefix(id, syntheticIDPrefix) {
		return ""
	}
	return id
}

func decodeResponse(w wireResponse, requested string) (llm.Response, error) {
	resp := llm.Response{
		Message: llm.Message{Role: llm.RoleAssistant},
		Model:   w.ModelVersion,
		Usage: llm.Usage{
			InputTokens:     max(w.UsageMetadata.PromptTokenCount-w.UsageMetadata.CachedContentTokenCount, 0),
			OutputTokens:    w.UsageMetadata.CandidatesTokenCount + w.UsageMetadata.ThoughtsTokenCount,
			CacheReadTokens: w.UsageMetadata.CachedContentTokenCount,
			ThinkingTokens:  w.UsageMetadata.ThoughtsTokenCount,
		},
	}
	if resp.Model == "" {
		resp.Model = requested
	}
	if len(w.Candidates) == 0 {
		if w.PromptFeedback.BlockReason != "" {
			resp.StopReason = llm.StopRefusal
			return resp, nil
		}
		return llm.Response{}, &llm.Error{Provider: providerName, Kind: llm.ErrServer, Status: http.StatusOK, Message: "response has no candidates"}
	}
	cand := w.Candidates[0]
	calls := 0
	seen := make(map[string]bool)
	for _, p := range cand.Content.Parts {
		switch {
		case p.FunctionCall != nil:
			tc, err := httpx.ToolCall(providerName, syntheticIDPrefix, p.FunctionCall.ID, p.FunctionCall.Name, p.FunctionCall.Args, seen)
			if err != nil {
				return llm.Response{}, err
			}
			tc.Signature = p.ThoughtSignature
			calls++
			resp.Message.Parts = append(resp.Message.Parts, llm.ToolCallPart(tc))
		case p.Thought:
			resp.Message.Parts = append(resp.Message.Parts, llm.ThinkingPart(llm.Thinking{Text: deref(p.Text), Signature: p.ThoughtSignature}))
		default:
			// A signature on a non-thought part is kept as a signature-only
			// thinking part so it can be returned with the history.
			if p.ThoughtSignature != "" {
				resp.Message.Parts = append(resp.Message.Parts, llm.ThinkingPart(llm.Thinking{Signature: p.ThoughtSignature, Redacted: true}))
			}
			if t := deref(p.Text); t != "" {
				resp.Message.Parts = append(resp.Message.Parts, llm.TextPart(t))
			}
		}
	}

	switch cand.FinishReason {
	case "STOP":
		resp.StopReason = llm.StopEndTurn
	case "MAX_TOKENS":
		resp.StopReason = llm.StopMaxTokens
	case "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY":
		resp.StopReason = llm.StopRefusal
	default:
		resp.StopReason = llm.StopOther
	}
	if calls > 0 && resp.StopReason == llm.StopEndTurn {
		resp.StopReason = llm.StopToolUse // Gemini reports STOP with function calls
	}
	return resp, nil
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
			Message string `json:"message"`
			Status  string `json:"status"`
			Details []struct {
				Type       string `json:"@type"`
				Reason     string `json:"reason"`
				RetryDelay string `json:"retryDelay"`
			} `json:"details"`
		} `json:"error"`
	}
	if json.Unmarshal(resp.Body, &w) != nil || (w.Error.Status == "" && w.Error.Message == "") {
		e.Message = httpx.Snippet(resp.Body, 200)
		return e
	}
	e.Message = w.Error.Message
	msg := strings.ToLower(w.Error.Message)
	switch w.Error.Status {
	case "UNAUTHENTICATED", "PERMISSION_DENIED":
		e.Kind = llm.ErrAuth
	case "NOT_FOUND":
		e.Kind = llm.ErrModelNotFound
	case "RESOURCE_EXHAUSTED":
		e.Kind = llm.ErrRateLimit
	case "UNAVAILABLE":
		e.Kind = llm.ErrOverloaded
	case "DEADLINE_EXCEEDED":
		e.Kind = llm.ErrTimeout
	case "INTERNAL":
		e.Kind = llm.ErrServer
	case "INVALID_ARGUMENT", "FAILED_PRECONDITION":
		e.Kind = llm.ErrInvalidRequest
		if strings.Contains(msg, "token count") && strings.Contains(msg, "exceed") {
			e.Kind = llm.ErrContextLength
		}
	}
	if strings.Contains(msg, "no longer available") || strings.Contains(msg, "is not found for api version") {
		e.Kind = llm.ErrModelNotFound
	}
	for _, d := range w.Error.Details {
		if strings.HasPrefix(d.Reason, "API_KEY_") {
			e.Kind = llm.ErrAuth
		}
		if d.RetryDelay != "" && e.RetryAfter == 0 {
			if dur, err := time.ParseDuration(d.RetryDelay); err == nil {
				e.RetryAfter = dur
			}
		}
	}
	return e
}

func contains(list []string, s string) bool {
	for _, v := range list {
		if v == s {
			return true
		}
	}
	return false
}

func ptr(s string) *string { return &s }

func deref(s *string) string {
	if s == nil {
		return ""
	}
	return *s
}

// NativeOutput reports that generateContent can constrain replies to a JSON
// Schema (generationConfig.responseJsonSchema).
func (c *Client) NativeOutput(string) bool { return true }

// outputSchema strips the keywords that only identify a schema ($schema,
// $id); the API documents responseJsonSchema as JSON Schema, and the reply
// is validated against the full schema by llm/structured anyway.
func outputSchema(raw json.RawMessage) (json.RawMessage, error) {
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, fmt.Errorf("gemini: output schema: %w", err)
	}
	delete(m, "$schema")
	delete(m, "$id")
	return json.Marshal(m)
}

// DescribeModel looks one model up: its token limits and whether it thinks.
func (c *Client) DescribeModel(ctx context.Context, model string) (llm.ModelInfo, error) {
	id := strings.TrimPrefix(model, "models/")
	resp, err := httpx.Do(ctx, c.hc, providerName, http.MethodGet, c.baseURL+"/models/"+url.PathEscape(id), c.header(), nil)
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

// wireModel is a models resource. Gemini doesn't report tool or
// structured-output support per model, so those stay unknown.
type wireModel struct {
	Name                       string   `json:"name"`
	DisplayName                string   `json:"displayName"`
	InputTokenLimit            int      `json:"inputTokenLimit"`
	OutputTokenLimit           int      `json:"outputTokenLimit"`
	SupportedGenerationMethods []string `json:"supportedGenerationMethods"`
	Thinking                   *bool    `json:"thinking"`
}

func (m wireModel) info() llm.ModelInfo {
	info := llm.ModelInfo{ID: strings.TrimPrefix(m.Name, "models/"), DisplayName: m.DisplayName,
		InputTokenLimit: m.InputTokenLimit, OutputTokenLimit: m.OutputTokenLimit}
	if m.Thinking != nil {
		info.Capabilities.Thinking = llm.SupportOf(*m.Thinking)
	}
	return info
}
