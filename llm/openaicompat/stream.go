package openaicompat

import (
	"context"
	"encoding/json"
	"maps"
	"net/http"
	"slices"
	"strings"

	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/llm/internal/httpx"
)

// chatChunk is one event of a streamed chat completion.
type chatChunk struct {
	Model   string `json:"model"`
	Choices []struct {
		Delta struct {
			Content          *string `json:"content"`
			ReasoningContent string  `json:"reasoning_content"`
			Reasoning        string  `json:"reasoning"` // Groq
			ToolCalls        []struct {
				Index    int    `json:"index"`
				ID       string `json:"id"`
				Type     string `json:"type"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"delta"`
		FinishReason *string `json:"finish_reason"`
	} `json:"choices"`
	// Usage comes in the last chunk when stream_options.include_usage is
	// set.
	Usage *chatUsage `json:"usage"`
	// Error is how some servers report a failure after the stream began.
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
}

// chatStream sends the request as a stream and puts the chunks back
// together into the reply a non-streamed call would have returned, so both
// paths share one decoder.
func (c *Client) chatStream(ctx context.Context, req llm.Request) (chatResponse, error) {
	body := encodeRequest(req, c.p)
	body.Stream = true
	body.StreamOptions = &struct {
		IncludeUsage bool `json:"include_usage"`
	}{IncludeUsage: true}

	var (
		w         chatResponse
		content   strings.Builder
		reasoning strings.Builder
		sawText   bool
		finish    string
		calls     = map[int]*chatToolCall{}
		gotChoice bool
	)
	resp, err := httpx.Stream(ctx, c.hc, c.p.Name, http.MethodPost, c.p.BaseURL+"/chat/completions", c.header(), body, c.limits,
		func(data []byte) error {
			var ch chatChunk
			if err := json.Unmarshal(data, &ch); err != nil {
				return &llm.Error{Provider: c.p.Name, Kind: llm.ErrServer, Status: http.StatusOK,
					Message: "malformed stream event: " + httpx.Snippet(data, 200), Err: err}
			}
			if ch.Error != nil {
				return &llm.Error{Provider: c.p.Name, Kind: llm.ErrServer, Status: http.StatusOK, Message: "stream failed: " + ch.Error.Message}
			}
			if ch.Model != "" {
				w.Model = ch.Model
			}
			if ch.Usage != nil {
				w.Usage = *ch.Usage
			}
			for _, choice := range ch.Choices {
				gotChoice = true
				d := choice.Delta
				if d.Content != nil {
					sawText = true
					content.WriteString(*d.Content)
				}
				reasoning.WriteString(d.ReasoningContent)
				reasoning.WriteString(d.Reasoning)
				for _, tc := range d.ToolCalls {
					call := calls[tc.Index]
					if call == nil {
						call = &chatToolCall{Type: "function"}
						calls[tc.Index] = call
					}
					if tc.ID != "" {
						call.ID = tc.ID
					}
					call.Function.Name += tc.Function.Name
					call.Function.Arguments += tc.Function.Arguments
				}
				if choice.FinishReason != nil && *choice.FinishReason != "" {
					finish = *choice.FinishReason
				}
			}
			return nil
		})
	if err != nil {
		return chatResponse{}, err
	}
	if resp.Status != http.StatusOK {
		return chatResponse{}, c.decodeError(resp)
	}
	if !gotChoice {
		return w, nil // decoded as "no choices"
	}
	if finish == "" {
		// The connection ended cleanly but the reply didn't: using the
		// partial reply would mean half an answer or a tool call missing
		// its arguments.
		return chatResponse{}, &llm.Error{Provider: c.p.Name, Kind: llm.ErrServer, Status: http.StatusOK,
			Message: "the stream ended before the reply was complete"}
	}
	msg := chatMessage{Role: "assistant", ReasoningContent: reasoning.String()}
	if sawText {
		s := content.String()
		msg.Content = &s
	}
	for _, i := range slices.Sorted(maps.Keys(calls)) {
		msg.ToolCalls = append(msg.ToolCalls, *calls[i])
	}
	w.Choices = append(w.Choices, struct {
		Message      chatMessage `json:"message"`
		FinishReason string      `json:"finish_reason"`
	}{msg, finish})
	return w, nil
}
