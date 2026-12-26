package anthropic

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"

	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/llm/internal/httpx"
)

// streamEvent is one Messages API stream event. Fields are filled
// according to Type; unknown event types are ignored, as the API's
// versioning policy asks.
type streamEvent struct {
	Type    string        `json:"type"`
	Message *wireResponse `json:"message"`
	Index   int           `json:"index"`
	Block   *wireBlock    `json:"content_block"`
	Delta   struct {
		Type        string `json:"type"`
		Text        string `json:"text"`
		PartialJSON string `json:"partial_json"`
		Thinking    string `json:"thinking"`
		Signature   string `json:"signature"`
		StopReason  string `json:"stop_reason"`
	} `json:"delta"`
	Usage *struct {
		InputTokens              *int `json:"input_tokens"`
		OutputTokens             *int `json:"output_tokens"`
		CacheCreationInputTokens *int `json:"cache_creation_input_tokens"`
		CacheReadInputTokens     *int `json:"cache_read_input_tokens"`
		OutputTokensDetails      *struct {
			ThinkingTokens *int `json:"thinking_tokens"`
		} `json:"output_tokens_details"`
	} `json:"usage"`
}

// chatStream sends the request as a stream and puts the events back
// together into the reply a non-streamed call returns, so both paths share
// one decoder:
//   - message_start gives the model and input usage;
//   - each content block starts, takes deltas (text, partial tool-input
//     JSON, thinking, its signature) and stops;
//   - message_delta gives the stop reason and cumulative usage;
//   - ping keeps the stream alive; error ends it.
func (c *Client) chatStream(ctx context.Context, body wireRequest) (wireResponse, error) {
	body.Stream = true
	var (
		w       wireResponse
		inputs  = map[int]*strings.Builder{} // partial tool input per block
		stopped bool
	)
	block := func(i int) *wireBlock {
		if i < 0 || i >= len(w.Content) {
			return nil
		}
		return &w.Content[i]
	}
	resp, err := httpx.Stream(ctx, c.hc, providerName, http.MethodPost, c.baseURL+"/v1/messages", c.header(), body, c.limits,
		func(data []byte) error {
			var ev streamEvent
			if err := json.Unmarshal(data, &ev); err != nil {
				return &llm.Error{Provider: providerName, Kind: llm.ErrServer, Status: http.StatusOK,
					Message: "malformed stream event: " + httpx.Snippet(data, 200), Err: err}
			}
			switch ev.Type {
			case "message_start":
				if ev.Message != nil {
					w.Model = ev.Message.Model
					w.Usage = ev.Message.Usage
				}
			case "content_block_start":
				if ev.Block == nil || ev.Index != len(w.Content) {
					return &llm.Error{Provider: providerName, Kind: llm.ErrServer, Status: http.StatusOK,
						Message: "malformed stream: content blocks out of order"}
				}
				w.Content = append(w.Content, *ev.Block)
			case "content_block_delta":
				b := block(ev.Index)
				if b == nil {
					return &llm.Error{Provider: providerName, Kind: llm.ErrServer, Status: http.StatusOK,
						Message: "malformed stream: delta for an unknown content block"}
				}
				switch ev.Delta.Type {
				case "text_delta":
					b.Text += ev.Delta.Text
				case "input_json_delta":
					if inputs[ev.Index] == nil {
						inputs[ev.Index] = &strings.Builder{}
					}
					inputs[ev.Index].WriteString(ev.Delta.PartialJSON)
				case "thinking_delta":
					t := ev.Delta.Thinking
					if b.Thinking != nil {
						t = *b.Thinking + t
					}
					b.Thinking = &t
				case "signature_delta":
					b.Signature += ev.Delta.Signature
				}
			case "message_delta":
				if ev.Delta.StopReason != "" {
					w.StopReason = ev.Delta.StopReason
				}
				if u := ev.Usage; u != nil { // cumulative: the latest counts win
					set := func(dst *int, v *int) {
						if v != nil {
							*dst = *v
						}
					}
					set(&w.Usage.InputTokens, u.InputTokens)
					set(&w.Usage.OutputTokens, u.OutputTokens)
					set(&w.Usage.CacheCreationInputTokens, u.CacheCreationInputTokens)
					set(&w.Usage.CacheReadInputTokens, u.CacheReadInputTokens)
					if d := u.OutputTokensDetails; d != nil {
						set(&w.Usage.OutputTokensDetails.ThinkingTokens, d.ThinkingTokens)
					}
				}
			case "message_stop":
				stopped = true
				return httpx.Stop()
			case "error":
				// Mapped like the same error as an HTTP status: an
				// overloaded_error is overloaded, and so on. Unknown types
				// count as server errors, since the request was accepted.
				e := decodeError(httpx.Response{Status: http.StatusInternalServerError, Body: data})
				if le, ok := e.(*llm.Error); ok {
					le.Status = http.StatusOK
				}
				return e
			}
			return nil
		})
	if err != nil {
		return wireResponse{}, err
	}
	if resp.Status != http.StatusOK {
		return wireResponse{}, decodeError(resp)
	}
	if !stopped {
		// The connection ended cleanly but the reply didn't: using the
		// partial reply would mean half an answer or a tool call missing
		// its input.
		return wireResponse{}, &llm.Error{Provider: providerName, Kind: llm.ErrServer, Status: http.StatusOK,
			Message: "the stream ended before the reply was complete"}
	}
	// An empty input stays empty here and becomes {} in decoding.
	for i, in := range inputs {
		w.Content[i].Input = json.RawMessage(in.String())
	}
	return w, nil
}
