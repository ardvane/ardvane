package openai

import (
	"context"
	"encoding/json"
	"net/http"

	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/llm/internal/httpx"
	"github.com/ardvane/ardvane/llm/internal/oaierr"
)

// streamEvent is the part of a stream event the client reads. The deltas
// are not needed: the terminal event carries the whole response, which is
// decoded like a non-streamed reply. The stream is there so a stalled
// server is noticed.
type streamEvent struct {
	Type     string        `json:"type"`
	Response *wireResponse `json:"response"`
	Message  string        `json:"message"` // "error" events
	Code     string        `json:"code"`
}

func (c *Client) chatStream(ctx context.Context, body wireRequest) (wireResponse, error) {
	body.Stream = true
	var final *wireResponse
	resp, err := httpx.Stream(ctx, c.hc, c.name, http.MethodPost, c.baseURL+"/responses", c.header(), body, c.limits,
		func(data []byte) error {
			var ev streamEvent
			if err := json.Unmarshal(data, &ev); err != nil {
				return &llm.Error{Provider: c.name, Kind: llm.ErrServer, Status: http.StatusOK,
					Message: "malformed stream event: " + httpx.Snippet(data, 200), Err: err}
			}
			switch ev.Type {
			case "response.completed", "response.incomplete", "response.failed":
				if ev.Response == nil {
					return &llm.Error{Provider: c.name, Kind: llm.ErrServer, Status: http.StatusOK,
						Message: ev.Type + " event without a response"}
				}
				final = ev.Response
				return httpx.Stop()
			case "error":
				return &llm.Error{Provider: c.name, Kind: llm.ErrServer, Status: http.StatusOK, Message: "stream failed: " + ev.Message}
			}
			return nil
		})
	if err != nil {
		return wireResponse{}, err
	}
	if resp.Status != http.StatusOK {
		return wireResponse{}, oaierr.Decode(c.name, resp)
	}
	if final == nil {
		// The connection ended cleanly but the reply didn't: using a
		// partial reply would mean half an answer or a tool call missing
		// its arguments.
		return wireResponse{}, &llm.Error{Provider: c.name, Kind: llm.ErrServer, Status: http.StatusOK,
			Message: "the stream ended before the reply was complete"}
	}
	return *final, nil
}
