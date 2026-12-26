package gemini

import (
	"context"
	"encoding/json"
	"net/http"
	"net/url"

	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/llm/internal/httpx"
)

// chatStream calls streamGenerateContent and puts the chunks back together
// into the reply generateContent would have returned, so both paths share
// one decoder. Parts are kept exactly as they arrive, in order: thought
// signatures belong to specific parts and must go back unchanged.
func (c *Client) chatStream(ctx context.Context, model string, body wireRequest) (wireResponse, error) {
	endpoint := c.baseURL + "/models/" + url.PathEscape(model) + ":streamGenerateContent?alt=sse"
	var w wireResponse
	resp, err := httpx.Stream(ctx, c.hc, providerName, http.MethodPost, endpoint, c.header(), body, c.limits,
		func(data []byte) error {
			var ch wireResponse
			if err := json.Unmarshal(data, &ch); err != nil {
				return &llm.Error{Provider: providerName, Kind: llm.ErrServer, Status: http.StatusOK,
					Message: "malformed stream event: " + httpx.Snippet(data, 200), Err: err}
			}
			if ch.PromptFeedback.BlockReason != "" {
				w.PromptFeedback = ch.PromptFeedback
			}
			if ch.UsageMetadata.PromptTokenCount > 0 || ch.UsageMetadata.CandidatesTokenCount > 0 {
				w.UsageMetadata = ch.UsageMetadata // counts are running totals; the last is final
			}
			if ch.ModelVersion != "" {
				w.ModelVersion = ch.ModelVersion
			}
			if len(ch.Candidates) == 0 {
				return nil
			}
			cand := ch.Candidates[0]
			if len(w.Candidates) == 0 {
				w.Candidates = ch.Candidates[:1]
				w.Candidates[0].Content.Parts = nil
			}
			acc := &w.Candidates[0]
			if cand.Content.Role != "" {
				acc.Content.Role = cand.Content.Role
			}
			acc.Content.Parts = append(acc.Content.Parts, cand.Content.Parts...)
			if cand.FinishReason != "" {
				acc.FinishReason = cand.FinishReason
			}
			return nil
		})
	if err != nil {
		return wireResponse{}, err
	}
	if resp.Status != http.StatusOK {
		return wireResponse{}, decodeError(resp)
	}
	if w.PromptFeedback.BlockReason == "" && (len(w.Candidates) == 0 || w.Candidates[0].FinishReason == "") {
		// The connection ended cleanly but the reply didn't: using the
		// partial reply would mean half an answer.
		return wireResponse{}, &llm.Error{Provider: providerName, Kind: llm.ErrServer, Status: http.StatusOK,
			Message: "the stream ended before the reply was complete"}
	}
	return w, nil
}
