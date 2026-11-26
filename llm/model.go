package llm

import (
	"context"
	"fmt"
	"strings"
	"time"
)

// ModelInfo describes a model a provider offers.
type ModelInfo struct {
	ID          string `json:"id"`
	DisplayName string `json:"display_name,omitempty"`
	// Limits are 0 when the provider doesn't report them.
	InputTokenLimit  int `json:"input_token_limit,omitempty"`
	OutputTokenLimit int `json:"output_token_limit,omitempty"`
}

// ModelLister is implemented by adapters that can list the provider's models.
//
// A listed model is not proof that it works: providers list models that are
// retired, refused for the account, or overloaded. Use ProbeModel before
// relying on one.
type ModelLister interface {
	ListModels(ctx context.Context) ([]ModelInfo, error)
}

// PreferredModel picks a model from models using preferences, in order. Each
// preference first matches an exact ID; if no preference matches exactly,
// each is tried again as a substring of the IDs, in the order models are
// listed. It returns false if nothing matches.
//
// Preferences are hints, not hard-coded truths: always confirm the pick with
// ProbeModel.
func PreferredModel(models []ModelInfo, preferences []string) (string, bool) {
	for _, p := range preferences {
		for _, m := range models {
			if m.ID == p {
				return m.ID, true
			}
		}
	}
	for _, p := range preferences {
		if p == "" {
			continue
		}
		for _, m := range models {
			if strings.Contains(m.ID, p) {
				return m.ID, true
			}
		}
	}
	return "", false
}

// DefaultProbeTimeout bounds ProbeModel when no timeout is given.
const DefaultProbeTimeout = 25 * time.Second

// ProbeModel makes one tiny real call to prove a model answers. Any reply
// counts, including one cut off by the token cap. A stalled or unavailable
// model fails within timeout (DefaultProbeTimeout if timeout <= 0) instead
// of hanging a real run.
func ProbeModel(ctx context.Context, c Client, model string, timeout time.Duration) error {
	if timeout <= 0 {
		timeout = DefaultProbeTimeout
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	_, err := c.Chat(ctx, Request{
		Model:     model,
		Messages:  []Message{UserText("Reply with the single word OK.")},
		MaxTokens: 64,
	})
	if err != nil {
		return fmt.Errorf("probe %s: %w", model, err)
	}
	return nil
}
