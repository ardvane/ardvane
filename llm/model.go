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
	// Capabilities are what the provider reports; unreported ones are
	// unknown, never guessed.
	Capabilities Capabilities `json:"capabilities,omitzero"`
}

// Support says whether a model has a capability.
type Support string

const (
	SupportUnknown Support = ""    // not reported
	Supported      Support = "yes" // reported as supported
	Unsupported    Support = "no"  // reported as not supported
)

// Capabilities describes what a model can do, as far as it is known.
type Capabilities struct {
	// Tools is function calling with client-side tools.
	Tools Support `json:"tools,omitempty"`
	// StructuredOutput is provider-constrained JSON Schema output.
	StructuredOutput Support `json:"structured_output,omitempty"`
	// Thinking is a reasoning phase before the answer.
	Thinking   Support `json:"thinking,omitempty"`
	ImageInput Support `json:"image_input,omitempty"`
	PDFInput   Support `json:"pdf_input,omitempty"`
}

// Merge returns m with every limit and capability that o knows put on
// top; what o doesn't know is kept from m.
func (m ModelInfo) Merge(o ModelInfo) ModelInfo {
	if o.ID != "" {
		m.ID = o.ID
	}
	if o.DisplayName != "" {
		m.DisplayName = o.DisplayName
	}
	if o.InputTokenLimit > 0 {
		m.InputTokenLimit = o.InputTokenLimit
	}
	if o.OutputTokenLimit > 0 {
		m.OutputTokenLimit = o.OutputTokenLimit
	}
	pick := func(a, b Support) Support {
		if b != SupportUnknown {
			return b
		}
		return a
	}
	c, d := m.Capabilities, o.Capabilities
	m.Capabilities = Capabilities{
		Tools:            pick(c.Tools, d.Tools),
		StructuredOutput: pick(c.StructuredOutput, d.StructuredOutput),
		Thinking:         pick(c.Thinking, d.Thinking),
		ImageInput:       pick(c.ImageInput, d.ImageInput),
		PDFInput:         pick(c.PDFInput, d.PDFInput),
	}
	return m
}

// SupportOf turns a provider's yes/no flag into a Support.
func SupportOf(ok bool) Support {
	if ok {
		return Supported
	}
	return Unsupported
}

// ModelDescriber is implemented by adapters that can look one model up.
type ModelDescriber interface {
	DescribeModel(ctx context.Context, model string) (ModelInfo, error)
}

// ModelTable is a host's own knowledge of models, keyed by model ID or ID
// prefix, put on top of what providers report (see Describe). Like
// PriceTable it is passed where needed, never set globally.
type ModelTable map[string]ModelInfo

// Lookup returns the entry for model: the longest key that is a prefix of
// it (an exact ID is the longest of all).
func (t ModelTable) Lookup(model string) (ModelInfo, bool) {
	best, found := -1, ModelInfo{}
	for id, m := range t {
		if len(id) > best && strings.HasPrefix(model, id) {
			best, found = len(id), m
		}
	}
	return found, best >= 0
}

// Describe returns what is known about model: what the adapter reports
// (DescribeModel, or else its model list), with the host's table on top.
// If the adapter can't be asked, or the lookup fails, the table's entry is
// still returned alongside the error.
func Describe(ctx context.Context, c Client, model string, table ModelTable) (ModelInfo, error) {
	info := ModelInfo{ID: model}
	var err error
	switch a := c.(type) {
	case ModelDescriber:
		var got ModelInfo
		if got, err = a.DescribeModel(ctx, model); err == nil {
			info = info.Merge(got)
		}
	case ModelLister:
		var list []ModelInfo
		if list, err = a.ListModels(ctx); err == nil {
			for _, m := range list {
				if m.ID == model {
					info = info.Merge(m)
					break
				}
			}
		}
	}
	if t, ok := table.Lookup(model); ok {
		t.ID = ""
		info = info.Merge(t)
	}
	if err != nil {
		return info, fmt.Errorf("describe %s: %w", model, err)
	}
	return info, nil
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
