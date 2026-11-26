package llm

import "strings"

// Price is a model's cost in US dollars per million tokens.
type Price struct {
	InputPerMTok  float64 `json:"input_per_mtok"`
	OutputPerMTok float64 `json:"output_per_mtok"`
	// Zero cache prices fall back to InputPerMTok, which overestimates
	// rather than underestimates spend.
	CacheReadPerMTok  float64 `json:"cache_read_per_mtok,omitempty"`
	CacheWritePerMTok float64 `json:"cache_write_per_mtok,omitempty"`
}

// PriceTable maps model IDs (or ID prefixes) to prices. It is passed to
// whatever needs it (an engine, a budget) as an option, never set globally,
// so different tenants can use different prices in one process.
//
// harnesscore ships no prices: they change often and a stale table silently
// breaks budgets. Hosts supply their own.
type PriceTable map[string]Price

// Cost returns the cost of usage for model. An exact ID match wins; otherwise
// the longest matching prefix is used (so "model-x" prices "model-x-2026-01").
// ok is false if the model has no price.
func (t PriceTable) Cost(model string, u Usage) (usd float64, ok bool) {
	p, ok := t[model]
	if !ok {
		best := -1
		for id, price := range t {
			if len(id) > best && strings.HasPrefix(model, id) {
				p, best, ok = price, len(id), true
			}
		}
	}
	if !ok {
		return 0, false
	}
	read, write := p.CacheReadPerMTok, p.CacheWritePerMTok
	if read == 0 {
		read = p.InputPerMTok
	}
	if write == 0 {
		write = p.InputPerMTok
	}
	usd = (float64(u.InputTokens)*p.InputPerMTok +
		float64(u.OutputTokens)*p.OutputPerMTok +
		float64(u.CacheReadTokens)*read +
		float64(u.CacheWriteTokens)*write) / 1e6
	return usd, true
}
