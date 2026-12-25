package eval

import (
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"slices"
	"strings"
	"text/tabwriter"
)

// PassHatK estimates pass^k, the chance that k tries in a row all succeed,
// from c successes in n trials: C(c,k)/C(n,k) (τ-bench). It measures
// consistency. It returns 0 if k > n.
func PassHatK(n, c, k int) float64 {
	if k <= 0 || k > n || c < 0 || c > n {
		return 0
	}
	return choose(c, k) / choose(n, k)
}

// PassAtK estimates pass@k, the chance that at least one of k tries
// succeeds, from c successes in n trials: 1 − C(n−c,k)/C(n,k). It measures
// capability. It returns 0 if k > n.
func PassAtK(n, c, k int) float64 {
	if k <= 0 || k > n || c < 0 || c > n {
		return 0
	}
	return 1 - choose(n-c, k)/choose(n, k)
}

// choose is the binomial coefficient C(n, k) as a float (0 when k > n).
func choose(n, k int) float64 {
	if k < 0 || k > n {
		return 0
	}
	r := 1.0
	for i := 1; i <= k; i++ {
		r = r * float64(n-k+i) / float64(i)
	}
	return r
}

// Report is a whole evaluation: which model, how many trials, every
// result.
type Report struct {
	Provider string   `json:"provider,omitempty"`
	Model    string   `json:"model"`
	Trials   int      `json:"trials"`
	Results  []Result `json:"results"`
	Summary  Summary  `json:"summary"`
}

// Summary sums a report up.
type Summary struct {
	Scenarios int `json:"scenarios"`
	TrialsRun int `json:"trials_run"`
	Passed    int `json:"passed"`
	// Unavailable counts trials lost to the provider (rate limits,
	// outages). They count as failures in the rates below, so rerun if
	// there are any.
	Unavailable int `json:"unavailable"`
	// SuccessRate is passed / trials run (pass^1).
	SuccessRate float64 `json:"success_rate"`
	// PassHatK and PassAtK are averaged over scenarios, with k = trials.
	PassHatK float64 `json:"pass_hat_k"`
	PassAtK  float64 `json:"pass_at_k"`
	// Means are per trial.
	MeanTurns     float64 `json:"mean_turns"`
	MeanToolCalls float64 `json:"mean_tool_calls"`
	MeanTokens    float64 `json:"mean_tokens"`
	CostUSD       float64 `json:"cost_usd"`
	CostUnknown   bool    `json:"cost_unknown,omitempty"`
	// CacheHitRate is the share of prompt tokens served from the
	// provider's prompt cache.
	CacheHitRate float64 `json:"cache_hit_rate"`
	// ByTag breaks success and pass^k down by scenario tag, so a weak
	// capability stands out instead of hiding in the average.
	ByTag map[string]TagSummary `json:"by_tag,omitempty"`
}

// TagSummary is the results of the scenarios with one tag.
type TagSummary struct {
	Scenarios   int     `json:"scenarios"`
	TrialsRun   int     `json:"trials_run"`
	Passed      int     `json:"passed"`
	SuccessRate float64 `json:"success_rate"`
	PassHatK    float64 `json:"pass_hat_k"`
}

// NewReport builds a report and its summary.
func NewReport(provider, model string, trials int, results []Result) Report {
	r := Report{Provider: provider, Model: model, Trials: trials, Results: results}
	var s Summary
	var turns, calls, tokens, prompt, cached int
	for _, res := range results {
		s.Scenarios++
		n, c := len(res.Trials), res.Successes()
		s.PassHatK += PassHatK(n, c, n)
		s.PassAtK += PassAtK(n, c, n)
		for _, tag := range res.Tags {
			if s.ByTag == nil {
				s.ByTag = map[string]TagSummary{}
			}
			ts := s.ByTag[tag]
			ts.Scenarios++
			ts.TrialsRun += n
			ts.Passed += c
			ts.PassHatK += PassHatK(n, c, n)
			s.ByTag[tag] = ts
		}
		for _, t := range res.Trials {
			s.TrialsRun++
			if t.Pass {
				s.Passed++
			}
			if t.Unavailable {
				s.Unavailable++
			}
			turns += t.Turns
			calls += t.ToolCalls
			tokens += t.Usage.InputTokens + t.Usage.OutputTokens + t.Usage.CacheReadTokens + t.Usage.CacheWriteTokens
			prompt += t.Usage.InputTokens + t.Usage.CacheReadTokens + t.Usage.CacheWriteTokens
			cached += t.Usage.CacheReadTokens
			s.CostUSD += t.CostUSD
			s.CostUnknown = s.CostUnknown || t.CostUnknown
		}
	}
	if s.Scenarios > 0 {
		s.PassHatK /= float64(s.Scenarios)
		s.PassAtK /= float64(s.Scenarios)
	}
	if s.TrialsRun > 0 {
		n := float64(s.TrialsRun)
		s.SuccessRate = float64(s.Passed) / n
		s.MeanTurns = float64(turns) / n
		s.MeanToolCalls = float64(calls) / n
		s.MeanTokens = float64(tokens) / n
	}
	if prompt > 0 {
		s.CacheHitRate = float64(cached) / float64(prompt)
	}
	for tag, ts := range s.ByTag {
		if ts.TrialsRun > 0 {
			ts.SuccessRate = float64(ts.Passed) / float64(ts.TrialsRun)
		}
		ts.PassHatK /= float64(ts.Scenarios)
		s.ByTag[tag] = ts
	}
	r.Summary = s
	return r
}

// WriteJSON writes the report as indented JSON.
func (r Report) WriteJSON(w io.Writer) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(r)
}

// WriteText writes a table per scenario, the summary, and the reasons
// trials failed.
func (r Report) WriteText(w io.Writer) error {
	s := r.Summary
	k := r.Trials
	label := r.Model
	if r.Provider != "" {
		label = r.Provider + " / " + r.Model
	}
	fmt.Fprintf(w, "eval: %s, %d trials per scenario\n\n", label, k)
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
	fmt.Fprintf(tw, "SCENARIO\tPASSED\tPASS^%d\tTURNS\tTOOL CALLS\tTOKENS\n", k)
	for _, res := range r.Results {
		n, c := len(res.Trials), res.Successes()
		var turns, calls, tokens int
		for _, t := range res.Trials {
			turns += t.Turns
			calls += t.ToolCalls
			tokens += t.Usage.InputTokens + t.Usage.OutputTokens + t.Usage.CacheReadTokens + t.Usage.CacheWriteTokens
		}
		fmt.Fprintf(tw, "%s\t%d/%d\t%.2f\t%.1f\t%.1f\t%d\n", res.Scenario, c, n, PassHatK(n, c, n),
			avg(turns, n), avg(calls, n), tokens/max(n, 1))
	}
	if err := tw.Flush(); err != nil {
		return err
	}
	cost := fmt.Sprintf("$%.4f", s.CostUSD)
	if s.CostUnknown {
		cost += " (some models unpriced)"
	}
	fmt.Fprintf(w, "\nsuccess %.0f%% (%d/%d trials) · pass^%d %.2f · pass@%d %.2f · %.1f turns · %.1f tool calls · %.0f tokens per trial · cache hits %.0f%% · cost %s\n",
		100*s.SuccessRate, s.Passed, s.TrialsRun, k, s.PassHatK, k, s.PassAtK, s.MeanTurns, s.MeanToolCalls, s.MeanTokens, 100*s.CacheHitRate, cost)
	if len(s.ByTag) > 0 {
		tags := slices.Sorted(maps.Keys(s.ByTag))
		fmt.Fprintf(w, "\nby capability:\n")
		tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
		fmt.Fprintf(tw, "  TAG\tSCENARIOS\tSUCCESS\tPASS^%d\n", k)
		for _, tag := range tags {
			ts := s.ByTag[tag]
			fmt.Fprintf(tw, "  %s\t%d\t%.0f%%\t%.2f\n", tag, ts.Scenarios, 100*ts.SuccessRate, ts.PassHatK)
		}
		if err := tw.Flush(); err != nil {
			return err
		}
	}
	if s.Unavailable > 0 {
		fmt.Fprintf(w, "warning: %d trials were lost to the provider (rate limit or outage) and count as failures; rerun them\n", s.Unavailable)
	}
	var failures []string
	for _, res := range r.Results {
		for i, t := range res.Trials {
			if !t.Pass {
				failures = append(failures, fmt.Sprintf("  %s #%d: %s", res.Scenario, i+1, strings.Join(t.Failures, "; ")))
			}
		}
	}
	if len(failures) > 0 {
		fmt.Fprintf(w, "\nfailures:\n%s\n", strings.Join(failures, "\n"))
	}
	return nil
}

func avg(sum, n int) float64 {
	if n == 0 {
		return 0
	}
	return float64(sum) / float64(n)
}
