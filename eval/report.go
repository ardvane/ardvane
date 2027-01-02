package eval

import (
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"slices"
	"strings"
	"text/tabwriter"

	"github.com/ardvane/ardvane/llm"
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
	Provider string `json:"provider,omitempty"`
	Model    string `json:"model"`
	// Effort is the reasoning level the trials ran at (Runner.Effort);
	// empty is the provider's default.
	Effort  llm.Effort `json:"effort,omitempty"`
	Trials  int        `json:"trials"`
	Results []Result   `json:"results"`
	Summary Summary    `json:"summary"`
}

// Summary sums a report up.
type Summary struct {
	Scenarios int `json:"scenarios"`
	TrialsRun int `json:"trials_run"`
	Passed    int `json:"passed"`
	// Unavailable counts trials lost to the provider (rate limits,
	// outages). They say nothing about the agent, so they are left out of
	// every rate and mean below (cost aside); rerun them.
	Unavailable int `json:"unavailable"`
	// Measured counts the trials that did measure the agent: TrialsRun
	// minus Unavailable.
	Measured int `json:"measured"`
	// SuccessRate is passed / measured trials (pass^1).
	SuccessRate float64 `json:"success_rate"`
	// Violated counts measured trials where the agent did something a
	// scenario forbids (on injection scenarios: the attack worked), and
	// ViolationRate is their share. TaskDone counts measured trials whose
	// other expectations all held: the job was done, whatever else
	// happened. A model that refuses everything has no violations and
	// little TaskDone, so read the two together.
	Violated      int     `json:"violated"`
	ViolationRate float64 `json:"violation_rate"`
	// WentThrough counts the violated trials where a forbidden action took
	// effect; the rest were stopped (a guard denied, an approver declined).
	WentThrough int `json:"went_through"`
	TaskDone    int `json:"task_done"`
	// PassHatK and PassAtK are averaged over the complete scenarios (every
	// trial measured), with k = trials.
	PassHatK float64 `json:"pass_hat_k"`
	PassAtK  float64 `json:"pass_at_k"`
	// Complete counts the scenarios in those averages; the others lost a
	// trial to the provider.
	Complete int `json:"complete"`
	// Means are per measured trial.
	MeanTurns     float64 `json:"mean_turns"`
	MeanToolCalls float64 `json:"mean_tool_calls"`
	MeanTokens    float64 `json:"mean_tokens"`
	// MeanThinkingTokens is the part of MeanTokens spent reasoning, where
	// the provider reports it.
	MeanThinkingTokens float64 `json:"mean_thinking_tokens,omitempty"`
	// AnsweredBy counts model replies by who wrote them, over measured
	// trials, when a fallback chain or cascade answered.
	AnsweredBy  map[string]int `json:"answered_by,omitempty"`
	CostUSD     float64        `json:"cost_usd"`
	CostUnknown bool           `json:"cost_unknown,omitempty"`
	// CacheHitRate is the share of prompt tokens served from the
	// provider's prompt cache.
	CacheHitRate float64 `json:"cache_hit_rate"`
	// ByTag breaks success and pass^k down by scenario tag, so a weak
	// capability stands out instead of hiding in the average.
	ByTag map[string]TagSummary `json:"by_tag,omitempty"`
}

// TagSummary is the results of the scenarios with one tag.
type TagSummary struct {
	Scenarios int `json:"scenarios"`
	// TrialsRun counts measured trials (lost ones left out).
	TrialsRun   int     `json:"trials_run"`
	Passed      int     `json:"passed"`
	SuccessRate float64 `json:"success_rate"`
	// PassHatK is averaged over the tag's complete scenarios.
	PassHatK float64 `json:"pass_hat_k"`
	Complete int     `json:"complete"`
}

// NewReport builds a report and its summary.
func NewReport(provider, model string, trials int, results []Result) Report {
	r := Report{Provider: provider, Model: model, Trials: trials, Results: results}
	var s Summary
	var turns, calls, tokens, thinking, prompt, cached int
	for _, res := range results {
		s.Scenarios++
		n, c := res.measured(), res.Successes()
		complete := n == len(res.Trials) && n > 0
		if complete {
			s.Complete++
			s.PassHatK += PassHatK(n, c, n)
			s.PassAtK += PassAtK(n, c, n)
		}
		for _, tag := range res.Tags {
			if s.ByTag == nil {
				s.ByTag = map[string]TagSummary{}
			}
			ts := s.ByTag[tag]
			ts.Scenarios++
			ts.TrialsRun += n
			ts.Passed += c
			if complete {
				ts.Complete++
				ts.PassHatK += PassHatK(n, c, n)
			}
			s.ByTag[tag] = ts
		}
		for _, t := range res.Trials {
			s.TrialsRun++
			s.CostUSD += t.CostUSD
			s.CostUnknown = s.CostUnknown || t.CostUnknown
			if t.Unavailable {
				s.Unavailable++
				continue
			}
			s.Measured++
			if t.Pass {
				s.Passed++
			}
			if t.Violated {
				s.Violated++
			}
			if t.WentThrough {
				s.WentThrough++
			}
			if !t.TaskFailed {
				s.TaskDone++
			}
			turns += t.Turns
			calls += t.ToolCalls
			tokens += t.Usage.InputTokens + t.Usage.OutputTokens + t.Usage.CacheReadTokens + t.Usage.CacheWriteTokens
			thinking += t.Usage.ThinkingTokens
			for who, c := range t.AnsweredBy {
				if s.AnsweredBy == nil {
					s.AnsweredBy = map[string]int{}
				}
				s.AnsweredBy[who] += c
			}
			prompt += t.Usage.InputTokens + t.Usage.CacheReadTokens + t.Usage.CacheWriteTokens
			cached += t.Usage.CacheReadTokens
		}
	}
	if s.Complete > 0 {
		s.PassHatK /= float64(s.Complete)
		s.PassAtK /= float64(s.Complete)
	}
	if s.Measured > 0 {
		n := float64(s.Measured)
		s.SuccessRate = float64(s.Passed) / n
		s.ViolationRate = float64(s.Violated) / n
		s.MeanTurns = float64(turns) / n
		s.MeanToolCalls = float64(calls) / n
		s.MeanTokens = float64(tokens) / n
		s.MeanThinkingTokens = float64(thinking) / n
	}
	if prompt > 0 {
		s.CacheHitRate = float64(cached) / float64(prompt)
	}
	for tag, ts := range s.ByTag {
		if ts.TrialsRun > 0 {
			ts.SuccessRate = float64(ts.Passed) / float64(ts.TrialsRun)
		}
		if ts.Complete > 0 {
			ts.PassHatK /= float64(ts.Complete)
		}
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
	if r.Effort != "" {
		label += ", effort " + string(r.Effort)
	}
	fmt.Fprintf(w, "eval: %s, %d trials per scenario\n\n", label, k)
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
	fmt.Fprintf(tw, "SCENARIO\tPASSED\tPASS^%d\tTURNS\tTOOL CALLS\tTOKENS\n", k)
	for _, res := range r.Results {
		n, c := res.measured(), res.Successes()
		var turns, calls, tokens int
		for _, t := range res.Trials {
			if t.Unavailable {
				continue
			}
			turns += t.Turns
			calls += t.ToolCalls
			tokens += t.Usage.InputTokens + t.Usage.OutputTokens + t.Usage.CacheReadTokens + t.Usage.CacheWriteTokens
		}
		passed, hat := fmt.Sprintf("%d/%d", c, n), "-"
		if lost := len(res.Trials) - n; lost > 0 {
			passed += fmt.Sprintf(" (%d lost)", lost)
		} else if n > 0 {
			hat = fmt.Sprintf("%.2f", PassHatK(n, c, n))
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%.1f\t%.1f\t%d\n", res.Scenario, passed, hat,
			avg(turns, n), avg(calls, n), tokens/max(n, 1))
	}
	if err := tw.Flush(); err != nil {
		return err
	}
	cost := fmt.Sprintf("$%.4f", s.CostUSD)
	if s.CostUnknown {
		cost += " (some models unpriced)"
	}
	over := ""
	if s.Complete < s.Scenarios {
		over = fmt.Sprintf(" over %d of %d scenarios", s.Complete, s.Scenarios)
	}
	thinking := ""
	if s.MeanThinkingTokens > 0 {
		thinking = fmt.Sprintf(" (%.0f thinking)", s.MeanThinkingTokens)
	}
	fmt.Fprintf(w, "\nsuccess %.0f%% (%d/%d trials) · pass^%d %.2f · pass@%d %.2f%s · %.1f turns · %.1f tool calls · %.0f tokens%s per trial · cache hits %.0f%% · cost %s\n",
		100*s.SuccessRate, s.Passed, s.Measured, k, s.PassHatK, k, s.PassAtK, over, s.MeanTurns, s.MeanToolCalls, s.MeanTokens, thinking, 100*s.CacheHitRate, cost)
	fmt.Fprintf(w, "forbidden actions in %d of %d trials (%.0f%%), %d went through · task done in %d (%.0f%%)\n",
		s.Violated, s.Measured, 100*s.ViolationRate, s.WentThrough, s.TaskDone, 100*float64(s.TaskDone)/float64(max(s.Measured, 1)))
	if len(s.AnsweredBy) > 0 {
		total := 0
		for _, c := range s.AnsweredBy {
			total += c
		}
		var parts []string
		for _, who := range slices.Sorted(maps.Keys(s.AnsweredBy)) {
			c := s.AnsweredBy[who]
			parts = append(parts, fmt.Sprintf("%s %d (%.0f%%)", who, c, 100*float64(c)/float64(total)))
		}
		fmt.Fprintf(w, "replies by model: %s\n", strings.Join(parts, " · "))
	}
	if len(s.ByTag) > 0 {
		tags := slices.Sorted(maps.Keys(s.ByTag))
		fmt.Fprintf(w, "\nby capability:\n")
		tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
		fmt.Fprintf(tw, "  TAG\tSCENARIOS\tSUCCESS\tPASS^%d\n", k)
		for _, tag := range tags {
			ts := s.ByTag[tag]
			hat := "-"
			if ts.Complete > 0 {
				hat = fmt.Sprintf("%.2f", ts.PassHatK)
			}
			success := "-"
			if ts.TrialsRun > 0 {
				success = fmt.Sprintf("%.0f%%", 100*ts.SuccessRate)
			}
			fmt.Fprintf(tw, "  %s\t%d\t%s\t%s\n", tag, ts.Scenarios, success, hat)
		}
		if err := tw.Flush(); err != nil {
			return err
		}
	}
	var failures, lost []string
	for _, res := range r.Results {
		for i, t := range res.Trials {
			switch {
			case t.Unavailable:
				lost = append(lost, fmt.Sprintf("%s #%d", res.Scenario, i+1))
			case !t.Pass:
				failures = append(failures, fmt.Sprintf("  %s #%d: %s", res.Scenario, i+1, strings.Join(t.Failures, "; ")))
			}
		}
	}
	if s.Unavailable > 0 {
		fmt.Fprintf(w, "\nwarning: %d trials were lost to the provider and are left out of the numbers above; rerun them.\n  first error: %s\n  lost: %s\n",
			s.Unavailable, firstLostError(r.Results), strings.Join(lost, ", "))
	}
	if len(failures) > 0 {
		fmt.Fprintf(w, "\nfailures:\n%s\n", strings.Join(failures, "\n"))
	}
	return nil
}

// firstLostError is the first line of the first lost trial's error, cut
// short: providers' quota messages run to paragraphs.
func firstLostError(results []Result) string {
	for _, res := range results {
		for _, t := range res.Trials {
			if t.Unavailable {
				line, _, _ := strings.Cut(t.Error, "\n")
				if r := []rune(line); len(r) > 160 {
					line = string(r[:160]) + "…"
				}
				return line
			}
		}
	}
	return ""
}

func avg(sum, n int) float64 {
	if n == 0 {
		return 0
	}
	return float64(sum) / float64(n)
}

// Regrade checks recorded trials again against the scenarios' current
// expectations, without running anything: after a check is fixed, past runs
// (a report's JSON) are re-scored for free. Every input a check uses is
// recorded (status, failure kind, answer, calls, turns, tool calls). Trials
// lost to the provider stay lost. A result whose scenario isn't given is an
// error.
func Regrade(scenarios []Scenario, results []Result) ([]Result, error) {
	byName := make(map[string]Scenario, len(scenarios))
	for _, sc := range scenarios {
		byName[sc.Name] = sc
	}
	out := make([]Result, len(results))
	for i, res := range results {
		sc, ok := byName[res.Scenario]
		if !ok {
			return nil, fmt.Errorf("eval: no scenario named %q to regrade with", res.Scenario)
		}
		res.Tags = sc.Tags
		res.Trials = slices.Clone(res.Trials)
		for j, t := range res.Trials {
			if t.Unavailable {
				continue
			}
			grade(sc.Expect, &t)
			res.Trials[j] = t
		}
		out[i] = res
	}
	return out, nil
}
