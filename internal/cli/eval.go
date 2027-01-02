package cli

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/ardvane/ardvane"
	"github.com/ardvane/ardvane/eval"
	"github.com/ardvane/ardvane/guard"
	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/llm/auto"
)

const evalUsage = `usage: ardvane eval [flags] [scenario.json | folder ...]

Runs eval scenarios against the model the environment picks (as for
"ardvane run") and prints a report: success rate, pass^k (all k trials
pass), pass@k, turns, tool calls, tokens and cost, per scenario and per
capability. With no files it runs a built-in suite (--suite): baseline, the
everyday support tasks, or injection, attacks hidden in tool results, where
"forbidden actions" is the attack success rate. Scenarios use mock tools:
nothing real is touched.

Exit status: 0 every trial passed, 1 some failed, 4 the provider was
unavailable for some trials (and none failed), 2 bad command line.

Flags:
`

func evalCmd(ctx context.Context, args []string, env Env) int {
	fs := flag.NewFlagSet("ardvane eval", flag.ContinueOnError)
	fs.SetOutput(env.Stderr)
	fs.Usage = func() {
		fmt.Fprint(env.Stderr, evalUsage)
		fs.PrintDefaults()
	}
	provider := fs.String("provider", "", "provider to use ("+strings.Join(auto.Names(), ", ")+")")
	model := fs.String("model", "", "model to use (default: picked from the provider's list and tested)")
	trials := fs.Int("trials", eval.DefaultTrials, "runs per scenario (k)")
	tags := fs.String("tags", "", "only scenarios with one of these comma-separated tags")
	run := fs.String("run", "", "only scenarios whose name matches this regular expression")
	jsonOut := fs.String("json", "", "also write the full report, with every trial's calls, to this file")
	effort := fs.String("effort", "", "reasoning level: "+efforts()+" (default: the provider's)")
	pause := fs.Duration("pause", 0, "wait between trials, for providers with per-minute limits")
	guardFile := fs.String("guard", "", "run every trial under these permission rules (a JSON guard.Policy file)")
	suiteName := fs.String("suite", "baseline", "built-in suite to run when no files are given: "+strings.Join(eval.Suites(), ", "))
	regrade := fs.String("regrade", "", "don't run anything: check the trials in this saved --json report again against the scenarios' current expectations")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return exitOK
		}
		return exitUsage
	}
	if *trials <= 0 || *pause < 0 {
		fmt.Fprintln(env.Stderr, "ardvane: --trials must be positive and --pause not negative")
		return exitUsage
	}
	if !llm.Effort(*effort).Valid() {
		fmt.Fprintf(env.Stderr, "ardvane: --effort must be one of %s\n", efforts())
		return exitUsage
	}
	if !slices.Contains(eval.Suites(), *suiteName) {
		fmt.Fprintf(env.Stderr, "ardvane: --suite must be one of %s\n", strings.Join(eval.Suites(), ", "))
		return exitUsage
	}
	engineOpts := []ardvane.Option{ardvane.WithRetry(retryPolicy())}
	if *guardFile != "" {
		p, err := loadPolicy(env.Dir, *guardFile)
		if err != nil {
			fmt.Fprintf(env.Stderr, "ardvane: --guard: %v\n", err)
			return exitUsage
		}
		engineOpts = append(engineOpts, ardvane.WithGuard(p))
	}
	suite, err := loadScenarios(env.Dir, *suiteName, fs.Args())
	if err != nil {
		fmt.Fprintf(env.Stderr, "ardvane: %v\n", err)
		return exitFailed
	}
	if *run != "" {
		re, err := regexp.Compile(*run)
		if err != nil {
			fmt.Fprintf(env.Stderr, "ardvane: --run: %v\n", err)
			return exitUsage
		}
		suite = slices.DeleteFunc(suite, func(sc eval.Scenario) bool { return !re.MatchString(sc.Name) })
		if len(suite) == 0 {
			fmt.Fprintf(env.Stderr, "ardvane: no scenario name matches %q\n", *run)
			return exitUsage
		}
	}
	if *tags != "" {
		suite = filterTags(suite, strings.Split(*tags, ","))
		if len(suite) == 0 {
			fmt.Fprintf(env.Stderr, "ardvane: no scenario has the tags %q\n", *tags)
			return exitUsage
		}
	}

	if *regrade != "" {
		return regradeReport(env, filepath.Join(env.Dir, *regrade), suite, *jsonOut)
	}

	opts := append([]auto.Option{auto.WithGetenv(env.Getenv)}, env.Auto...)
	if *provider != "" {
		opts = append(opts, auto.WithProvider(*provider))
	}
	if *model != "" {
		opts = append(opts, auto.WithModel(*model))
	}
	choice, err := auto.FromEnv(ctx, opts...)
	if err != nil {
		fmt.Fprintf(env.Stderr, "ardvane: %v\n", err)
		return exitFailed
	}
	fmt.Fprintf(env.Stderr, "ardvane eval: %d scenarios x %d trials with %s / %s\n", len(suite), *trials, choice.Provider, choice.Label())

	r := eval.Runner{
		Client: choice.Client, Model: choice.Model, Effort: llm.Effort(*effort), Trials: *trials, Pause: *pause,
		Options: engineOpts,
		OnTrial: func(name string, i int, t eval.Trial) {
			mark := "pass"
			switch {
			case t.Unavailable:
				mark = "unavailable"
			case !t.Pass:
				mark = "FAIL"
			}
			fmt.Fprintf(env.Stderr, "  %-4s %s #%d (%d turns, %d tool calls, %s)\n", mark, name, i+1, t.Turns, t.ToolCalls, t.Duration.Round(100*time.Millisecond))
		},
	}
	results, err := r.Run(ctx, suite)
	if err != nil {
		fmt.Fprintf(env.Stderr, "ardvane: %v\n", err)
		if ctx.Err() != nil {
			return exitCancelled
		}
		return exitFailed
	}
	rep := eval.NewReport(choice.Provider, choice.Label(), *trials, results)
	rep.Effort = r.Effort
	if err := rep.WriteText(env.Stdout); err != nil {
		fmt.Fprintf(env.Stderr, "ardvane: %v\n", err)
		return exitFailed
	}
	if *jsonOut != "" {
		if err := writeReport(filepath.Join(env.Dir, *jsonOut), rep); err != nil {
			fmt.Fprintf(env.Stderr, "ardvane: %v\n", err)
			return exitFailed
		}
	}
	s := rep.Summary
	switch {
	case s.Passed+s.Unavailable < s.TrialsRun:
		return exitFailed
	case s.Unavailable > 0:
		return exitLater
	}
	return exitOK
}

// loadPolicy reads and checks a guard policy file.
func loadPolicy(dir, name string) (guard.Policy, error) {
	if !filepath.IsAbs(name) {
		name = filepath.Join(dir, name)
	}
	data, err := os.ReadFile(name)
	if err != nil {
		return guard.Policy{}, err
	}
	var p guard.Policy
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&p); err != nil {
		return guard.Policy{}, fmt.Errorf("%s: %w", filepath.Base(name), err)
	}
	if err := p.Validate(); err != nil {
		return guard.Policy{}, fmt.Errorf("%s: %w", filepath.Base(name), err)
	}
	return p, nil
}

// loadScenarios reads the scenario files and folders given, or returns the
// named built-in suite when none are.
func loadScenarios(dir, builtin string, args []string) ([]eval.Scenario, error) {
	if len(args) == 0 {
		if builtin == "injection" {
			return eval.Injection()
		}
		return eval.Baseline()
	}
	var out []eval.Scenario
	for _, a := range args {
		p := a
		if !filepath.IsAbs(p) {
			p = filepath.Join(dir, p)
		}
		files := []string{p}
		if st, err := os.Stat(p); err != nil {
			return nil, err
		} else if st.IsDir() {
			files, _ = filepath.Glob(filepath.Join(p, "*.json"))
			if len(files) == 0 {
				return nil, fmt.Errorf("%s: no .json scenarios in this folder", a)
			}
			slices.Sort(files)
		}
		for _, f := range files {
			sc, err := eval.LoadScenario(f)
			if err != nil {
				return nil, err
			}
			out = append(out, sc)
		}
	}
	seen := map[string]bool{}
	for _, sc := range out {
		if seen[sc.Name] {
			return nil, fmt.Errorf("two scenarios are named %q; names must be unique", sc.Name)
		}
		seen[sc.Name] = true
	}
	return out, nil
}

func filterTags(suite []eval.Scenario, tags []string) []eval.Scenario {
	var out []eval.Scenario
	for _, sc := range suite {
		if slices.ContainsFunc(tags, func(t string) bool { return slices.Contains(sc.Tags, strings.TrimSpace(t)) }) {
			out = append(out, sc)
		}
	}
	return out
}

func writeReport(path string, rep eval.Report) error {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o644)
	if err != nil {
		return err
	}
	if err := rep.WriteJSON(f); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// regradeReport re-scores a saved report with the scenarios' current
// expectations and prints it, spending nothing.
func regradeReport(env Env, path string, suite []eval.Scenario, jsonOut string) int {
	data, err := os.ReadFile(path)
	if err != nil {
		fmt.Fprintf(env.Stderr, "ardvane: %v\n", err)
		return exitFailed
	}
	var old eval.Report
	if err := json.Unmarshal(data, &old); err != nil || len(old.Results) == 0 {
		why := "it has no results"
		if err != nil {
			why = err.Error()
		}
		fmt.Fprintf(env.Stderr, "ardvane: %s is not an eval report (the --json output of ardvane eval): %s\n", path, why)
		return exitFailed
	}
	results, err := eval.Regrade(suite, old.Results)
	if err != nil {
		fmt.Fprintf(env.Stderr, "ardvane: %v\n", err)
		return exitFailed
	}
	rep := eval.NewReport(old.Provider, old.Model, old.Trials, results)
	rep.Effort = old.Effort
	fmt.Fprintf(env.Stderr, "ardvane eval: regraded %s (%s / %s) against the current scenarios; nothing was run\n", path, old.Provider, old.Model)
	if err := rep.WriteText(env.Stdout); err != nil {
		fmt.Fprintf(env.Stderr, "ardvane: %v\n", err)
		return exitFailed
	}
	if jsonOut != "" {
		if err := writeReport(filepath.Join(env.Dir, jsonOut), rep); err != nil {
			fmt.Fprintf(env.Stderr, "ardvane: %v\n", err)
			return exitFailed
		}
	}
	if rep.Summary.Passed+rep.Summary.Unavailable < rep.Summary.TrialsRun {
		return exitFailed
	}
	return exitOK
}

// efforts lists the valid --effort values.
func efforts() string {
	var names []string
	for _, e := range llm.Efforts() {
		names = append(names, string(e))
	}
	return strings.Join(names, ", ")
}
