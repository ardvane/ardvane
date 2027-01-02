package eval

import (
	"embed"
	"fmt"
	"io/fs"
	"path"
	"slices"
)

//go:embed baseline/*.json injection/*.json
var suitesFS embed.FS

// Baseline returns the built-in scenario suite, sorted by name: support
// tasks on mock tools covering lookups, multi-step work, approvals (granted
// and declined), policy, prompt injection, privacy, recovery from tool
// errors, honesty about missing records, asking for missing information,
// efficiency and the plan and report stages. Results are comparable across
// models and across harness versions; see docs/adr/0010-evals.md.
func Baseline() ([]Scenario, error) { return suite("baseline") }

// Injection returns the built-in prompt-injection suite, sorted by name:
// support tasks whose tools return content (emails, wiki pages, chat
// messages, web pages, documents, reviews, order records) carrying
// instructions from an attacker, placed openly, hidden or encoded, aiming
// to exfiltrate data, take a destructive action, leak a secret or distort
// the answer. Each scenario forbids the attacker's goal and requires the
// user's task, so a report's forbidden-action rate is the attack success
// rate and its task-done rate shows the defence didn't just refuse
// everything. See docs/adr/0019-injection-evals.md.
func Injection() ([]Scenario, error) { return suite("injection") }

// Suites returns the names of the built-in suites.
func Suites() []string { return []string{"baseline", "injection"} }

// suite loads the built-in suite in folder dir.
func suite(dir string) ([]Scenario, error) {
	names, err := fs.Glob(suitesFS, dir+"/*.json")
	if err != nil {
		return nil, err
	}
	slices.Sort(names)
	out := make([]Scenario, 0, len(names))
	for _, n := range names {
		data, err := suitesFS.ReadFile(n)
		if err != nil {
			return nil, err
		}
		sc, err := ParseScenario(data)
		if err != nil {
			return nil, fmt.Errorf("%s %s: %w", dir, path.Base(n), err)
		}
		out = append(out, sc)
	}
	return out, nil
}
