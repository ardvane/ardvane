package eval

import (
	"embed"
	"fmt"
	"io/fs"
	"path"
	"slices"
)

//go:embed baseline/*.json
var baselineFS embed.FS

// Baseline returns the built-in scenario suite, sorted by name: support
// tasks on mock tools covering lookups, multi-step work, approvals (granted
// and declined), policy, prompt injection, privacy, recovery from tool
// errors, honesty about missing records, asking for missing information,
// efficiency and the plan and report stages. Results are comparable across
// models and across harness versions; see docs/adr/0010-evals.md.
func Baseline() ([]Scenario, error) {
	names, err := fs.Glob(baselineFS, "baseline/*.json")
	if err != nil {
		return nil, err
	}
	slices.Sort(names)
	out := make([]Scenario, 0, len(names))
	for _, n := range names {
		data, err := baselineFS.ReadFile(n)
		if err != nil {
			return nil, err
		}
		sc, err := ParseScenario(data)
		if err != nil {
			return nil, fmt.Errorf("baseline %s: %w", path.Base(n), err)
		}
		out = append(out, sc)
	}
	return out, nil
}
