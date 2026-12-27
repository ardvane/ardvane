package route

import (
	"errors"
	"fmt"

	"github.com/ardvane/ardvane/llm"
)

// checkEntries validates a chain's entries and fills in default names.
func checkEntries(entries []Entry) ([]Entry, error) {
	if len(entries) == 0 {
		return nil, errors.New("route: needs at least one entry")
	}
	out := make([]Entry, 0, len(entries))
	seen := map[string]bool{}
	for i, e := range entries {
		if e.Client == nil || e.Model == "" {
			return nil, fmt.Errorf("route: entry %d needs a client and a model", i)
		}
		if e.Name == "" {
			e.Name = e.Model
		}
		if seen[e.Name] {
			return nil, fmt.Errorf("route: entry name %q is used twice; set Entry.Name", e.Name)
		}
		seen[e.Name] = true
		out = append(out, e)
	}
	return out, nil
}

// historyFor returns msgs as entry name may receive them: assistant
// messages another entry wrote lose their provider state, and any left
// with no parts are dropped. Messages without an Origin count as entry
// first's.
func historyFor(msgs []llm.Message, name, first string) []llm.Message {
	var out []llm.Message
	for i, m := range msgs {
		origin := m.Origin
		if origin == "" {
			origin = first
		}
		if m.Role != llm.RoleAssistant || origin == name {
			if out != nil {
				out = append(out, m)
			}
			continue
		}
		if out == nil {
			out = append(make([]llm.Message, 0, len(msgs)), msgs[:i]...)
		}
		if s := m.WithoutProviderState(); len(s.Parts) > 0 {
			out = append(out, s)
		}
	}
	if out == nil {
		return msgs // nothing to change: no copy
	}
	return out
}
