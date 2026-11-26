package tools

import (
	"context"
	"fmt"
	"sync"
)

// Set combines several sources into one. Tool names must be unique across
// sources: a clash is an error, never a silent override, so one source
// can't shadow another's tool.
type Set struct {
	sources []Source

	mu     sync.Mutex
	routes map[string]Source // from the last List
}

var _ Source = (*Set)(nil)

// NewSet returns a Set over sources, in order.
func NewSet(sources ...Source) *Set {
	return &Set{sources: sources}
}

// List lists every source and remembers which source owns each tool.
func (s *Set) List(ctx context.Context) ([]Def, error) {
	var defs []Def
	routes := make(map[string]Source)
	for i, src := range s.sources {
		list, err := src.List(ctx)
		if err != nil {
			return nil, fmt.Errorf("tool source %d: %w", i, err)
		}
		for _, d := range list {
			if err := ValidateName(d.Name); err != nil {
				return nil, fmt.Errorf("tool source %d: %w", i, err)
			}
			if _, dup := routes[d.Name]; dup {
				return nil, fmt.Errorf("tool %q is offered by more than one source", d.Name)
			}
			routes[d.Name] = src
			defs = append(defs, d)
		}
	}
	s.mu.Lock()
	s.routes = routes
	s.mu.Unlock()
	return defs, nil
}

// Call routes the call to the source that listed the tool. Call List first.
func (s *Set) Call(ctx context.Context, req Request) (Result, error) {
	s.mu.Lock()
	src := s.routes[req.Call.Name]
	s.mu.Unlock()
	if src == nil {
		return Result{}, fmt.Errorf("tool %q not found (was List called?)", req.Call.Name)
	}
	return src.Call(ctx, req)
}
