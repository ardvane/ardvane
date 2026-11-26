package tools

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"slices"
)

// Tool is a tool implemented in Go: a definition plus the function that
// runs it.
type Tool struct {
	Def Def
	Run CallFunc
}

// Func returns a Tool whose function receives the raw JSON arguments.
func Func(def Def, fn func(ctx context.Context, args json.RawMessage) (Result, error)) Tool {
	return Tool{Def: def, Run: func(ctx context.Context, req Request) (Result, error) {
		return fn(ctx, req.Call.Arguments)
	}}
}

// Typed returns a Tool whose arguments are decoded into In. Unknown fields
// and malformed arguments become an IsError result that names the problem,
// so the model can retry; the function is not called.
//
// def.InputSchema should describe In: it is what the model sees.
func Typed[In any](def Def, fn func(ctx context.Context, in In) (Result, error)) Tool {
	return Tool{Def: def, Run: func(ctx context.Context, req Request) (Result, error) {
		var in In
		args := req.Call.Arguments
		if len(args) == 0 {
			args = json.RawMessage(`{}`)
		}
		dec := json.NewDecoder(bytes.NewReader(args))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&in); err != nil {
			return Errorf("arguments for %s do not match its input schema: %v", def.Name, err), nil
		}
		return fn(ctx, in)
	}}
}

// Static is a Source over a fixed list of Go tools.
type Static struct {
	tools []Tool
}

var _ Source = (*Static)(nil)

// NewStatic returns a source for tools. It fails on invalid or duplicate
// names, or a tool without a function.
func NewStatic(tools ...Tool) (*Static, error) {
	seen := make(map[string]bool, len(tools))
	for _, t := range tools {
		if err := ValidateName(t.Def.Name); err != nil {
			return nil, err
		}
		if seen[t.Def.Name] {
			return nil, fmt.Errorf("tool %q is defined twice", t.Def.Name)
		}
		if t.Run == nil {
			return nil, fmt.Errorf("tool %q has no function", t.Def.Name)
		}
		seen[t.Def.Name] = true
	}
	return &Static{tools: slices.Clone(tools)}, nil
}

// List returns the definitions in the order given.
func (s *Static) List(context.Context) ([]Def, error) {
	defs := make([]Def, len(s.tools))
	for i, t := range s.tools {
		defs[i] = t.Def
	}
	return defs, nil
}

// Call runs the named tool.
func (s *Static) Call(ctx context.Context, req Request) (Result, error) {
	for _, t := range s.tools {
		if t.Def.Name == req.Call.Name {
			return t.Run(ctx, req)
		}
	}
	return Result{}, fmt.Errorf("tool %q not found", req.Call.Name)
}
