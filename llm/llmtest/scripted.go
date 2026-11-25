// Package llmtest provides test doubles for llm.Client.
package llmtest

import (
	"context"
	"fmt"
	"sync"

	"github.com/harnesscore/harnesscore/llm"
)

// Step is one scripted reply: a response, or an error to return instead.
type Step struct {
	Response llm.Response
	Err      error
}

// Scripted is an llm.Client that returns scripted steps in order and records
// every request it receives. When the script runs out it fails the call
// instead of inventing a reply, so a test can't pass by accident.
type Scripted struct {
	mu       sync.Mutex
	steps    []Step
	requests []llm.Request
}

var _ llm.Client = (*Scripted)(nil)

// NewScripted returns a client that plays the given steps in order.
func NewScripted(steps ...Step) *Scripted {
	return &Scripted{steps: steps}
}

// Reply is a step whose assistant message is the given parts. The stop reason
// is tool_use if any part is a tool call, else end_turn.
func Reply(parts ...llm.Part) Step {
	stop := llm.StopEndTurn
	for _, p := range parts {
		if p.Type == llm.PartToolCall {
			stop = llm.StopToolUse
		}
	}
	return Step{Response: llm.Response{
		Message:    llm.Message{Role: llm.RoleAssistant, Parts: parts},
		StopReason: stop,
		Model:      "scripted",
	}}
}

// Fail is a step that returns err.
func Fail(err error) Step { return Step{Err: err} }

// Chat validates the request, records it, and returns the next step.
func (s *Scripted) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	if err := ctx.Err(); err != nil {
		return llm.Response{}, err
	}
	if err := req.Validate(); err != nil {
		return llm.Response{}, fmt.Errorf("llmtest: invalid request: %w", err)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.requests = append(s.requests, req)
	if len(s.steps) == 0 {
		return llm.Response{}, fmt.Errorf("llmtest: script exhausted after %d calls", len(s.requests)-1)
	}
	step := s.steps[0]
	s.steps = s.steps[1:]
	return step.Response, step.Err
}

// Requests returns a copy of the requests received so far.
func (s *Scripted) Requests() []llm.Request {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]llm.Request(nil), s.requests...)
}

// Remaining returns how many scripted steps have not been used.
func (s *Scripted) Remaining() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.steps)
}
