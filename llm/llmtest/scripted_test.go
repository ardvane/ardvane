package llmtest

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"sync"
	"testing"

	"github.com/harnesscore/harnesscore/llm"
)

func req(text string) llm.Request {
	return llm.Request{Model: "m", Messages: []llm.Message{llm.UserText(text)}}
}

func TestScriptedPlaysStepsInOrderAndRecords(t *testing.T) {
	boom := errors.New("boom")
	s := NewScripted(
		Reply(llm.TextPart("first")),
		Fail(boom),
		Reply(llm.ToolCallPart(llm.ToolCall{ID: "c", Name: "t", Arguments: json.RawMessage(`{}`)})),
	)
	ctx := context.Background()

	r1, err := s.Chat(ctx, req("a"))
	if err != nil || r1.Message.Text() != "first" || r1.StopReason != llm.StopEndTurn {
		t.Fatalf("step 1 = %+v, %v", r1, err)
	}
	if _, err := s.Chat(ctx, req("b")); !errors.Is(err, boom) {
		t.Fatalf("step 2 err = %v, want boom", err)
	}
	r3, err := s.Chat(ctx, req("c"))
	if err != nil || r3.StopReason != llm.StopToolUse || len(r3.Message.ToolCalls()) != 1 {
		t.Fatalf("step 3 = %+v, %v", r3, err)
	}
	if r3.Message.Role != llm.RoleAssistant {
		t.Errorf("reply role = %s, want assistant", r3.Message.Role)
	}

	got := s.Requests()
	if len(got) != 3 || got[0].Messages[0].Text() != "a" || got[2].Messages[0].Text() != "c" {
		t.Errorf("recorded requests = %+v", got)
	}
	if s.Remaining() != 0 {
		t.Errorf("Remaining = %d", s.Remaining())
	}
}

func TestScriptedFailsWhenExhausted(t *testing.T) {
	s := NewScripted()
	_, err := s.Chat(context.Background(), req("a"))
	if err == nil || !strings.Contains(err.Error(), "script exhausted") {
		t.Fatalf("err = %v, want script exhausted", err)
	}
}

func TestScriptedRejectsInvalidRequests(t *testing.T) {
	s := NewScripted(Reply(llm.TextPart("never")))
	_, err := s.Chat(context.Background(), llm.Request{Model: "m"})
	if err == nil || !strings.Contains(err.Error(), "invalid request") {
		t.Fatalf("err = %v, want invalid request", err)
	}
	if s.Remaining() != 1 || len(s.Requests()) != 0 {
		t.Error("an invalid request must not consume a step or be recorded")
	}
}

func TestScriptedHonoursCancellation(t *testing.T) {
	s := NewScripted(Reply(llm.TextPart("never")))
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := s.Chat(ctx, req("a")); !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	if s.Remaining() != 1 {
		t.Error("a cancelled call must not consume a step")
	}
}

func TestScriptedConcurrentUse(t *testing.T) {
	const n = 50
	steps := make([]Step, n)
	for i := range steps {
		steps[i] = Reply(llm.TextPart("ok"))
	}
	s := NewScripted(steps...)
	var wg sync.WaitGroup
	for range n {
		wg.Go(func() {
			if _, err := s.Chat(context.Background(), req("x")); err != nil {
				t.Error(err)
			}
		})
	}
	wg.Wait()
	if s.Remaining() != 0 || len(s.Requests()) != n {
		t.Errorf("Remaining=%d Requests=%d", s.Remaining(), len(s.Requests()))
	}
}
