package harnesscore

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/harnesscore/harnesscore/llm"
)

// StuckPolicy says when a run counts as stuck: the model makes the same
// tool calls (same tools, same arguments) and gets the same results, turn
// after turn. Repeating a call that returns something new, such as polling
// a status that changes, is not stuck.
type StuckPolicy struct {
	// Warn is how many identical turns in a row make the engine tell the
	// model it is repeating itself, so it can change course. 0 never warns.
	Warn int
	// Fail is how many identical turns in a row fail the run with
	// FailStuck. 0 never fails.
	Fail int
}

// DefaultStuckPolicy warns after 3 identical turns in a row and fails
// after 5.
func DefaultStuckPolicy() StuckPolicy { return StuckPolicy{Warn: 3, Fail: 5} }

// WithStuckPolicy sets when a run counts as stuck (default
// DefaultStuckPolicy). StuckPolicy{} turns detection off.
func WithStuckPolicy(p StuckPolicy) Option { return func(e *Engine) { e.stuck = p } }

// repeats counts how many turns in a row, ending with the last one, made
// the same tool calls and got the same results. Only the messages decide
// it, so a resumed run counts the same way.
func repeats(msgs []llm.Message) int {
	var last string
	n := 0
	for i := len(msgs) - 1; i >= 0; i-- {
		m := msgs[i]
		if m.Role != llm.RoleAssistant {
			continue
		}
		calls := m.ToolCalls()
		if len(calls) == 0 || i+1 >= len(msgs) || msgs[i+1].Role != llm.RoleTool {
			break
		}
		sig := turnSignature(calls, msgs[i+1])
		if n > 0 && sig != last {
			break
		}
		last = sig
		n++
	}
	return n
}

// turnSignature identifies a turn by its calls' names and arguments and the
// results they got (call IDs differ every turn, so they are left out).
func turnSignature(calls []llm.ToolCall, results llm.Message) string {
	byID := make(map[string]llm.ToolResult, len(results.Parts))
	for _, p := range results.Parts {
		if p.ToolResult != nil {
			byID[p.ToolResult.CallID] = *p.ToolResult
		}
	}
	var b strings.Builder
	for _, c := range calls {
		res := byID[c.ID]
		b.WriteString(toolFingerprint(c.Name, c.Arguments))
		b.WriteString(hash([]byte(strconv.FormatBool(res.IsError) + "\x00" + res.Content)))
	}
	return b.String()
}

// stuckWarning is the message that tells the model it is repeating itself.
func stuckWarning(n int) string {
	return fmt.Sprintf("Note from the agent harness: you have made the same tool calls %d times in a row and got the same "+
		"results each time. Repeating them will not change the outcome. Try a different approach, or give your answer "+
		"with what you know so far.", n)
}
