package ardvane

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"time"

	"github.com/ardvane/ardvane/llm"
)

// JournalSchemaVersion is the schema_version of journal entries this package
// writes.
const JournalSchemaVersion = 1

// EntryKind says what kind of call a journal entry records.
type EntryKind string

const (
	EntryLLMCall  EntryKind = "llm_call"
	EntryToolCall EntryKind = "tool_call"
)

// Entry is the journal's record of one model or tool call (schema
// journal_entry.v1.json).
//
// The journal has three uses with one format: crash recovery (a resumed run
// reuses recorded results instead of calling again, so a tool with side
// effects never runs twice), eval recordings and debugging.
type Entry struct {
	SchemaVersion int       `json:"schema_version"`
	RunID         string    `json:"run_id"`
	Seq           int       `json:"seq"`
	Kind          EntryKind `json:"kind"`
	// Fingerprint is a hash of what was sent (the whole model request, or
	// the tool name and arguments). A resumed run that would send something
	// different fails instead of reusing a result that doesn't belong to it.
	Fingerprint string `json:"fingerprint"`
	// Pending marks a write or destructive tool call that was started and
	// has no outcome yet. If it is still pending when a run resumes, the
	// process stopped during the call: its effect is unknown.
	Pending    bool      `json:"pending,omitempty"`
	Time       time.Time `json:"time"`
	DurationMS int64     `json:"duration_ms"`
	// LLM is set for EntryLLMCall.
	LLM *llm.Response `json:"llm,omitempty"`
	// Tool is set for EntryToolCall.
	Tool *ToolEntry `json:"tool,omitempty"`
}

// ToolEntry is the recorded outcome of a tool call.
type ToolEntry struct {
	CallID  string `json:"call_id"`
	Name    string `json:"name"`
	Content string `json:"content"`
	IsError bool   `json:"is_error,omitempty"`
	// Error is set when the tool's source failed (not the tool's own error
	// result, which is Content with IsError).
	Error string `json:"error,omitempty"`
	// InDoubt means the call was cut off by a crash and was not run again;
	// Content tells the model its outcome is unknown.
	InDoubt bool `json:"in_doubt,omitempty"`
}

// ErrEntryExists is returned by Journal.Put for a position already written.
var ErrEntryExists = errors.New("ardvane: journal entry already exists")

// Journal records every model and tool call of a run, keyed by the run and
// the call's position (State.Seq at the time of the call).
//
// Entries are write-once, with one exception: a Pending entry may be
// replaced, once, by a non-pending entry of the same kind and fingerprint
// (the call's outcome). Any other Put on an existing position returns
// ErrEntryExists. Implementations must be safe for concurrent use, must
// make that check atomic and must store copies. harnesstest.TestJournal
// checks this.
type Journal interface {
	Get(ctx context.Context, runID string, seq int) (Entry, bool, error)
	Put(ctx context.Context, e Entry) error
}

// Store is where an Engine keeps checkpoints and the journal.
// store/memstore keeps them in memory and store/filestore on disk.
type Store interface {
	Checkpointer
	Journal
}

// RequestFingerprint returns the fingerprint the journal records for a
// model request: a hash of everything sent (model, system prompt, messages,
// tools, token limit). A replay that computes the same fingerprint is
// asking exactly what the recorded run asked (see eval.ReplayClient).
func RequestFingerprint(req llm.Request) (string, error) { return llmFingerprint(req) }

func llmFingerprint(req llm.Request) (string, error) {
	b, err := json.Marshal(req)
	if err != nil {
		return "", err
	}
	return hash(b), nil
}

func toolFingerprint(name string, args json.RawMessage) string {
	var buf bytes.Buffer
	if json.Compact(&buf, args) != nil {
		buf.Reset()
		buf.Write(args)
	}
	return hash(append([]byte(name+"\x00"), buf.Bytes()...))
}

func hash(b []byte) string {
	sum := sha256.Sum256(b)
	return "sha256:" + hex.EncodeToString(sum[:])
}
