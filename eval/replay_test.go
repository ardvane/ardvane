package eval

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ardvane/ardvane"
	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/llm/llmtest"
	"github.com/ardvane/ardvane/store/filestore"
	"github.com/ardvane/ardvane/store/memstore"
	"github.com/ardvane/ardvane/tools"
)

func orderTools(t *testing.T) tools.Source {
	t.Helper()
	src, err := tools.NewStatic(tools.Func(tools.Def{Name: "find_order", Description: "Look up an order.", Risk: tools.RiskRead},
		func(context.Context, json.RawMessage) (tools.Result, error) {
			return tools.Result{Content: "order 1001: lamp, shipped"}, nil
		}))
	if err != nil {
		t.Fatal(err)
	}
	return src
}

var spec = ardvane.RunSpec{Model: "m", System: "You are a support agent.", Input: "Where is order 1001?"}

// record runs the spec once with a scripted model on a file store, like a
// CLI session, and returns its journal file.
func record(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	store, err := filestore.New(dir)
	if err != nil {
		t.Fatal(err)
	}
	client := llmtest.NewScripted(
		reply(call("c1", "find_order", `{"order_id":1001}`)),
		reply(text("Order 1001 has shipped.")),
	)
	e, err := ardvane.New(client, store)
	if err != nil {
		t.Fatal(err)
	}
	s := spec
	s.RunID, s.Tools = "run-recorded", orderTools(t)
	st, err := e.Run(context.Background(), s)
	if err != nil || st.Output != "Order 1001 has shipped." {
		t.Fatalf("recording: %v %q", err, st.Output)
	}
	return filepath.Join(dir, "run-recorded", "journal.jsonl")
}

func replayRun(t *testing.T, client llm.Client, s ardvane.RunSpec) (ardvane.State, error) {
	t.Helper()
	e, err := ardvane.New(client, memstore.New())
	if err != nil {
		t.Fatal(err)
	}
	s.Tools = orderTools(t)
	return e.Run(context.Background(), s)
}

func TestReplayReproducesTheRecordedRun(t *testing.T) {
	rc, err := LoadReplay(record(t))
	if err != nil {
		t.Fatal(err)
	}
	if rc.Remaining() != 2 {
		t.Fatalf("recorded %d model calls, want 2", rc.Remaining())
	}
	st, err := replayRun(t, rc, spec) // a different run ID: it isn't part of the request
	if err != nil || st.Output != "Order 1001 has shipped." || st.Turns != 2 || st.ToolCalls != 1 {
		t.Fatalf("%v: %+v", err, st)
	}
	if rc.Err() != nil || rc.Remaining() != 0 {
		t.Errorf("err %v, remaining %d", rc.Err(), rc.Remaining())
	}
}

func TestReplayDivergesWhenTheHarnessAsksSomethingElse(t *testing.T) {
	rc, err := LoadReplay(record(t))
	if err != nil {
		t.Fatal(err)
	}
	changed := spec
	changed.System = "You are a very different agent."
	st, err := replayRun(t, rc, changed)
	var re *ardvane.RunError
	if !errors.As(err, &re) || re.Kind != ardvane.FailModel || st.Status != ardvane.StatusFailed {
		t.Fatalf("err %v, status %s", err, st.Status)
	}
	if !errors.Is(rc.Err(), ErrReplayDiverged) || !strings.Contains(rc.Err().Error(), "model call 1") || !strings.Contains(re.Message, "re-record") {
		t.Errorf("divergence: %v / %s", rc.Err(), re.Message)
	}
	// Once diverged, it stays diverged: even the recorded first request
	// gets no answer now.
	fresh, _ := LoadReplay(record(t))
	var first llm.Request
	spy := clientFunc(func(ctx context.Context, req llm.Request) (llm.Response, error) {
		if first.Model == "" {
			first = req
		}
		return fresh.Chat(ctx, req)
	})
	if _, err := replayRun(t, spy, spec); err != nil {
		t.Fatal(err)
	}
	if _, err := rc.Chat(context.Background(), first); !errors.Is(err, ErrReplayDiverged) {
		t.Errorf("a diverged replay answered: %v", err)
	}
}

func TestReplayRunsOut(t *testing.T) {
	req := llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}}
	fp, _ := ardvane.RequestFingerprint(req)
	rc, err := NewReplayClient([]ardvane.Entry{{Seq: 0, Kind: ardvane.EntryLLMCall, Fingerprint: fp,
		LLM: &llm.Response{Message: llm.Message{Role: llm.RoleAssistant, Parts: []llm.Part{llm.TextPart("hello")}}, StopReason: llm.StopEndTurn}}})
	if err != nil {
		t.Fatal(err)
	}
	if resp, err := rc.Chat(context.Background(), req); err != nil || resp.Message.Text() != "hello" {
		t.Fatalf("%v %+v", err, resp)
	}
	_, err = rc.Chat(context.Background(), req)
	var le *llm.Error
	if !errors.As(err, &le) || le.Kind != llm.ErrInvalidRequest || llm.IsRetryable(err) || !errors.Is(rc.Err(), ErrReplayExhausted) {
		t.Errorf("err %v, replay err %v", err, rc.Err())
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := rc.Chat(ctx, req); !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled: %v", err)
	}
}

func TestNewReplayClientUsesTheJournalsLastWordPerPosition(t *testing.T) {
	reply := func(s string) *llm.Response {
		return &llm.Response{Message: llm.Message{Role: llm.RoleAssistant, Parts: []llm.Part{llm.TextPart(s)}}}
	}
	entries := []ardvane.Entry{
		{Seq: 2, Kind: ardvane.EntryLLMCall, Fingerprint: "b", LLM: reply("second")},
		{Seq: 1, Kind: ardvane.EntryToolCall, Pending: true},
		{Seq: 1, Kind: ardvane.EntryToolCall, Tool: &ardvane.ToolEntry{Content: "done"}},
		{Seq: 0, Kind: ardvane.EntryLLMCall, Fingerprint: "a", LLM: reply("first")},
	}
	rc, err := NewReplayClient(entries)
	if err != nil || rc.Remaining() != 2 || rc.calls[0].Fingerprint != "a" || rc.calls[1].Fingerprint != "b" {
		t.Fatalf("%v %+v", err, rc)
	}
	// A pending entry for a model call, then its reply: the reply counts.
	if rc, err := NewReplayClient([]ardvane.Entry{
		{Seq: 0, Kind: ardvane.EntryLLMCall, Pending: true, Fingerprint: "a"},
		{Seq: 0, Kind: ardvane.EntryLLMCall, Fingerprint: "a", LLM: reply("first")},
	}); err != nil || rc.Remaining() != 1 || rc.calls[0].LLM == nil {
		t.Errorf("pending then reply: %v", err)
	}
	if _, err := NewReplayClient(entries[1:3]); err == nil {
		t.Error("a journal without model calls was accepted")
	}
	if _, err := NewReplayClient([]ardvane.Entry{{Kind: ardvane.EntryLLMCall}}); err == nil {
		t.Error("a model call without a reply was accepted")
	}
}

func TestLoadJournal(t *testing.T) {
	path := record(t)
	full, err := LoadJournal(path)
	if err != nil || len(full) < 3 {
		t.Fatalf("%v, %d entries", err, len(full))
	}
	// A partial last line (a crash mid-write) is ignored.
	data, _ := os.ReadFile(path)
	torn := filepath.Join(t.TempDir(), "torn.jsonl")
	os.WriteFile(torn, append(append([]byte{}, data...), []byte(`{"schema_version":1,"run_id":"run-rec`)...), 0o600)
	if got, err := LoadJournal(torn); err != nil || len(got) != len(full) {
		t.Errorf("torn: %v, %d entries", err, len(got))
	}
	// A bad line elsewhere is an error.
	bad := filepath.Join(t.TempDir(), "bad.jsonl")
	os.WriteFile(bad, append([]byte("not json\n"), data...), 0o600)
	if _, err := LoadJournal(bad); err == nil || !strings.Contains(err.Error(), "line 1") {
		t.Errorf("bad line: %v", err)
	}
	if _, err := LoadJournal(filepath.Join(t.TempDir(), "missing")); err == nil {
		t.Error("missing file accepted")
	}
	if _, err := LoadReplay(filepath.Join(t.TempDir(), "missing")); err == nil {
		t.Error("missing file accepted")
	}
}

type clientFunc func(context.Context, llm.Request) (llm.Response, error)

func (f clientFunc) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	return f(ctx, req)
}
