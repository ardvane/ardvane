// Package harnesstest holds conformance suites for host implementations of
// harnesscore interfaces. Every Checkpointer and Journal, ours or a host's,
// should pass them:
//
//	func TestMyStore(t *testing.T) {
//		harnesstest.TestCheckpointer(t, func(t *testing.T) harnesscore.Checkpointer { return newMyStore(t) })
//		harnesstest.TestJournal(t, func(t *testing.T) harnesscore.Journal { return newMyStore(t) })
//	}
package harnesstest

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"sync"
	"testing"
	"time"

	"github.com/harnesscore/harnesscore"
	"github.com/harnesscore/harnesscore/llm"
)

func sampleState(runID string) harnesscore.State {
	t := time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)
	return harnesscore.State{
		RunID: runID, Tenant: "tenant-a", Status: harnesscore.StatusRunning, Model: "model-x",
		System:   "be brief",
		Messages: []llm.Message{llm.UserText("hello")},
		MaxTurns: 5, Turns: 1, Seq: 1,
		Usage:     llm.Usage{InputTokens: 10, OutputTokens: 2},
		CostUSD:   0.25,
		CreatedAt: t, UpdatedAt: t,
	}
}

func checkpoint(runID string, version int) harnesscore.Checkpoint {
	return harnesscore.Checkpoint{SchemaVersion: harnesscore.CheckpointSchemaVersion, Version: version, State: sampleState(runID)}
}

// equalJSON compares through JSON, which is what a store must preserve.
func equalJSON(t *testing.T, got, want any) {
	t.Helper()
	g, err := json.Marshal(got)
	if err != nil {
		t.Fatal(err)
	}
	w, err := json.Marshal(want)
	if err != nil {
		t.Fatal(err)
	}
	if string(g) != string(w) {
		t.Errorf("stored value changed:\n got %s\nwant %s", g, w)
	}
}

// TestCheckpointer checks the Checkpointer contract. newStore must return
// an empty store.
func TestCheckpointer(t *testing.T, newStore func(t *testing.T) harnesscore.Checkpointer) {
	ctx := context.Background()

	t.Run("load missing", func(t *testing.T) {
		if _, err := newStore(t).Load(ctx, "run-missing"); !errors.Is(err, harnesscore.ErrNotFound) {
			t.Errorf("Load of a missing run = %v, want ErrNotFound", err)
		}
	})

	t.Run("save and load", func(t *testing.T) {
		s := newStore(t)
		cp := checkpoint("run-1", 1)
		if err := s.Save(ctx, cp); err != nil {
			t.Fatal(err)
		}
		got, err := s.Load(ctx, "run-1")
		if err != nil {
			t.Fatal(err)
		}
		equalJSON(t, got, cp)
	})

	t.Run("versions must go up by one", func(t *testing.T) {
		s := newStore(t)
		if err := s.Save(ctx, checkpoint("run-1", 2)); !errors.Is(err, harnesscore.ErrConflict) {
			t.Errorf("first save at version 2 = %v, want ErrConflict", err)
		}
		if err := s.Save(ctx, checkpoint("run-1", 1)); err != nil {
			t.Fatal(err)
		}
		for _, v := range []int{0, 1, 3} {
			if err := s.Save(ctx, checkpoint("run-1", v)); !errors.Is(err, harnesscore.ErrConflict) {
				t.Errorf("save at version %d after 1 = %v, want ErrConflict", v, err)
			}
		}
		next := checkpoint("run-1", 2)
		next.State.Turns = 2
		if err := s.Save(ctx, next); err != nil {
			t.Fatal(err)
		}
		got, err := s.Load(ctx, "run-1")
		if err != nil {
			t.Fatal(err)
		}
		if got.Version != 2 || got.State.Turns != 2 {
			t.Errorf("loaded version %d turns %d, want the latest save", got.Version, got.State.Turns)
		}
	})

	t.Run("stores a copy", func(t *testing.T) {
		s := newStore(t)
		cp := checkpoint("run-1", 1)
		if err := s.Save(ctx, cp); err != nil {
			t.Fatal(err)
		}
		cp.State.Messages[0].Parts[0].Text = "changed after save"
		got, err := s.Load(ctx, "run-1")
		if err != nil {
			t.Fatal(err)
		}
		got.State.Messages[0].Parts[0].Text = "changed after load"
		again, err := s.Load(ctx, "run-1")
		if err != nil {
			t.Fatal(err)
		}
		if text := again.State.Messages[0].Parts[0].Text; text != "hello" {
			t.Errorf("stored message became %q", text)
		}
	})

	t.Run("runs are independent", func(t *testing.T) {
		s := newStore(t)
		for _, id := range []string{"run-a", "run-b"} {
			if err := s.Save(ctx, checkpoint(id, 1)); err != nil {
				t.Fatal(err)
			}
		}
		got, err := s.Load(ctx, "run-b")
		if err != nil || got.State.RunID != "run-b" {
			t.Errorf("Load(run-b) = %q, %v", got.State.RunID, err)
		}
	})

	t.Run("one of two racing saves wins", func(t *testing.T) {
		s := newStore(t)
		if err := s.Save(ctx, checkpoint("run-1", 1)); err != nil {
			t.Fatal(err)
		}
		const n = 8
		errs := make([]error, n)
		var wg sync.WaitGroup
		for i := range n {
			wg.Go(func() { errs[i] = s.Save(ctx, checkpoint("run-1", 2)) })
		}
		wg.Wait()
		wins := 0
		for _, err := range errs {
			switch {
			case err == nil:
				wins++
			case !errors.Is(err, harnesscore.ErrConflict):
				t.Errorf("losing save = %v, want ErrConflict", err)
			}
		}
		if wins != 1 {
			t.Errorf("%d of %d saves of version 2 succeeded, want exactly 1", wins, n)
		}
	})
}

func entry(runID string, seq int) harnesscore.Entry {
	return harnesscore.Entry{
		SchemaVersion: harnesscore.JournalSchemaVersion, RunID: runID, Seq: seq,
		Kind: harnesscore.EntryToolCall, Fingerprint: "sha256:00",
		Time:       time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC),
		DurationMS: 12,
		Tool:       &harnesscore.ToolEntry{CallID: "call-1", Name: "get_order", Content: fmt.Sprintf("result %d", seq)},
	}
}

// TestJournal checks the Journal contract. newJournal must return an empty
// journal.
func TestJournal(t *testing.T, newJournal func(t *testing.T) harnesscore.Journal) {
	ctx := context.Background()

	t.Run("get missing", func(t *testing.T) {
		_, found, err := newJournal(t).Get(ctx, "run-1", 0)
		if err != nil || found {
			t.Errorf("Get of a missing entry = found %v, %v", found, err)
		}
	})

	t.Run("put and get", func(t *testing.T) {
		j := newJournal(t)
		e := entry("run-1", 0)
		e.Kind, e.Tool = harnesscore.EntryLLMCall, nil
		e.LLM = &llm.Response{
			Message: llm.Message{Role: llm.RoleAssistant, Parts: []llm.Part{
				llm.ToolCallPart(llm.ToolCall{ID: "c1", Name: "get_order", Arguments: json.RawMessage(`{"order_id":42}`)}),
			}},
			StopReason: llm.StopToolUse, Model: "model-x", Usage: llm.Usage{InputTokens: 3, OutputTokens: 4},
		}
		if err := j.Put(ctx, e); err != nil {
			t.Fatal(err)
		}
		got, found, err := j.Get(ctx, "run-1", 0)
		if err != nil || !found {
			t.Fatalf("Get = found %v, %v", found, err)
		}
		equalJSON(t, got, e)
	})

	t.Run("entries are write-once", func(t *testing.T) {
		j := newJournal(t)
		if err := j.Put(ctx, entry("run-1", 3)); err != nil {
			t.Fatal(err)
		}
		other := entry("run-1", 3)
		other.Tool.Content = "overwrite"
		if err := j.Put(ctx, other); !errors.Is(err, harnesscore.ErrEntryExists) {
			t.Errorf("second Put at the same position = %v, want ErrEntryExists", err)
		}
		got, _, err := j.Get(ctx, "run-1", 3)
		if err != nil || got.Tool.Content != "result 3" {
			t.Errorf("entry became %q (%v)", got.Tool.Content, err)
		}
	})

	t.Run("a pending entry is replaced once by its outcome", func(t *testing.T) {
		j := newJournal(t)
		pending := entry("run-1", 4)
		pending.Pending, pending.Tool.Content = true, ""
		if err := j.Put(ctx, pending); err != nil {
			t.Fatal(err)
		}
		if err := j.Put(ctx, pending); !errors.Is(err, harnesscore.ErrEntryExists) {
			t.Errorf("second pending Put = %v, want ErrEntryExists", err)
		}
		other := entry("run-1", 4)
		other.Fingerprint = "sha256:different"
		if err := j.Put(ctx, other); !errors.Is(err, harnesscore.ErrEntryExists) {
			t.Errorf("outcome with another fingerprint replaced the pending entry: %v", err)
		}
		llmKind := entry("run-1", 4)
		llmKind.Kind, llmKind.Tool = harnesscore.EntryLLMCall, nil
		if err := j.Put(ctx, llmKind); !errors.Is(err, harnesscore.ErrEntryExists) {
			t.Errorf("outcome of another kind replaced the pending entry: %v", err)
		}
		done := entry("run-1", 4)
		if err := j.Put(ctx, done); err != nil {
			t.Fatalf("outcome did not replace the pending entry: %v", err)
		}
		got, _, err := j.Get(ctx, "run-1", 4)
		if err != nil || got.Pending || got.Tool.Content != "result 4" {
			t.Errorf("entry = %+v, %v", got, err)
		}
		if err := j.Put(ctx, done); !errors.Is(err, harnesscore.ErrEntryExists) {
			t.Errorf("an outcome was overwritten: %v", err)
		}
	})

	t.Run("one of two racing outcomes replaces a pending entry", func(t *testing.T) {
		j := newJournal(t)
		pending := entry("run-1", 0)
		pending.Pending = true
		if err := j.Put(ctx, pending); err != nil {
			t.Fatal(err)
		}
		const n = 8
		errs := make([]error, n)
		var wg sync.WaitGroup
		for i := range n {
			wg.Go(func() { errs[i] = j.Put(ctx, entry("run-1", 0)) })
		}
		wg.Wait()
		wins := 0
		for _, err := range errs {
			if err == nil {
				wins++
			}
		}
		if wins != 1 {
			t.Errorf("%d of %d outcomes were written, want exactly 1", wins, n)
		}
	})

	t.Run("keyed by run and position", func(t *testing.T) {
		j := newJournal(t)
		for _, e := range []harnesscore.Entry{entry("run-a", 0), entry("run-a", 1), entry("run-b", 0)} {
			if err := j.Put(ctx, e); err != nil {
				t.Fatal(err)
			}
		}
		for _, k := range []struct {
			run string
			seq int
		}{{"run-a", 0}, {"run-a", 1}, {"run-b", 0}} {
			got, found, err := j.Get(ctx, k.run, k.seq)
			if err != nil || !found || !reflect.DeepEqual([]any{got.RunID, got.Seq}, []any{k.run, k.seq}) {
				t.Errorf("Get(%s, %d) = %s/%d found %v, %v", k.run, k.seq, got.RunID, got.Seq, found, err)
			}
		}
		if _, found, _ := j.Get(ctx, "run-b", 1); found {
			t.Error("found an entry that was never written")
		}
	})

	t.Run("stores a copy", func(t *testing.T) {
		j := newJournal(t)
		e := entry("run-1", 0)
		if err := j.Put(ctx, e); err != nil {
			t.Fatal(err)
		}
		e.Tool.Content = "changed after put"
		got, _, _ := j.Get(ctx, "run-1", 0)
		got.Tool.Content = "changed after get"
		again, _, _ := j.Get(ctx, "run-1", 0)
		if again.Tool.Content != "result 0" {
			t.Errorf("stored entry became %q", again.Tool.Content)
		}
	})

	t.Run("one of two racing puts wins", func(t *testing.T) {
		j := newJournal(t)
		const n = 8
		errs := make([]error, n)
		var wg sync.WaitGroup
		for i := range n {
			wg.Go(func() { errs[i] = j.Put(ctx, entry("run-1", 0)) })
		}
		wg.Wait()
		wins := 0
		for _, err := range errs {
			switch {
			case err == nil:
				wins++
			case !errors.Is(err, harnesscore.ErrEntryExists):
				t.Errorf("losing put = %v, want ErrEntryExists", err)
			}
		}
		if wins != 1 {
			t.Errorf("%d of %d puts succeeded, want exactly 1", wins, n)
		}
	})
}
