//go:build unix

package filestore_test

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/harnesscore/harnesscore"
	"github.com/harnesscore/harnesscore/harnesstest"
	"github.com/harnesscore/harnesscore/llm"
	"github.com/harnesscore/harnesscore/store/filestore"
)

func newStore(t *testing.T) *filestore.Store {
	t.Helper()
	s, err := filestore.New(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func TestConformance(t *testing.T) {
	harnesstest.TestCheckpointer(t, func(t *testing.T) harnesscore.Checkpointer { return newStore(t) })
	harnesstest.TestJournal(t, func(t *testing.T) harnesscore.Journal { return newStore(t) })
}

var ctx = context.Background()

func state(runID string) harnesscore.State {
	now := time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)
	return harnesscore.State{
		RunID: runID, Status: harnesscore.StatusRunning, Model: "model-x",
		Messages: []llm.Message{llm.UserText("hello")}, MaxTurns: 5, CreatedAt: now, UpdatedAt: now,
	}
}

func cp(runID string, v int) harnesscore.Checkpoint {
	return harnesscore.Checkpoint{SchemaVersion: harnesscore.CheckpointSchemaVersion, Version: v, State: state(runID)}
}

func toolEntry(runID string, seq int, content string) harnesscore.Entry {
	return harnesscore.Entry{
		SchemaVersion: harnesscore.JournalSchemaVersion, RunID: runID, Seq: seq, Kind: harnesscore.EntryToolCall,
		Fingerprint: "sha256:abc", Time: time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC),
		Tool: &harnesscore.ToolEntry{CallID: "c1", Name: "get_order", Content: content},
	}
}

func TestSurvivesARestart(t *testing.T) {
	dir := t.TempDir()
	a, err := filestore.New(dir)
	if err != nil {
		t.Fatal(err)
	}
	if err := a.Save(ctx, cp("run-1", 1)); err != nil {
		t.Fatal(err)
	}
	for seq := range 3 {
		if err := a.Put(ctx, toolEntry("run-1", seq, "result")); err != nil {
			t.Fatal(err)
		}
	}
	b, err := filestore.New(dir) // a new process, as far as the files know
	if err != nil {
		t.Fatal(err)
	}
	got, err := b.Load(ctx, "run-1")
	if err != nil || got.Version != 1 {
		t.Fatalf("load after restart: %+v, %v", got, err)
	}
	for seq := range 3 {
		if _, found, err := b.Get(ctx, "run-1", seq); err != nil || !found {
			t.Errorf("entry %d after restart: found %v, %v", seq, found, err)
		}
	}
	if err := b.Save(ctx, cp("run-1", 2)); err != nil {
		t.Errorf("continuing after restart: %v", err)
	}
}

func TestTwoStoresOnOneDirectory(t *testing.T) {
	// Two processes sharing a directory: each sees the other's writes, and
	// the write-once and version rules hold across them.
	dir := t.TempDir()
	a, _ := filestore.New(dir)
	b, _ := filestore.New(dir)

	if err := a.Put(ctx, toolEntry("run-1", 0, "from a")); err != nil {
		t.Fatal(err)
	}
	if _, found, _ := b.Get(ctx, "run-1", 0); !found {
		t.Fatal("b doesn't see a's entry")
	}
	if err := b.Put(ctx, toolEntry("run-1", 0, "from b")); !errors.Is(err, harnesscore.ErrEntryExists) {
		t.Errorf("b overwrote a's entry: %v", err)
	}
	if err := b.Put(ctx, toolEntry("run-1", 1, "from b")); err != nil {
		t.Fatal(err)
	}
	// a's cached index picks up b's append.
	if e, found, err := a.Get(ctx, "run-1", 1); err != nil || !found || e.Tool.Content != "from b" {
		t.Errorf("a doesn't see b's entry: %+v %v %v", e, found, err)
	}

	pending := toolEntry("run-1", 2, "")
	pending.Pending = true
	if err := a.Put(ctx, pending); err != nil {
		t.Fatal(err)
	}
	if err := b.Put(ctx, toolEntry("run-1", 2, "outcome")); err != nil {
		t.Fatalf("b can't record the outcome of a's pending call: %v", err)
	}
	if err := a.Put(ctx, toolEntry("run-1", 2, "second outcome")); !errors.Is(err, harnesscore.ErrEntryExists) {
		t.Errorf("a pending entry was replaced twice: %v", err)
	}

	if err := a.Save(ctx, cp("run-1", 1)); err != nil {
		t.Fatal(err)
	}
	if err := b.Save(ctx, cp("run-1", 1)); !errors.Is(err, harnesscore.ErrConflict) {
		t.Errorf("b overwrote a's checkpoint: %v", err)
	}
}

func TestPartialLastLineFromACrashIsIgnoredThenCutOff(t *testing.T) {
	s := newStore(t)
	if err := s.Put(ctx, toolEntry("run-1", 0, "done")); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(s.Dir(), "run-1", "journal.jsonl")
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_APPEND, 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.WriteString(`{"schema_version":1,"run_id":"run-1","seq":1,"kind":"tool_ca`); err != nil {
		t.Fatal(err)
	}
	f.Close()

	// A fresh store, as after the crash: the partial entry doesn't exist.
	s2, _ := filestore.New(s.Dir())
	if _, found, err := s2.Get(ctx, "run-1", 1); err != nil || found {
		t.Fatalf("partial entry: found %v, %v", found, err)
	}
	if e, found, err := s2.Get(ctx, "run-1", 0); err != nil || !found || e.Tool.Content != "done" {
		t.Fatalf("complete entry lost: %v %v", found, err)
	}
	// The next append starts on a clean line.
	if err := s2.Put(ctx, toolEntry("run-1", 1, "after crash")); err != nil {
		t.Fatal(err)
	}
	data, _ := os.ReadFile(path)
	if n := strings.Count(string(data), "\n"); n != 2 || strings.Contains(string(data), "tool_ca\n") || strings.Contains(string(data), `"tool_ca{`) {
		t.Errorf("journal after repair (%d lines):\n%s", n, data)
	}
	if e, found, _ := filestoreGet(t, s.Dir(), "run-1", 1); !found || e.Tool.Content != "after crash" {
		t.Errorf("entry after repair: %+v", e)
	}
}

func filestoreGet(t *testing.T, dir, runID string, seq int) (harnesscore.Entry, bool, error) {
	t.Helper()
	s, err := filestore.New(dir)
	if err != nil {
		t.Fatal(err)
	}
	return s.Get(ctx, runID, seq)
}

func TestDamagedJournalFailsClosed(t *testing.T) {
	s := newStore(t)
	if err := s.Put(ctx, toolEntry("run-1", 0, "done")); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(s.Dir(), "run-1", "journal.jsonl")
	data, _ := os.ReadFile(path)
	damaged := "this is not json\n" + string(data)
	if err := os.WriteFile(path, []byte(damaged), 0o600); err != nil {
		t.Fatal(err)
	}
	s2, _ := filestore.New(s.Dir())
	if _, _, err := s2.Get(ctx, "run-1", 0); err == nil || !strings.Contains(err.Error(), "damaged") {
		t.Errorf("Get on a damaged journal = %v, want an error", err)
	}
	if err := s2.Put(ctx, toolEntry("run-1", 1, "x")); err == nil {
		t.Error("Put on a damaged journal succeeded")
	}

	// An entry of another run in this run's file is damage too.
	other := toolEntry("run-2", 0, "x")
	s3 := newStore(t)
	if err := s3.Put(ctx, other); err != nil {
		t.Fatal(err)
	}
	os.MkdirAll(filepath.Join(s3.Dir(), "run-1"), 0o700)
	moved, _ := os.ReadFile(filepath.Join(s3.Dir(), "run-2", "journal.jsonl"))
	os.WriteFile(filepath.Join(s3.Dir(), "run-1", "journal.jsonl"), moved, 0o600)
	if _, _, err := s3.Get(ctx, "run-1", 0); err == nil {
		t.Error("another run's entry was accepted")
	}
}

func TestDamagedCheckpointFailsClosed(t *testing.T) {
	s := newStore(t)
	if err := s.Save(ctx, cp("run-1", 1)); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(s.Dir(), "run-1", "checkpoint.json")
	if err := os.WriteFile(path, []byte(`{"version": 1, "sta`), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Load(ctx, "run-1"); err == nil || errors.Is(err, harnesscore.ErrNotFound) {
		t.Errorf("Load of a damaged checkpoint = %v", err)
	}
	if err := s.Save(ctx, cp("run-1", 2)); err == nil {
		t.Error("Save over a damaged checkpoint succeeded")
	}
}

func TestCheckpointIsReplacedAtomically(t *testing.T) {
	s := newStore(t)
	for v := 1; v <= 3; v++ {
		if err := s.Save(ctx, cp("run-1", v)); err != nil {
			t.Fatal(err)
		}
	}
	// Only the checkpoint and the journal's lock remain: no temporary files.
	entries, _ := os.ReadDir(filepath.Join(s.Dir(), "run-1"))
	var names []string
	for _, e := range entries {
		names = append(names, e.Name())
	}
	if strings.Join(names, ",") != "checkpoint.json,store.lock" {
		t.Errorf("run directory holds %v", names)
	}
	// A temporary file left by a crash before the rename is ignored.
	if err := os.WriteFile(filepath.Join(s.Dir(), "run-1", "checkpoint.json.tmp-123"), []byte("half"), 0o600); err != nil {
		t.Fatal(err)
	}
	if got, err := s.Load(ctx, "run-1"); err != nil || got.Version != 3 {
		t.Errorf("load next to a leftover temp file: %v, %v", got.Version, err)
	}
}

func TestRunIDsCantEscapeTheDirectory(t *testing.T) {
	s := newStore(t)
	for _, id := range []string{"", "..", "../evil", "a/b", `a\b`, ".hidden", "-flag", "run 1", "rün", strings.Repeat("x", 129)} {
		c := cp(id, 1)
		if err := s.Save(ctx, c); err == nil || !strings.Contains(err.Error(), "invalid run ID") {
			t.Errorf("Save(%q) = %v", id, err)
		}
		if _, err := s.Load(ctx, id); err == nil || errors.Is(err, harnesscore.ErrNotFound) {
			t.Errorf("Load(%q) = %v", id, err)
		}
		if err := s.Put(ctx, toolEntry(id, 0, "x")); err == nil {
			t.Errorf("Put(%q) succeeded", id)
		}
		if _, _, err := s.Get(ctx, id, 0); err == nil {
			t.Errorf("Get(%q) succeeded", id)
		}
		if _, err := s.Lock(id); err == nil {
			t.Errorf("Lock(%q) succeeded", id)
		}
	}
	entries, _ := os.ReadDir(filepath.Dir(s.Dir()))
	for _, e := range entries {
		if e.Name() == "evil" {
			t.Error("a run escaped the store's directory")
		}
	}
	// IDs the engine generates are fine.
	if err := s.Save(ctx, cp("run_0123456789abcdef01234567", 1)); err != nil {
		t.Error(err)
	}
}

func TestFilesArePrivate(t *testing.T) {
	// A store directory New creates is private too.
	s, err := filestore.New(filepath.Join(t.TempDir(), "sessions"))
	if err != nil {
		t.Fatal(err)
	}
	if st, err := os.Stat(s.Dir()); err != nil || st.Mode().Perm()&^0o700 != 0 {
		t.Errorf("store directory mode %v (%v), want at most 0700", st.Mode().Perm(), err)
	}
	if err := s.Save(ctx, cp("run-1", 1)); err != nil {
		t.Fatal(err)
	}
	if err := s.Put(ctx, toolEntry("run-1", 0, "x")); err != nil {
		t.Fatal(err)
	}
	for name, want := range map[string]os.FileMode{
		"run-1":                 0o700,
		"run-1/checkpoint.json": 0o600,
		"run-1/journal.jsonl":   0o600,
		"run-1/store.lock":      0o600,
	} {
		st, err := os.Stat(filepath.Join(s.Dir(), name))
		if err != nil {
			t.Fatal(err)
		}
		if got := st.Mode().Perm(); got&^want != 0 {
			t.Errorf("%s has mode %v, want at most %v", name, got, want)
		}
	}
}

func TestLockGivesExclusiveUse(t *testing.T) {
	dir := t.TempDir()
	a, _ := filestore.New(dir)
	b, _ := filestore.New(dir)
	release, err := a.Lock("run-1")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := b.Lock("run-1"); !errors.Is(err, filestore.ErrLocked) {
		t.Errorf("second Lock = %v, want ErrLocked", err)
	}
	if _, err := a.Lock("run-1"); !errors.Is(err, filestore.ErrLocked) {
		t.Errorf("second Lock in the same store = %v, want ErrLocked", err)
	}
	// Other runs, and ordinary reads and writes, aren't blocked by it.
	if r, err := b.Lock("run-2"); err != nil {
		t.Errorf("Lock of another run: %v", err)
	} else {
		r()
	}
	if err := b.Save(ctx, cp("run-1", 1)); err != nil {
		t.Errorf("Save while locked: %v", err)
	}
	release()
	r, err := b.Lock("run-1")
	if err != nil {
		t.Fatalf("Lock after release: %v", err)
	}
	r()
}

func TestWaitingForTheStoreLockRespectsTheContext(t *testing.T) {
	s := newStore(t)
	if err := s.Put(ctx, toolEntry("run-1", 0, "x")); err != nil {
		t.Fatal(err)
	}
	// Another process holds the store lock: take it through a second open.
	holder, err := os.OpenFile(filepath.Join(s.Dir(), "run-1", "store.lock"), os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer holder.Close()
	unlock := flock(t, holder)
	defer unlock()

	short, cancel := context.WithTimeout(ctx, 30*time.Millisecond)
	defer cancel()
	start := time.Now()
	err = s.Put(short, toolEntry("run-1", 1, "x"))
	if err == nil || !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("Put while locked = %v, want the context's error", err)
	}
	if time.Since(start) > 2*time.Second {
		t.Error("waited far past the deadline")
	}
}

func TestNewNeedsADirectory(t *testing.T) {
	if _, err := filestore.New(""); err == nil {
		t.Error("New(\"\") succeeded")
	}
	file := filepath.Join(t.TempDir(), "file")
	os.WriteFile(file, nil, 0o600)
	if _, err := filestore.New(filepath.Join(file, "sub")); err == nil {
		t.Error("New under a file succeeded")
	}
}

func TestCancelledContextDoesNothing(t *testing.T) {
	s := newStore(t)
	done, cancel := context.WithCancel(ctx)
	cancel()
	if err := s.Save(done, cp("run-1", 1)); !errors.Is(err, context.Canceled) {
		t.Errorf("Save: %v", err)
	}
	if err := s.Put(done, toolEntry("run-1", 0, "x")); !errors.Is(err, context.Canceled) {
		t.Errorf("Put: %v", err)
	}
	if _, err := s.Load(done, "run-1"); !errors.Is(err, context.Canceled) {
		t.Errorf("Load: %v", err)
	}
	if _, _, err := s.Get(done, "run-1", 0); !errors.Is(err, context.Canceled) {
		t.Errorf("Get: %v", err)
	}
	if _, err := os.Stat(filepath.Join(s.Dir(), "run-1")); !errors.Is(err, os.ErrNotExist) {
		t.Error("a cancelled call created files")
	}
}

func TestNegativeSeqIsRefused(t *testing.T) {
	if err := newStore(t).Put(ctx, toolEntry("run-1", -1, "x")); err == nil {
		t.Error("negative seq accepted")
	}
}
