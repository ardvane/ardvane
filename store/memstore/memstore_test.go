package memstore_test

import (
	"context"

	"testing"

	"github.com/harnesscore/harnesscore"
	"github.com/harnesscore/harnesscore/harnesstest"
	"github.com/harnesscore/harnesscore/store/memstore"
)

func TestConformance(t *testing.T) {
	harnesstest.TestCheckpointer(t, func(*testing.T) harnesscore.Checkpointer { return memstore.New() })
	harnesstest.TestJournal(t, func(*testing.T) harnesscore.Journal { return memstore.New() })
}

func TestRejectsBadInput(t *testing.T) {
	s := memstore.New()
	ctx := context.Background()
	if err := s.Save(ctx, harnesscore.Checkpoint{Version: 1}); err == nil {
		t.Error("saved a checkpoint without a run ID")
	}
	if err := s.Put(ctx, harnesscore.Entry{}); err == nil {
		t.Error("put an entry without a run ID")
	}
	done, cancel := context.WithCancel(ctx)
	cancel()
	cp := harnesscore.Checkpoint{Version: 1, State: harnesscore.State{RunID: "r"}}
	if s.Save(done, cp) == nil {
		t.Error("Save ignored a cancelled context")
	}
	if _, err := s.Load(done, "r"); err == nil {
		t.Error("Load ignored a cancelled context")
	}
	if _, _, err := s.Get(done, "r", 0); err == nil {
		t.Error("Get ignored a cancelled context")
	}
	if s.Put(done, harnesscore.Entry{RunID: "r"}) == nil {
		t.Error("Put ignored a cancelled context")
	}
}
