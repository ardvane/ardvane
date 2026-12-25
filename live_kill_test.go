//go:build live && unix

package harnesscore_test

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/harnesscore/harnesscore"
	"github.com/harnesscore/harnesscore/internal/livetest"
	"github.com/harnesscore/harnesscore/store/filestore"
)

// TestLiveKillMidRun is the kill-and-resume test with a real model: its replies differ every time, so a resumed run depends entirely
// on the journal to replay what was already said and done.
//
//	go test -tags=live -v -run TestLiveKillMidRun .
func TestLiveKillMidRun(t *testing.T) {
	if dir := os.Getenv(killChildEnv); dir != "" {
		runKillChild(t, dir)
		return
	}
	livetest.Model(t) // skip early if there's no live model
	dir := t.TempDir()
	kills := killUntilDone(t, "TestLiveKillMidRun", dir, []string{killLiveEnv + "=1"}, 2*time.Minute)

	store, err := filestore.New(filepath.Join(dir, "runs"))
	if err != nil {
		t.Fatal(err)
	}
	cp, err := store.Load(context.Background(), killRunID)
	if err != nil {
		t.Fatal(err)
	}
	st := cp.State
	t.Logf("%d kills; status %s, turns %d, output %q", kills, st.Status, st.Turns, st.Output)
	if st.Error != nil {
		// The model may give up; the harness must not.
		switch st.Error.Kind {
		case harnesscore.FailStore, harnesscore.FailJournalMismatch, harnesscore.FailInvalidResponse:
			t.Fatalf("harness failure: %+v", st.Error)
		}
		t.Logf("the model didn't finish: %+v", st.Error)
	}

	took := map[string]int{}
	for _, key := range effectLines(t, filepath.Join(dir, "effects.log")) {
		took[key]++
		if took[key] > 1 {
			t.Errorf("charge %s took effect %d times", key, took[key])
		}
	}
	for _, m := range st.Messages {
		for _, p := range m.Parts {
			if r := p.ToolResult; r != nil && r.Name == "charge" {
				t.Logf("charge result: %.90s", r.Content)
				if key, ok := strings.CutPrefix(r.Content, "charged "); ok && took[key] != 1 {
					t.Errorf("%q has no matching effect", r.Content)
				}
			}
		}
	}
	checkJournalIsClean(t, filepath.Join(dir, "runs", killRunID, "journal.jsonl"))
	if kills == 0 {
		t.Error("nothing was killed")
	}
}
