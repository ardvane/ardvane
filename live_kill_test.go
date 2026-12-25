//go:build live && unix

package harnesscore_test

import (
	"context"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/harnesscore/harnesscore"
	"github.com/harnesscore/harnesscore/store/filestore"
)

// TestLiveKillMidRunOnOllama is the kill-and-resume test with a real local
// model: its replies differ every time, so a resumed run depends entirely
// on the journal to replay what was already said and done.
//
//	go test -tags=live -v -run TestLiveKillMidRunOnOllama .
func TestLiveKillMidRunOnOllama(t *testing.T) {
	if dir := os.Getenv(killChildEnv); dir != "" {
		runKillChild(t, dir)
		return
	}
	if resp, err := http.Get("http://localhost:11434/api/tags"); err != nil {
		t.Skip("Ollama is not running")
	} else {
		resp.Body.Close()
	}
	model := os.Getenv("HARNESSCORE_OLLAMA_MODEL")
	if model == "" {
		model = "llama3.2:latest"
	}
	dir := t.TempDir()
	kills := killUntilDone(t, "TestLiveKillMidRunOnOllama", dir, []string{killLiveModelEnv + "=" + model}, 2*time.Minute)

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
