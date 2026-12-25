//go:build unix

package harnesscore_test

// Kill mid-run, resume, repeat: the harness runs in a child process (this
// test binary, re-run with an environment variable) on a filestore. The
// parent kills it with SIGKILL at various moments (some in the middle of a
// write call) and starts it again until the run completes. A write must
// never take effect twice.

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/harnesscore/harnesscore"
	"github.com/harnesscore/harnesscore/llm"
	"github.com/harnesscore/harnesscore/llm/openaicompat"
	"github.com/harnesscore/harnesscore/store/filestore"
	"github.com/harnesscore/harnesscore/tools"
)

const (
	killChildEnv     = "HARNESSCORE_KILL_TEST_DIR"
	killLiveModelEnv = "HARNESSCORE_KILL_LIVE_MODEL"
	killRunID        = "run-kill"
	killTurns        = 6
)

func TestKillMidRunResumesWithoutRepeatingWrites(t *testing.T) {
	if dir := os.Getenv(killChildEnv); dir != "" {
		runKillChild(t, dir)
		return
	}
	if testing.Short() {
		t.Skip("starts and kills child processes")
	}
	dir := t.TempDir()
	effects := filepath.Join(dir, "effects.log")
	kills := killUntilDone(t, "TestKillMidRunResumesWithoutRepeatingWrites", dir, nil, 10*time.Second)

	store, err := filestore.New(filepath.Join(dir, "runs"))
	if err != nil {
		t.Fatal(err)
	}
	cp, err := store.Load(context.Background(), killRunID)
	if err != nil {
		t.Fatal(err)
	}
	st := cp.State
	if st.Status != harnesscore.StatusCompleted || st.Output != "all done" {
		t.Fatalf("status %s, output %q, error %+v", st.Status, st.Output, st.Error)
	}

	// No charge took effect twice.
	lines := effectLines(t, effects)
	took := map[string]int{}
	for _, key := range lines {
		took[key]++
		if took[key] > 1 {
			t.Errorf("charge %s took effect %d times", key, took[key])
		}
	}
	// Every charge the model asked for has one answer: done (and it took
	// effect once) or in doubt (it may or may not have taken effect).
	charged, inDoubt := 0, 0
	for _, m := range st.Messages {
		for _, p := range m.Parts {
			r := p.ToolResult
			if r == nil || r.Name != "charge" {
				continue
			}
			switch {
			case strings.HasPrefix(r.Content, "charged "):
				charged++
				if took[strings.TrimPrefix(r.Content, "charged ")] != 1 {
					t.Errorf("%q has no matching effect", r.Content)
				}
			case strings.Contains(r.Content, "The outcome of charge is unknown"):
				inDoubt++
			default:
				t.Errorf("unexpected charge result %q", r.Content)
			}
		}
	}
	if charged+inDoubt != killTurns || len(lines) < charged || len(lines) > killTurns {
		t.Errorf("%d charged, %d in doubt, %d effects, want %d answers", charged, inDoubt, len(lines), killTurns)
	}
	// Both crash paths must have happened: a charge cut off mid-call (in
	// doubt), and a finished charge whose recorded result was reused after a
	// later kill (charged, yet its effect is there exactly once).
	if kills < 3 || inDoubt == 0 || charged == 0 {
		t.Errorf("%d kills, %d in doubt, %d charged: the crash paths weren't all exercised", kills, inDoubt, charged)
	}
	checkJournalIsClean(t, filepath.Join(dir, "runs", killRunID, "journal.jsonl"))
	t.Logf("%d kills, %d charges done, %d in doubt, %d effects", kills, charged, inDoubt, len(lines))
}

// killUntilDone re-runs test as a child process on dir (the child calls
// runKillChild), killing it at various moments, until a child completes
// the run. wait bounds how long it waits for a charge before giving up on
// a kill. It returns how many children it killed.
func killUntilDone(t *testing.T, test, dir string, env []string, wait time.Duration) int {
	t.Helper()
	effects := filepath.Join(dir, "effects.log")
	kills, completed := 0, false
	for attempt := 0; attempt < 40 && !completed; attempt++ {
		cmd := exec.Command(os.Args[0], "-test.run=^"+test+"$", "-test.count=1", "-test.timeout=10m")
		cmd.Env = append(append(os.Environ(), killChildEnv+"="+dir), env...)
		var out bytes.Buffer
		cmd.Stdout, cmd.Stderr = &out, &out
		if err := cmd.Start(); err != nil {
			t.Fatal(err)
		}
		done := make(chan error, 1)
		go func() { done <- cmd.Wait() }()

		killed := false
		kill := func() {
			_ = cmd.Process.Kill() // SIGKILL: no cleanup, like a crash
			<-done
			killed = true
			kills++
		}
		before := len(effectLines(t, effects))
		// waitForCharge waits until a charge takes effect; false if the child
		// finished first.
		waitForCharge := func() bool {
			deadline := time.After(wait)
			for {
				select {
				case err := <-done:
					done <- err
					return false
				case <-deadline:
					return false
				case <-time.After(time.Millisecond):
					if len(effectLines(t, effects)) > before {
						return true
					}
				}
			}
		}
		killAfter := func(d time.Duration) {
			select {
			case err := <-done:
				done <- err
			case <-time.After(d):
				kill()
			}
		}
		switch {
		case attempt >= 20:
			// Enough kills: let it finish.
		case attempt%3 == 0:
			// As soon as a charge has taken effect, before its outcome is
			// journaled: the call is in doubt on resume.
			if waitForCharge() {
				kill()
			}
		case attempt%3 == 1:
			// Just after a charge finished (it sleeps 40ms after taking
			// effect): while its outcome is journaled, the checkpoint saved or
			// the next model call made. The resumed run must reuse the result.
			if waitForCharge() {
				killAfter(time.Duration(41+rand.IntN(20)) * time.Millisecond)
			}
		default:
			// Early, at a random moment: during start-up, the first save or
			// the replay of earlier steps.
			killAfter(time.Duration(1+rand.IntN(40)) * time.Millisecond)
		}
		if killed {
			continue
		}
		if err := <-done; err != nil {
			t.Fatalf("child %d failed: %v\n%s", attempt, err, out.String())
		}
		completed = true
	}
	if !completed {
		t.Fatal("the run never completed")
	}
	return kills
}

// runKillChild runs (or resumes) the run until it completes. The parent may
// kill it at any moment.
func runKillChild(t *testing.T, dir string) {
	store, err := filestore.New(filepath.Join(dir, "runs"))
	if err != nil {
		t.Fatal(err)
	}
	effects := filepath.Join(dir, "effects.log")
	src, err := tools.NewStatic(
		tools.Tool{
			Def: tools.Def{Name: "charge", Description: "Charge the card.", Risk: tools.RiskWrite,
				InputSchema: json.RawMessage(`{"type":"object","properties":{"n":{"type":"integer"}}}`)},
			Run: func(ctx context.Context, req tools.Request) (tools.Result, error) {
				f, err := os.OpenFile(effects, os.O_WRONLY|os.O_APPEND|os.O_CREATE, 0o600)
				if err != nil {
					return tools.Result{}, err
				}
				_, werr := fmt.Fprintln(f, req.IdempotencyKey)
				serr := f.Sync()
				f.Close()
				if err := errors.Join(werr, serr); err != nil {
					return tools.Result{}, err
				}
				// The effect has happened; the outcome isn't journaled yet.
				time.Sleep(40 * time.Millisecond)
				return tools.Result{Content: "charged " + req.IdempotencyKey}, nil
			},
		},
		tools.Tool{
			Def: tools.Def{Name: "lookup", Description: "Look up the balance.", Risk: tools.RiskRead},
			Run: func(context.Context, tools.Request) (tools.Result, error) {
				time.Sleep(5 * time.Millisecond)
				return tools.Result{Content: "balance ok"}, nil
			},
		},
	)
	if err != nil {
		t.Fatal(err)
	}
	// A deterministic model: what it says depends only on the conversation,
	// so a restarted process asks and answers the same way.
	client := clientFunc(func(ctx context.Context, req llm.Request) (llm.Response, error) {
		time.Sleep(3 * time.Millisecond)
		turn := 0
		for _, m := range req.Messages {
			if m.Role == llm.RoleAssistant && len(m.ToolCalls()) > 0 {
				turn++
			}
		}
		if turn >= killTurns {
			return llm.Response{Message: llm.Message{Role: llm.RoleAssistant, Parts: []llm.Part{llm.TextPart("all done")}}, StopReason: llm.StopEndTurn}, nil
		}
		charge := llm.ToolCallPart(llm.ToolCall{ID: fmt.Sprintf("t%d-charge", turn), Name: "charge", Arguments: json.RawMessage(fmt.Sprintf(`{"n":%d}`, turn))})
		parts := []llm.Part{charge}
		if turn%2 == 1 {
			lookup := llm.ToolCallPart(llm.ToolCall{ID: fmt.Sprintf("t%d-lookup", turn), Name: "lookup", Arguments: json.RawMessage(`{}`)})
			parts = []llm.Part{lookup, charge}
		}
		return llm.Response{Message: llm.Message{Role: llm.RoleAssistant, Parts: parts}, StopReason: llm.StopToolUse}, nil
	})
	var model llm.Client = client
	modelName, input := "m", "charge six times"
	if live := os.Getenv(killLiveModelEnv); live != "" {
		// The live test: a real local model decides what to call.
		oc, err := openaicompat.New(openaicompat.Ollama(), "")
		if err != nil {
			t.Fatal(err)
		}
		model, modelName = oc, live
		input = "Charge the customer three times, with amounts 10, 20 and 30: one call to the charge tool per amount, " +
			"passing the amount as n. When all three are done, reply with exactly: all done"
	}
	e, err := harnesscore.New(model, store, harnesscore.WithLogger(quietLogger()))
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	st, err := e.Resume(ctx, killRunID, src)
	if errors.Is(err, harnesscore.ErrNotFound) {
		st, err = e.Run(ctx, harnesscore.RunSpec{RunID: killRunID, Model: modelName, Input: input, Tools: src, MaxTurns: 20,
			System: "Use the tools to do what the user asks. Call one tool at a time. If a tool's outcome is unknown, do not call it again; say so in your reply."})
	}
	if err != nil {
		t.Fatalf("run: %v", err)
	}
	if st.Status != harnesscore.StatusCompleted {
		t.Fatalf("status %s", st.Status)
	}
}

func effectLines(t *testing.T, path string) []string {
	t.Helper()
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for line := range strings.SplitSeq(strings.TrimSpace(string(data)), "\n") {
		if line != "" {
			out = append(out, line)
		}
	}
	return out
}

// checkJournalIsClean checks that every line of the journal is a whole
// entry: partial lines left by kills were cut off.
func checkJournalIsClean(t *testing.T, path string) {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	n := 0
	for sc.Scan() {
		n++
		var e harnesscore.Entry
		if err := json.Unmarshal(sc.Bytes(), &e); err != nil {
			t.Errorf("journal line %d is damaged: %v", n, err)
		}
	}
	if n == 0 {
		t.Error("empty journal")
	}
}
