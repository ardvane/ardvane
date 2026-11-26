//go:build live

// Live end-to-end check of the engine on a real model (local Ollama, so no
// key and no data leaves the machine): a tool loop, then a crash right after
// the tool ran and a resume in a new engine. The tool must run exactly once.
//
//	go test -tags=live -v -run Live .
package harnesscore_test

import (
	"context"
	"net/http"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/harnesscore/harnesscore"
	"github.com/harnesscore/harnesscore/llm/openaicompat"
	"github.com/harnesscore/harnesscore/store/memstore"
	"github.com/harnesscore/harnesscore/tools"
)

func TestLiveEngineCrashAndResume(t *testing.T) {
	if resp, err := http.Get("http://localhost:11434/api/tags"); err != nil {
		t.Skip("Ollama is not running")
	} else {
		resp.Body.Close()
	}
	model := os.Getenv("HARNESSCORE_OLLAMA_MODEL")
	if model == "" {
		model = "llama3.2:latest"
	}
	client, err := openaicompat.New(openaicompat.Ollama(), "")
	if err != nil {
		t.Fatal(err)
	}

	var runs atomic.Int32
	type in struct {
		City string `json:"city"`
	}
	src, err := tools.NewStatic(tools.Typed(tools.Def{
		Name:        "get_weather",
		Description: "Get today's weather for a city.",
		InputSchema: []byte(`{"type":"object","properties":{"city":{"type":"string","description":"the city name"}},"required":["city"]}`),
		Risk:        tools.RiskWrite, // treated as a side effect: it must never run twice
	}, func(_ context.Context, a in) (tools.Result, error) {
		runs.Add(1)
		return tools.Result{Content: a.City + ": sunny, 31 degrees"}, nil
	}))
	if err != nil {
		t.Fatal(err)
	}

	// Checkpoint 3 (after the tool ran) is lost, as if the process died.
	store := &crashingStore{Store: memstore.New(), failAt: 3}
	rec := &recorder{}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	spec := harnesscore.RunSpec{
		Model: model, MaxTurns: 6,
		System: "Use the get_weather tool to answer weather questions. Never guess.",
		Input:  "What is the weather in Lahore today?",
		Tools:  src,
	}
	first, err := harnesscore.New(client, store, harnesscore.WithEvents(rec))
	if err != nil {
		t.Fatal(err)
	}
	st, err := first.Run(ctx, spec)
	t.Logf("first run: status=%s turns=%d err=%v", st.Status, st.Turns, err)
	if st.Status == harnesscore.StatusCompleted {
		t.Skipf("the model answered without calling the tool: %q", st.Output)
	}
	if err == nil || !strings.Contains(err.Error(), "simulated crash") || runs.Load() != 1 {
		t.Fatalf("expected a crash after one tool run; runs=%d err=%v", runs.Load(), err)
	}

	store.failAt = 0
	second, err := harnesscore.New(client, store, harnesscore.WithEvents(rec))
	if err != nil {
		t.Fatal(err)
	}
	st, err = second.Resume(ctx, st.RunID, src)
	if err != nil {
		t.Fatalf("resume: %v", err)
	}
	for _, ev := range rec.all() {
		switch {
		case ev.LLM != nil:
			t.Logf("%-13s %s model=%s tokens=%d/%d replayed=%v %dms", ev.Type, ev.Span.ID, ev.LLM.Model, ev.LLM.Usage.InputTokens, ev.LLM.Usage.OutputTokens, ev.LLM.Replayed, ev.Span.DurationMS)
		case ev.Tool != nil:
			t.Logf("%-13s %s %s replayed=%v", ev.Type, ev.Span.ID, ev.Tool.Name, ev.Tool.Replayed)
		default:
			t.Logf("%s", ev.Type)
		}
	}
	t.Logf("final answer after resume: %q (turns=%d, tokens in/out %d/%d)", st.Output, st.Turns, st.Usage.InputTokens, st.Usage.OutputTokens)
	if n := runs.Load(); n != 1 {
		t.Errorf("tool ran %d times across crash and resume, want exactly 1", n)
	}
	if !strings.Contains(strings.ToLower(st.Output), "sunny") && !strings.Contains(st.Output, "31") {
		t.Errorf("answer ignores the tool result: %q", st.Output)
	}
}
