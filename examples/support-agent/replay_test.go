package main

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/ardvane/ardvane/eval"
)

// fixtureMeta describes a recorded run: what to replay it with.
type fixtureMeta struct {
	Provider string `json:"provider"`
	Model    string `json:"model"`
	Ticket   string `json:"ticket"`
	Output   string `json:"output"`
}

// TestReplayBrokenLamp replays a real model's handling of the broken-lamp
// ticket (recorded by TestLiveRecordBrokenLamp) through today's harness:
// free and deterministic, so it runs in CI. If the agent's prompts, tools
// or the engine change what the model is asked, the replay diverges and
// this test says to re-record.
func TestReplayBrokenLamp(t *testing.T) {
	var meta fixtureMeta
	data, err := os.ReadFile("testdata/broken_lamp.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &meta); err != nil {
		t.Fatal(err)
	}
	rc, err := eval.LoadReplay("testdata/broken_lamp.journal.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	s := newShop(time.Now())
	approver, _ := newApprover("yes", strings.NewReader(""), io.Discard)
	st, err := handleTicket(context.Background(), rc, meta.Model, meta.Ticket, s, approver, nil, nil)
	if err != nil {
		t.Fatalf("replay of the %s recording failed: %v (replay: %v)", meta.Model, err, rc.Err())
	}
	if rc.Err() != nil || rc.Remaining() != 0 {
		t.Fatalf("replay: %v, %d recorded calls unused", rc.Err(), rc.Remaining())
	}
	// The same effects as the real run: one full refund of the lamp.
	if len(s.refunds) != 1 || s.refunds[0].OrderID != "ord_5001" || s.refunds[0].AmountCents != 4900 {
		t.Errorf("refunds %+v", s.refunds)
	}
	if st.Output != meta.Output {
		t.Errorf("reply changed:\n got %q\nwant %q", st.Output, meta.Output)
	}
}

// TestReplayCatchesAChangedAgent proves the replay guards something: a
// different ticket (so a different conversation) diverges at the first
// model call instead of quietly replaying old answers.
func TestReplayCatchesAChangedAgent(t *testing.T) {
	rc, err := eval.LoadReplay("testdata/broken_lamp.journal.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	approver, _ := newApprover("yes", strings.NewReader(""), io.Discard)
	s := newShop(time.Now())
	if _, err := handleTicket(context.Background(), rc, "gemini-flash-lite-latest", "Where is my monitor arm?", s, approver, nil, nil); err == nil {
		t.Fatal("a different conversation replayed without complaint")
	}
	if !errors.Is(rc.Err(), eval.ErrReplayDiverged) || len(s.refunds) != 0 {
		t.Errorf("replay err %v, refunds %+v", rc.Err(), s.refunds)
	}
}
