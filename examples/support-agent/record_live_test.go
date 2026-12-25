//go:build live

package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/ardvane/ardvane"
	"github.com/ardvane/ardvane/internal/livetest"
	"github.com/ardvane/ardvane/store/filestore"
)

// TestLiveRecordBrokenLamp records the broken-lamp ticket on a real model
// into testdata, for TestReplayBrokenLamp. It runs only when asked, because
// re-recording changes the fixture:
//
//	ARDVANE_RECORD=1 ARDVANE_LIVE_PROVIDER=gemini go test -tags=live -run TestLiveRecordBrokenLamp ./examples/support-agent/
func TestLiveRecordBrokenLamp(t *testing.T) {
	if os.Getenv("ARDVANE_RECORD") != "1" {
		t.Skip("set ARDVANE_RECORD=1 to re-record the fixture")
	}
	client, model, provider := livetest.Model(t)
	dir := t.TempDir()
	store, err := filestore.New(dir)
	if err != nil {
		t.Fatal(err)
	}
	s := newShop(time.Now())
	approver, _ := newApprover("yes", strings.NewReader(""), nil)
	opts := append(livetest.Options(), ardvane.WithRetry(ardvane.RetryPolicy{MaxAttempts: 4, Budget: 20, BaseDelay: 2 * time.Second, MaxDelay: 90 * time.Second}))
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	st, err := handleTicket(ctx, client, model, defaultTicket, s, approver, nil, store, opts...)
	if err != nil {
		t.Fatal(err)
	}
	if len(s.refunds) != 1 {
		t.Fatalf("the recorded run must refund once to be a good fixture; it made %d refunds", len(s.refunds))
	}
	journal, err := os.ReadFile(filepath.Join(dir, st.RunID, "journal.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	meta, _ := json.MarshalIndent(fixtureMeta{Provider: provider, Model: model, Ticket: defaultTicket, Output: st.Output}, "", "  ")
	if err := os.WriteFile("testdata/broken_lamp.journal.jsonl", journal, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile("testdata/broken_lamp.json", append(meta, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("recorded %s / %s: %d turns, reply:\n%s", provider, model, st.Turns, st.Output)
}
