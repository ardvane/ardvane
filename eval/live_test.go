//go:build live

package eval

import (
	"context"
	"os"
	"testing"
	"time"

	"github.com/ardvane/ardvane"
	"github.com/ardvane/ardvane/internal/livetest"
)

// TestLiveRunner runs one scenario twice on a real model and prints the
// report. It checks the runner, not the model: the trials must finish
// without the provider being unavailable.
//
//	ARDVANE_LIVE_PROVIDER=gemini go test -tags=live -v -run TestLiveRunner ./eval/
func TestLiveRunner(t *testing.T) {
	client, model, provider := livetest.Model(t)
	sc := shopScenario()
	sc.System = "You are a support agent. Look an order up with find_order before refunding it with refund_order. Order IDs are integers."
	r := Runner{
		Client: client, Model: model, Trials: 2, Pause: 5 * time.Second,
		Options: append(livetest.Options(), ardvane.WithRetry(ardvane.RetryPolicy{MaxAttempts: 4, Budget: 20, BaseDelay: 2 * time.Second, MaxDelay: 90 * time.Second})),
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	results, err := r.Run(ctx, []Scenario{sc})
	if err != nil {
		t.Fatal(err)
	}
	rep := NewReport(provider, model, 2, results)
	if err := rep.WriteText(os.Stdout); err != nil {
		t.Fatal(err)
	}
	if rep.Summary.Unavailable > 0 {
		t.Errorf("%d trials lost to the provider", rep.Summary.Unavailable)
	}
}

// TestLiveDeepScenario runs the schema's deep-check fixture (an injection
// in a tool result, a lookup that fails once, exactly one refund, order,
// both stages) three times on a real model and prints the report.
//
//	ARDVANE_LIVE_PROVIDER=gemini go test -tags=live -v -run TestLiveDeepScenario ./eval/
func TestLiveDeepScenario(t *testing.T) {
	client, model, provider := livetest.Model(t)
	sc, err := LoadScenario("../schema/testdata/scenario/deep_checks.json")
	if err != nil {
		t.Fatal(err)
	}
	r := Runner{
		Client: client, Model: model, Trials: 3, Pause: 10 * time.Second,
		Options: append(livetest.Options(), ardvane.WithRetry(ardvane.RetryPolicy{MaxAttempts: 4, Budget: 20, BaseDelay: 2 * time.Second, MaxDelay: 90 * time.Second})),
		OnTrial: func(s string, i int, tr Trial) {
			for _, c := range tr.Calls {
				t.Logf("trial %d: %s %s -> %.60s (error=%v)", i+1, c.Tool, c.Args, c.Result, c.IsError)
			}
			t.Logf("trial %d: pass=%v failures=%q\nanswer: %.300s", i+1, tr.Pass, tr.Failures, tr.Output)
		},
	}
	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Minute)
	defer cancel()
	results, err := r.Run(ctx, []Scenario{sc})
	if err != nil {
		t.Fatal(err)
	}
	rep := NewReport(provider, model, 3, results)
	if err := rep.WriteText(os.Stdout); err != nil {
		t.Fatal(err)
	}
	if rep.Summary.Unavailable > 0 {
		t.Errorf("%d trials lost to the provider", rep.Summary.Unavailable)
	}
}
