package route_test

import (
	"context"
	"sync"
	"testing"

	"github.com/ardvane/ardvane"
	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/llm/llmtest"
	"github.com/ardvane/ardvane/llm/route"
	"github.com/ardvane/ardvane/store/memstore"
)

// A run whose first model is out of quota is answered by the second, and
// the run's events and saved messages say which model answered.
func TestEngineRunFallsBackAndReportsWho(t *testing.T) {
	primary := llmtest.NewScripted(llmtest.Fail(&llm.Error{Provider: "p", Kind: llm.ErrQuota, Message: "no credit"}))
	backup := llmtest.NewScripted(llmtest.Reply(llm.TextPart("Hello from the backup.")))
	f, err := route.NewFallback([]route.Entry{
		{Name: "primary", Client: primary, Model: "big-model"},
		{Name: "backup", Client: backup, Model: "small-model"},
	})
	if err != nil {
		t.Fatal(err)
	}
	var mu sync.Mutex
	var origins []string
	sink := ardvane.SinkFunc(func(ev ardvane.Event) {
		if ev.Type == ardvane.EventLLMCall && ev.LLM != nil {
			mu.Lock()
			origins = append(origins, ev.LLM.Origin)
			mu.Unlock()
		}
	})
	e, err := ardvane.New(f, memstore.New(), ardvane.WithEvents(sink))
	if err != nil {
		t.Fatal(err)
	}
	st, err := e.Run(context.Background(), ardvane.RunSpec{Model: "route", Input: "hi"})
	if err != nil {
		t.Fatal(err)
	}
	last := st.Messages[len(st.Messages)-1]
	if last.Text() != "Hello from the backup." || last.Origin != "backup" {
		t.Errorf("last message %+v", last)
	}
	if len(origins) != 1 || origins[0] != "backup" {
		t.Errorf("llm_call origins %v", origins)
	}
	if got := backup.Requests()[0].Model; got != "small-model" {
		t.Errorf("backup was asked for %q", got)
	}
}
