package bus_test

import (
	"context"
	"errors"
	"testing"

	"github.com/harnesscore/harnesscore"
	"github.com/harnesscore/harnesscore/bus"
	"github.com/harnesscore/harnesscore/llm"
	"github.com/harnesscore/harnesscore/llm/llmtest"
	"github.com/harnesscore/harnesscore/store/memstore"
)

func ev(run string) harnesscore.Event {
	return harnesscore.Event{Type: harnesscore.EventRunStarted, RunID: run}
}

func TestFiltersByRun(t *testing.T) {
	b := bus.New()
	one := b.Subscribe("r1", 4)
	all := b.Subscribe("", 4)
	b.Publish(ev("r1"))
	b.Publish(ev("r2"))
	if len(one.C) != 1 || (<-one.C).RunID != "r1" {
		t.Error("run subscriber got other runs' events")
	}
	if len(all.C) != 2 {
		t.Errorf("all-runs subscriber got %d events", len(all.C))
	}
}

func TestSlowSubscriberIsClosedNotBlocking(t *testing.T) {
	b := bus.New()
	slow := b.Subscribe("", 2)
	fast := b.Subscribe("", 10)
	for range 5 {
		b.Publish(ev("r")) // must not block
	}
	n := 0
	for range slow.C {
		n++
	}
	if n != 2 || !errors.Is(slow.Err(), bus.ErrSlow) {
		t.Errorf("slow subscriber got %d events, err %v", n, slow.Err())
	}
	if len(fast.C) != 5 || fast.Err() != nil {
		t.Errorf("fast subscriber got %d events, err %v", len(fast.C), fast.Err())
	}
}

func TestCloseIsIdempotent(t *testing.T) {
	b := bus.New()
	s := b.Subscribe("", 0)
	s.Close()
	s.Close()
	b.Publish(ev("r")) // no send on a closed channel
	if _, open := <-s.C; open || s.Err() != nil {
		t.Errorf("closed subscription: open %v err %v", open, s.Err())
	}
}

func TestStreamsARun(t *testing.T) {
	b := bus.New()
	sub := b.Subscribe("run-1", 0)
	e, err := harnesscore.New(llmtest.NewScripted(llmtest.Reply(llm.TextPart("hi"))), memstore.New(), harnesscore.WithEvents(b))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := e.Run(context.Background(), harnesscore.RunSpec{RunID: "run-1", Model: "m", Input: "x"}); err != nil {
		t.Fatal(err)
	}
	sub.Close()
	var types []harnesscore.EventType
	for e := range sub.C {
		types = append(types, e.Type)
	}
	if len(types) != 3 || types[2] != harnesscore.EventRunCompleted {
		t.Errorf("events = %v", types)
	}
}
