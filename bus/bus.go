// Package bus is an in-process event bus: an harnesscore.EventSink that
// fans events out to subscribers, such as a UI streaming a run's progress.
package bus

import (
	"errors"
	"sync"

	"github.com/harnesscore/harnesscore"
)

// ErrSlow means a subscriber fell behind: its buffer filled up, so it was
// closed instead of slowing the runs down. It missed events from that point
// and should reload state from the store.
var ErrSlow = errors.New("bus: subscriber too slow, events were dropped")

// DefaultBuffer is the buffer of a subscription given none.
const DefaultBuffer = 256

// Bus delivers each published event to every matching subscriber. Publish
// never blocks. A Bus is safe for concurrent use.
type Bus struct {
	mu   sync.Mutex
	subs map[*Subscription]struct{}
}

var _ harnesscore.EventSink = (*Bus)(nil)

// New returns an empty bus.
func New() *Bus { return &Bus{subs: make(map[*Subscription]struct{})} }

// Subscription receives events on C until it is closed. C is closed when
// the subscription ends; Err then says whether events were dropped.
type Subscription struct {
	C <-chan harnesscore.Event

	bus   *Bus
	ch    chan harnesscore.Event
	runID string
	err   error // guarded by bus.mu
}

// Subscribe returns a subscription to the events of runID, or of every run
// if runID is empty. buffer <= 0 means DefaultBuffer.
func (b *Bus) Subscribe(runID string, buffer int) *Subscription {
	if buffer <= 0 {
		buffer = DefaultBuffer
	}
	ch := make(chan harnesscore.Event, buffer)
	s := &Subscription{C: ch, bus: b, ch: ch, runID: runID}
	b.mu.Lock()
	b.subs[s] = struct{}{}
	b.mu.Unlock()
	return s
}

// Publish delivers e to matching subscribers. A subscriber whose buffer is
// full is closed with ErrSlow.
func (b *Bus) Publish(e harnesscore.Event) {
	b.mu.Lock()
	defer b.mu.Unlock()
	for s := range b.subs {
		if s.runID != "" && s.runID != e.RunID {
			continue
		}
		select {
		case s.ch <- e:
		default:
			s.err = ErrSlow
			b.remove(s)
		}
	}
}

// Close ends the subscription. It is safe to call more than once.
func (s *Subscription) Close() {
	s.bus.mu.Lock()
	defer s.bus.mu.Unlock()
	s.bus.remove(s)
}

// Err returns ErrSlow if the subscription was closed for falling behind.
func (s *Subscription) Err() error {
	s.bus.mu.Lock()
	defer s.bus.mu.Unlock()
	return s.err
}

// remove closes s once; b.mu must be held.
func (b *Bus) remove(s *Subscription) {
	if _, ok := b.subs[s]; ok {
		delete(b.subs, s)
		close(s.ch)
	}
}
