package eval

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"sync"

	"github.com/ardvane/ardvane"
	"github.com/ardvane/ardvane/llm"
)

// ReplayClient answers model calls from a recorded run's journal instead of
// a provider, so a real run becomes a free, deterministic regression test:
// record once, replay forever. There is no separate recording format; a
// journal (a filestore session's journal.jsonl, for example) is the fixture.
//
// Each call must be the request the recorded run made at that point: its
// fingerprint (RequestFingerprint) must match the journal's. If the harness
// now asks something else (a changed prompt, tool, message or model), the
// replay diverges and the call fails with ErrReplayDiverged, saying which
// call. That is the signal: either the change was unintended, or it's time
// to re-record and re-measure.
type ReplayClient struct {
	mu       sync.Mutex
	calls    []ardvane.Entry
	next     int
	diverged error
}

var _ llm.Client = (*ReplayClient)(nil)

var (
	// ErrReplayDiverged means a model call differs from the recording.
	ErrReplayDiverged = errors.New("eval: replay diverged from the recording")
	// ErrReplayExhausted means the run made more model calls than were
	// recorded.
	ErrReplayExhausted = errors.New("eval: replay ran out of recorded model calls")
)

// NewReplayClient replays the model calls among entries, in journal order.
// When a position appears more than once (a pending entry and its outcome),
// the last one counts, as in the journal itself.
func NewReplayClient(entries []ardvane.Entry) (*ReplayClient, error) {
	bySeq := map[int]ardvane.Entry{}
	for _, e := range entries {
		bySeq[e.Seq] = e
	}
	var calls []ardvane.Entry
	for _, e := range bySeq {
		if e.Kind == ardvane.EntryLLMCall {
			if e.LLM == nil {
				return nil, fmt.Errorf("eval: journal entry %d is a model call without a reply", e.Seq)
			}
			calls = append(calls, e)
		}
	}
	if len(calls) == 0 {
		return nil, errors.New("eval: the journal has no model calls to replay")
	}
	slices.SortFunc(calls, func(a, b ardvane.Entry) int { return a.Seq - b.Seq })
	return &ReplayClient{calls: calls}, nil
}

// LoadReplay reads a journal file and replays its model calls.
func LoadReplay(path string) (*ReplayClient, error) {
	entries, err := LoadJournal(path)
	if err != nil {
		return nil, err
	}
	return NewReplayClient(entries)
}

// LoadJournal reads a journal in JSON Lines (one entry per line), as the
// file store writes it. A partial last line, left by a process that died
// mid-write, is ignored like the store ignores it; any other bad line is an
// error.
func LoadJournal(path string) ([]ardvane.Entry, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var out []ardvane.Entry
	r := bufio.NewReader(bytes.NewReader(data))
	for n := 1; ; n++ {
		line, err := r.ReadBytes('\n')
		if errors.Is(err, io.EOF) && len(bytes.TrimSpace(line)) > 0 {
			break // unfinished last line
		}
		if len(bytes.TrimSpace(line)) > 0 {
			var e ardvane.Entry
			if uerr := json.Unmarshal(line, &e); uerr != nil {
				return nil, fmt.Errorf("%s: line %d is not a journal entry: %w", path, n, uerr)
			}
			out = append(out, e)
		}
		if err != nil {
			break
		}
	}
	return out, nil
}

// Chat returns the next recorded reply if req is the recorded request.
func (c *ReplayClient) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	if err := ctx.Err(); err != nil {
		return llm.Response{}, err
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.diverged != nil {
		return llm.Response{}, c.diverged
	}
	if c.next >= len(c.calls) {
		c.diverged = fmt.Errorf("%w: the run made model call %d, but only %d were recorded", ErrReplayExhausted, c.next+1, len(c.calls))
		return llm.Response{}, c.fail(c.diverged)
	}
	want := c.calls[c.next]
	got, err := ardvane.RequestFingerprint(req)
	if err != nil {
		return llm.Response{}, err
	}
	if got != want.Fingerprint {
		c.diverged = fmt.Errorf("%w at model call %d (journal position %d): the harness now sends a different request "+
			"(prompt, tools, messages or model) than the recorded run did; if the change is intended, re-record the fixture",
			ErrReplayDiverged, c.next+1, want.Seq)
		return llm.Response{}, c.fail(c.diverged)
	}
	c.next++
	resp := *want.LLM
	resp.Message.Parts = slices.Clone(resp.Message.Parts)
	return resp, nil
}

// fail wraps err so the engine fails the run at once instead of retrying.
func (c *ReplayClient) fail(err error) error {
	return &llm.Error{Provider: "replay", Kind: llm.ErrInvalidRequest, Message: err.Error(), Err: err}
}

// Err returns why the replay diverged or ran out, or nil.
func (c *ReplayClient) Err() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.diverged
}

// Remaining counts recorded model calls not yet replayed. A replay that
// ends with calls left asked fewer questions than the recorded run.
func (c *ReplayClient) Remaining() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.calls) - c.next
}
