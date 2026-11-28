// Package memstore keeps checkpoints and journals in memory. It is the
// reference Store implementation, for tests and for runs that don't need to
// survive the process.
package memstore

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync"

	"github.com/harnesscore/harnesscore"
)

// Store is an in-memory harnesscore.Store. It stores JSON copies, so values
// read back never alias the caller's. It is safe for concurrent use.
type Store struct {
	mu          sync.Mutex
	checkpoints map[string]stored
	journal     map[journalKey][]byte
}

type stored struct {
	version int
	data    []byte
}

type journalKey struct {
	runID string
	seq   int
}

var _ harnesscore.Store = (*Store)(nil)

// New returns an empty store.
func New() *Store {
	return &Store{checkpoints: make(map[string]stored), journal: make(map[journalKey][]byte)}
}

// Save stores cp if its Version is the stored version plus one.
func (s *Store) Save(ctx context.Context, cp harnesscore.Checkpoint) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if cp.State.RunID == "" {
		return errors.New("memstore: checkpoint has no run ID")
	}
	data, err := json.Marshal(cp)
	if err != nil {
		return fmt.Errorf("memstore: encode checkpoint: %w", err)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if cur := s.checkpoints[cp.State.RunID].version; cp.Version != cur+1 {
		return fmt.Errorf("%w: run %s is at version %d, got %d", harnesscore.ErrConflict, cp.State.RunID, cur, cp.Version)
	}
	s.checkpoints[cp.State.RunID] = stored{version: cp.Version, data: data}
	return nil
}

// Load returns the latest checkpoint of runID.
func (s *Store) Load(ctx context.Context, runID string) (harnesscore.Checkpoint, error) {
	if err := ctx.Err(); err != nil {
		return harnesscore.Checkpoint{}, err
	}
	s.mu.Lock()
	c, ok := s.checkpoints[runID]
	s.mu.Unlock()
	if !ok {
		return harnesscore.Checkpoint{}, fmt.Errorf("%w: %s", harnesscore.ErrNotFound, runID)
	}
	var cp harnesscore.Checkpoint
	if err := json.Unmarshal(c.data, &cp); err != nil {
		return harnesscore.Checkpoint{}, fmt.Errorf("memstore: decode checkpoint: %w", err)
	}
	return cp, nil
}

// Get returns the journal entry at seq, if there is one.
func (s *Store) Get(ctx context.Context, runID string, seq int) (harnesscore.Entry, bool, error) {
	if err := ctx.Err(); err != nil {
		return harnesscore.Entry{}, false, err
	}
	s.mu.Lock()
	data, ok := s.journal[journalKey{runID, seq}]
	s.mu.Unlock()
	if !ok {
		return harnesscore.Entry{}, false, nil
	}
	var e harnesscore.Entry
	if err := json.Unmarshal(data, &e); err != nil {
		return harnesscore.Entry{}, false, fmt.Errorf("memstore: decode journal entry: %w", err)
	}
	return e, true, nil
}

// Put stores e unless its position is taken (a pending entry may be
// replaced once by its outcome).
func (s *Store) Put(ctx context.Context, e harnesscore.Entry) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if e.RunID == "" {
		return errors.New("memstore: journal entry has no run ID")
	}
	data, err := json.Marshal(e)
	if err != nil {
		return fmt.Errorf("memstore: encode journal entry: %w", err)
	}
	k := journalKey{e.RunID, e.Seq}
	s.mu.Lock()
	defer s.mu.Unlock()
	if old, ok := s.journal[k]; ok {
		var prev harnesscore.Entry
		if err := json.Unmarshal(old, &prev); err != nil {
			return fmt.Errorf("memstore: decode journal entry: %w", err)
		}
		// Only a pending entry may be replaced, by the outcome of that call.
		if !prev.Pending || e.Pending || prev.Kind != e.Kind || prev.Fingerprint != e.Fingerprint {
			return fmt.Errorf("%w: run %s seq %d", harnesscore.ErrEntryExists, e.RunID, e.Seq)
		}
	}
	s.journal[k] = data
	return nil
}
