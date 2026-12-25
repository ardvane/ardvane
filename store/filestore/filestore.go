// Package filestore keeps checkpoints and journals in files, one directory
// per run. It is the Store for local use (the CLI's sessions) and survives
// crashes and restarts.
//
// Layout under the store's directory:
//
//	<run-id>/
//	    checkpoint.json   the latest checkpoint, replaced atomically
//	    journal.jsonl     every model and tool call, one JSON entry per line
//	    store.lock        held briefly by every read and write
//	    session.lock      held by Lock for as long as a process runs the run
//
// Crash safety:
//   - A checkpoint is written to a temporary file, synced to disk and renamed
//     over the old one, so a crash leaves either the old or the new
//     checkpoint, never half of one.
//   - A journal entry is appended and synced before Put returns. A crash
//     during an append leaves a partial last line; it is ignored when read
//     and cut off before the next append. That entry was never acknowledged,
//     so the engine doesn't rely on it.
//   - A damaged line anywhere else fails every read and write of that
//     journal: the store never guesses which calls happened.
//
// Several processes may use one directory: every read and write takes a
// file lock, checkpoint versions stop two processes from overwriting each
// other's progress, and journal positions are write-once across processes.
// Lock gives a process exclusive use of a run, for example so a second
// terminal can't resume a session that is already running.
//
// File locks need Linux, macOS or another Unix; elsewhere every operation
// fails rather than running unprotected.
//
// Files are created readable by their owner only (0600, directories 0700),
// because transcripts can contain sensitive data.
package filestore

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/harnesscore/harnesscore"
)

const (
	checkpointFile = "checkpoint.json"
	journalFile    = "journal.jsonl"
	storeLockFile  = "store.lock"
	sessionLock    = "session.lock"
	maxRunIDLen    = 128
)

// ErrLocked is returned by Lock when another process (or another Lock in
// this one) holds the run.
var ErrLocked = errors.New("filestore: run is in use by another process")

// Store is a harnesscore.Store on the local file system. It is safe for
// concurrent use, also by several processes sharing one directory.
type Store struct {
	dir string

	// mu serialises this process's operations; file locks do the same
	// across processes. It also guards journals.
	mu       sync.Mutex
	journals map[string]*journalIndex
}

var _ harnesscore.Store = (*Store)(nil)

// journalIndex is what this process knows about one run's journal file.
// The file only grows (apart from cutting off a partial last line, which is
// never indexed), so the index stays valid and only new lines are read.
type journalIndex struct {
	size    int64 // bytes of complete lines indexed so far
	entries map[int]indexed
}

type indexed struct {
	offset      int64
	length      int // without the newline
	kind        harnesscore.EntryKind
	pending     bool
	fingerprint string
}

// New returns a store that keeps runs in dir, creating it if needed.
func New(dir string) (*Store, error) {
	if dir == "" {
		return nil, errors.New("filestore: New needs a directory")
	}
	abs, err := filepath.Abs(dir)
	if err != nil {
		return nil, fmt.Errorf("filestore: %w", err)
	}
	if err := os.MkdirAll(abs, 0o700); err != nil {
		return nil, fmt.Errorf("filestore: %w", err)
	}
	return &Store{dir: abs, journals: make(map[string]*journalIndex)}, nil
}

// Dir returns the store's directory.
func (s *Store) Dir() string { return s.dir }

// runDir returns the run's directory. Run IDs become directory names, so
// only plain names are accepted: no path separators, no "..", nothing
// hidden.
func (s *Store) runDir(runID string) (string, error) {
	if runID == "" || len(runID) > maxRunIDLen || runID[0] == '.' || runID[0] == '-' {
		return "", fmt.Errorf("filestore: invalid run ID %q: want 1-%d letters, digits, '.', '_' or '-', not starting with '.' or '-'", runID, maxRunIDLen)
	}
	for _, c := range runID {
		ok := c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '.' || c == '_' || c == '-'
		if !ok {
			return "", fmt.Errorf("filestore: invalid run ID %q: want 1-%d letters, digits, '.', '_' or '-', not starting with '.' or '-'", runID, maxRunIDLen)
		}
	}
	return filepath.Join(s.dir, runID), nil
}

// Lock gives this process exclusive use of a run until release is called
// or the process exits (the operating system drops the lock even after a
// crash). It returns ErrLocked at once if the run is already held. Save,
// Put and the other methods don't need it; it is for hosts such as the CLI
// that must not run one session twice.
func (s *Store) Lock(runID string) (release func(), err error) {
	dir, err := s.runDir(runID)
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, fmt.Errorf("filestore: %w", err)
	}
	unlock, err := tryLock(filepath.Join(dir, sessionLock), true)
	if errors.Is(err, errWouldBlock) {
		return nil, fmt.Errorf("%w: %s", ErrLocked, runID)
	}
	if err != nil {
		return nil, fmt.Errorf("filestore: locking run %s: %w", runID, err)
	}
	return unlock, nil
}

// Save stores cp if its Version is the stored version plus one.
func (s *Store) Save(ctx context.Context, cp harnesscore.Checkpoint) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	dir, err := s.runDir(cp.State.RunID)
	if err != nil {
		return err
	}
	data, err := json.MarshalIndent(cp, "", "  ")
	if err != nil {
		return fmt.Errorf("filestore: encode checkpoint: %w", err)
	}
	data = append(data, '\n')

	s.mu.Lock()
	defer s.mu.Unlock()
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return fmt.Errorf("filestore: %w", err)
	}
	unlock, err := lock(ctx, filepath.Join(dir, storeLockFile), true)
	if err != nil {
		return err
	}
	defer unlock()

	cur, err := readCheckpoint(dir)
	switch {
	case errors.Is(err, fs.ErrNotExist):
		cur.Version = 0
	case err != nil:
		return err
	}
	if cp.Version != cur.Version+1 {
		return fmt.Errorf("%w: run %s is at version %d, got %d", harnesscore.ErrConflict, cp.State.RunID, cur.Version, cp.Version)
	}
	return writeAtomic(dir, checkpointFile, data)
}

// Load returns the latest checkpoint of runID.
func (s *Store) Load(ctx context.Context, runID string) (harnesscore.Checkpoint, error) {
	if err := ctx.Err(); err != nil {
		return harnesscore.Checkpoint{}, err
	}
	dir, err := s.runDir(runID)
	if err != nil {
		return harnesscore.Checkpoint{}, err
	}
	// No lock needed: the checkpoint is replaced by rename, so a reader sees
	// either the old file or the new one.
	cp, err := readCheckpoint(dir)
	if errors.Is(err, fs.ErrNotExist) {
		return harnesscore.Checkpoint{}, fmt.Errorf("%w: %s", harnesscore.ErrNotFound, runID)
	}
	return cp, err
}

func readCheckpoint(dir string) (harnesscore.Checkpoint, error) {
	path := filepath.Join(dir, checkpointFile)
	data, err := os.ReadFile(path)
	if err != nil {
		return harnesscore.Checkpoint{}, err
	}
	var cp harnesscore.Checkpoint
	if err := json.Unmarshal(data, &cp); err != nil {
		return harnesscore.Checkpoint{}, fmt.Errorf("filestore: %s is damaged: %w", path, err)
	}
	return cp, nil
}

// writeAtomic replaces dir/name with data: write a temporary file, sync it,
// rename it over the old one, then sync the directory so the rename itself
// survives a power cut.
func writeAtomic(dir, name string, data []byte) (err error) {
	tmp, err := os.CreateTemp(dir, name+".tmp-*") // created 0600
	if err != nil {
		return fmt.Errorf("filestore: %w", err)
	}
	defer func() {
		if err != nil {
			_ = tmp.Close()
			_ = os.Remove(tmp.Name())
		}
	}()
	if _, err = tmp.Write(data); err != nil {
		return fmt.Errorf("filestore: writing %s: %w", name, err)
	}
	if err = tmp.Sync(); err != nil {
		return fmt.Errorf("filestore: syncing %s: %w", name, err)
	}
	if err = tmp.Close(); err != nil {
		return fmt.Errorf("filestore: writing %s: %w", name, err)
	}
	if err = os.Rename(tmp.Name(), filepath.Join(dir, name)); err != nil {
		return fmt.Errorf("filestore: replacing %s: %w", name, err)
	}
	return syncDir(dir)
}

func syncDir(dir string) error {
	d, err := os.Open(dir)
	if err != nil {
		return fmt.Errorf("filestore: %w", err)
	}
	defer d.Close()
	if err := d.Sync(); err != nil {
		return fmt.Errorf("filestore: syncing %s: %w", dir, err)
	}
	return nil
}

// Get returns the journal entry at seq, if there is one.
func (s *Store) Get(ctx context.Context, runID string, seq int) (harnesscore.Entry, bool, error) {
	if err := ctx.Err(); err != nil {
		return harnesscore.Entry{}, false, err
	}
	dir, err := s.runDir(runID)
	if err != nil {
		return harnesscore.Entry{}, false, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, err := os.Stat(dir); errors.Is(err, fs.ErrNotExist) {
		return harnesscore.Entry{}, false, nil
	}
	unlock, err := lock(ctx, filepath.Join(dir, storeLockFile), false)
	if err != nil {
		return harnesscore.Entry{}, false, err
	}
	defer unlock()

	idx, err := s.index(dir, runID, false)
	if err != nil {
		return harnesscore.Entry{}, false, err
	}
	at, ok := idx.entries[seq]
	if !ok {
		return harnesscore.Entry{}, false, nil
	}
	e, err := readEntry(filepath.Join(dir, journalFile), at)
	if err != nil {
		return harnesscore.Entry{}, false, err
	}
	return e, true, nil
}

// Put appends e unless its position is taken (a pending entry may be
// replaced once by its outcome). It returns once the entry is on disk.
func (s *Store) Put(ctx context.Context, e harnesscore.Entry) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	dir, err := s.runDir(e.RunID)
	if err != nil {
		return err
	}
	if e.Seq < 0 {
		return fmt.Errorf("filestore: journal entry has negative seq %d", e.Seq)
	}
	line, err := json.Marshal(e)
	if err != nil {
		return fmt.Errorf("filestore: encode journal entry: %w", err)
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return fmt.Errorf("filestore: %w", err)
	}
	unlock, err := lock(ctx, filepath.Join(dir, storeLockFile), true)
	if err != nil {
		return err
	}
	defer unlock()

	idx, err := s.index(dir, e.RunID, true)
	if err != nil {
		return err
	}
	if prev, ok := idx.entries[e.Seq]; ok {
		// Only a pending entry may be replaced, by the outcome of that call.
		if !prev.pending || e.Pending || prev.kind != e.Kind || prev.fingerprint != e.Fingerprint {
			return fmt.Errorf("%w: run %s seq %d", harnesscore.ErrEntryExists, e.RunID, e.Seq)
		}
	}

	path := filepath.Join(dir, journalFile)
	_, statErr := os.Stat(path)
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_APPEND|os.O_CREATE, 0o600)
	if err != nil {
		return fmt.Errorf("filestore: %w", err)
	}
	_, werr := f.Write(append(line, '\n'))
	serr := f.Sync()
	cerr := f.Close()
	if err := errors.Join(werr, serr, cerr); err != nil {
		// What reached the file is unknown: forget the cached index so the
		// next operation reads the file again.
		delete(s.journals, e.RunID)
		return fmt.Errorf("filestore: appending to %s: %w", path, err)
	}
	if errors.Is(statErr, fs.ErrNotExist) {
		if err := syncDir(dir); err != nil {
			return err
		}
	}
	idx.entries[e.Seq] = indexed{offset: idx.size, length: len(line), kind: e.Kind, pending: e.Pending, fingerprint: e.Fingerprint}
	idx.size += int64(len(line)) + 1
	return nil
}

// index brings this process's index of the run's journal up to date by
// reading the lines appended since it last looked. With repair, a partial
// last line (left by a crash during an append) is cut off so the next
// append starts on a fresh line. The caller holds s.mu and the store lock.
func (s *Store) index(dir, runID string, repair bool) (*journalIndex, error) {
	path := filepath.Join(dir, journalFile)
	idx := s.journals[runID]
	st, err := os.Stat(path)
	if errors.Is(err, fs.ErrNotExist) {
		idx = &journalIndex{entries: make(map[int]indexed)}
		s.journals[runID] = idx
		return idx, nil
	}
	if err != nil {
		return nil, fmt.Errorf("filestore: %w", err)
	}
	if idx == nil || st.Size() < idx.size {
		idx = &journalIndex{entries: make(map[int]indexed)}
	}
	if st.Size() == idx.size {
		s.journals[runID] = idx
		return idx, nil
	}

	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("filestore: %w", err)
	}
	defer f.Close()
	if _, err := f.Seek(idx.size, io.SeekStart); err != nil {
		return nil, fmt.Errorf("filestore: %w", err)
	}
	r := bufio.NewReader(f)
	for {
		line, err := r.ReadBytes('\n')
		if errors.Is(err, io.EOF) {
			if len(line) > 0 && repair {
				// A partial line from an append that never finished.
				if err := os.Truncate(path, idx.size); err != nil {
					return nil, fmt.Errorf("filestore: cutting off the unfinished last line of %s: %w", path, err)
				}
			}
			break
		}
		if err != nil {
			return nil, fmt.Errorf("filestore: reading %s: %w", path, err)
		}
		var head struct {
			RunID       string                `json:"run_id"`
			Seq         *int                  `json:"seq"`
			Kind        harnesscore.EntryKind `json:"kind"`
			Pending     bool                  `json:"pending"`
			Fingerprint string                `json:"fingerprint"`
		}
		body := bytes.TrimSuffix(line, []byte("\n"))
		if err := json.Unmarshal(body, &head); err != nil || head.Seq == nil || head.RunID != runID {
			return nil, fmt.Errorf("filestore: %s is damaged at byte %d: not a journal entry of run %s", path, idx.size, runID)
		}
		// A later line for the same position is a pending entry's outcome.
		idx.entries[*head.Seq] = indexed{
			offset: idx.size, length: len(body), kind: head.Kind,
			pending: head.Pending, fingerprint: head.Fingerprint,
		}
		idx.size += int64(len(line))
	}
	s.journals[runID] = idx
	return idx, nil
}

func readEntry(path string, at indexed) (harnesscore.Entry, error) {
	f, err := os.Open(path)
	if err != nil {
		return harnesscore.Entry{}, fmt.Errorf("filestore: %w", err)
	}
	defer f.Close()
	buf := make([]byte, at.length)
	if _, err := f.ReadAt(buf, at.offset); err != nil {
		return harnesscore.Entry{}, fmt.Errorf("filestore: reading %s: %w", path, err)
	}
	var e harnesscore.Entry
	if err := json.Unmarshal(buf, &e); err != nil {
		return harnesscore.Entry{}, fmt.Errorf("filestore: %s is damaged at byte %d: %w", path, at.offset, err)
	}
	return e, nil
}

// lock takes the file lock at path, waiting (and polling ctx) while another
// process holds it. Operations hold it only briefly.
func lock(ctx context.Context, path string, exclusive bool) (func(), error) {
	wait := time.Millisecond
	for {
		unlock, err := tryLock(path, exclusive)
		if !errors.Is(err, errWouldBlock) {
			if err != nil {
				return nil, fmt.Errorf("filestore: locking %s: %w", path, err)
			}
			return unlock, nil
		}
		t := time.NewTimer(wait)
		select {
		case <-ctx.Done():
			t.Stop()
			return nil, fmt.Errorf("filestore: waiting for %s: %w", path, context.Cause(ctx))
		case <-t.C:
		}
		wait = min(2*wait, 50*time.Millisecond)
	}
}
