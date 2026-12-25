package cli

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/harnesscore/harnesscore"
	"github.com/harnesscore/harnesscore/store/filestore"
)

// meta is a session's session.json: what the CLI needs to list and resume
// it. The run's own state is in its checkpoint.
type meta struct {
	ID        string    `json:"id"`
	Title     string    `json:"title"`
	Provider  string    `json:"provider"`
	Model     string    `json:"model"`
	Parent    string    `json:"parent,omitempty"` // the session this one follows up
	CreatedAt time.Time `json:"created_at"`
}

const metaFile = "session.json"

// newSessionID returns a readable ID such as 20261225-153045-a1b2c3 (local
// time, like the listing). It doubles as the run ID.
func newSessionID(now time.Time) string {
	var b [3]byte
	_, _ = rand.Read(b[:]) // crypto/rand.Read never fails (Go 1.24+)
	return now.Local().Format("20060102-150405") + "-" + hex.EncodeToString(b[:])
}

// title shortens a task to one line for listings.
func title(task string) string {
	t := strings.Join(strings.Fields(task), " ")
	if r := []rune(t); len(r) > 60 {
		t = string(r[:57]) + "..."
	}
	return t
}

func writeMeta(sessionDir string, m meta) error {
	data, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(sessionDir, metaFile+".tmp-*")
	if err != nil {
		return err
	}
	if _, err := tmp.Write(append(data, '\n')); err != nil {
		tmp.Close()
		os.Remove(tmp.Name())
		return err
	}
	if err := tmp.Close(); err != nil {
		os.Remove(tmp.Name())
		return err
	}
	return os.Rename(tmp.Name(), filepath.Join(sessionDir, metaFile))
}

func readMeta(sessionDir string) (meta, error) {
	data, err := os.ReadFile(filepath.Join(sessionDir, metaFile))
	if err != nil {
		return meta{}, err
	}
	var m meta
	if err := json.Unmarshal(data, &m); err != nil {
		return meta{}, fmt.Errorf("%s is damaged: %w", filepath.Join(sessionDir, metaFile), err)
	}
	return m, nil
}

// session is one listed session.
type session struct {
	meta
	State harnesscore.State
}

// listSessions returns the project's sessions, most recently updated first.
// Sessions without a checkpoint yet (a run that never started) are left out.
func listSessions(ctx context.Context, sessionsDir string, store *filestore.Store) ([]session, error) {
	entries, err := os.ReadDir(sessionsDir)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var out []session
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		m, err := readMeta(filepath.Join(sessionsDir, e.Name()))
		if err != nil {
			continue
		}
		cp, err := store.Load(ctx, e.Name())
		if err != nil {
			continue
		}
		out = append(out, session{meta: m, State: cp.State})
	}
	slices.SortFunc(out, func(a, b session) int { return b.State.UpdatedAt.Compare(a.State.UpdatedAt) })
	return out, nil
}
