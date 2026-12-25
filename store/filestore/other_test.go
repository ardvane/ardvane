//go:build !unix

package filestore_test

import (
	"context"
	"testing"

	"github.com/harnesscore/harnesscore"
	"github.com/harnesscore/harnesscore/store/filestore"
)

// Without file locks the store refuses to work instead of running
// unprotected.
func TestRefusesWithoutFileLocks(t *testing.T) {
	s, err := filestore.New(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	cp := harnesscore.Checkpoint{Version: 1, State: harnesscore.State{RunID: "run-1"}}
	if err := s.Save(context.Background(), cp); err == nil {
		t.Error("Save succeeded without file locks")
	}
	if _, err := s.Lock("run-1"); err == nil {
		t.Error("Lock succeeded without file locks")
	}
}
