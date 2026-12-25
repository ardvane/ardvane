//go:build unix

package filestore_test

import (
	"os"
	"syscall"
	"testing"
)

// flock takes an exclusive lock on f, as another process would.
func flock(t *testing.T, f *os.File) func() {
	t.Helper()
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		t.Fatal(err)
	}
	return func() { _ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN) }
}
