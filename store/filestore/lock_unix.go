//go:build unix

package filestore

import (
	"errors"
	"os"
	"syscall"
)

// errWouldBlock means the lock is held elsewhere.
var errWouldBlock = errors.New("lock is held")

// tryLock takes an flock(2) lock on path without waiting. The lock belongs
// to the open file, so two opens in one process exclude each other as two
// processes do, and the operating system releases it if the process dies.
func tryLock(path string, exclusive bool) (func(), error) {
	f, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE, 0o600)
	if err != nil {
		return nil, err
	}
	how := syscall.LOCK_SH
	if exclusive {
		how = syscall.LOCK_EX
	}
	fd := int(f.Fd())
	for {
		err = syscall.Flock(fd, how|syscall.LOCK_NB)
		if !errors.Is(err, syscall.EINTR) {
			break
		}
	}
	if err != nil {
		_ = f.Close()
		if errors.Is(err, syscall.EWOULDBLOCK) {
			return nil, errWouldBlock
		}
		return nil, err
	}
	return func() {
		_ = syscall.Flock(fd, syscall.LOCK_UN)
		_ = f.Close()
	}, nil
}
