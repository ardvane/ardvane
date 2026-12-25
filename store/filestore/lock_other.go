//go:build !unix

package filestore

import "errors"

// errWouldBlock means the lock is held elsewhere.
var errWouldBlock = errors.New("lock is held")

// tryLock fails: without file locks two processes could corrupt a run, so
// the store refuses to work rather than run unprotected.
func tryLock(string, bool) (func(), error) {
	return nil, errors.New("file locking is not available on this platform (filestore supports Linux, macOS and other Unix systems)")
}
