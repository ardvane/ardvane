package llm

import (
	"errors"
	"fmt"
	"time"
)

// ErrorKind classifies a provider failure so callers can decide whether to
// retry, fall back to another model, or stop.
type ErrorKind string

const (
	ErrAuth           ErrorKind = "auth"            // bad or missing key, no permission
	ErrQuota          ErrorKind = "quota"           // billing/credit or quota exhausted; retrying won't help soon
	ErrRateLimit      ErrorKind = "rate_limit"      // 429; see RetryAfter
	ErrOverloaded     ErrorKind = "overloaded"      // provider temporarily over capacity
	ErrInvalidRequest ErrorKind = "invalid_request" // the request itself is wrong; retrying won't help
	ErrContextLength  ErrorKind = "context_length"  // input too long for the model
	ErrModelNotFound  ErrorKind = "model_not_found" // unknown, retired or not available to this account
	ErrTimeout        ErrorKind = "timeout"         // no (complete) answer in time
	ErrServer         ErrorKind = "server"          // 5xx or malformed provider response
	ErrNetwork        ErrorKind = "network"         // connection failed before a response
)

// Error is returned by adapters for every provider failure.
type Error struct {
	Provider string
	Kind     ErrorKind
	// Status is the HTTP status, or 0 if there was no response.
	Status int
	// Message is the provider's explanation. It never contains the API key.
	Message string
	// RetryAfter is the provider's requested wait, if it sent one.
	RetryAfter time.Duration
	// Err is the underlying cause, if any.
	Err error
}

func (e *Error) Error() string {
	s := fmt.Sprintf("%s: %s", e.Provider, e.Kind)
	if e.Status != 0 {
		s += fmt.Sprintf(" (HTTP %d)", e.Status)
	}
	if e.Message != "" {
		s += ": " + e.Message
	}
	if e.Err != nil && e.Message == "" {
		s += ": " + e.Err.Error()
	}
	return s
}

func (e *Error) Unwrap() error { return e.Err }

// Retryable reports whether the same request may succeed if sent again later.
func (e *Error) Retryable() bool {
	switch e.Kind {
	case ErrRateLimit, ErrOverloaded, ErrTimeout, ErrServer, ErrNetwork:
		return true
	}
	return false
}

// KindOf returns the ErrorKind of err, or "" if err is not (and doesn't wrap)
// an *Error.
func KindOf(err error) ErrorKind {
	var e *Error
	if errors.As(err, &e) {
		return e.Kind
	}
	return ""
}

// IsRetryable reports whether err is an *Error that may succeed on retry.
// Unknown errors are not retryable (fail closed: no blind retries of calls
// that may have had effects).
func IsRetryable(err error) bool {
	var e *Error
	return errors.As(err, &e) && e.Retryable()
}
