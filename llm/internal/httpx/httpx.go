// Package httpx is the HTTP plumbing shared by the provider adapters: one
// JSON request, a bounded response, and transport failures turned into
// *llm.Error. It never retries; retry policy belongs to the caller.
package httpx

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strconv"
	"time"

	"github.com/harnesscore/harnesscore/llm"
)

// MaxResponseBytes caps how much of a provider response is read.
const MaxResponseBytes = 32 << 20

// UserAgent identifies harnesscore to providers without identifying the user.
const UserAgent = "harnesscore"

// Response is a provider's HTTP response.
type Response struct {
	Status int
	Header http.Header
	Body   []byte
}

// Do sends body (marshalled as JSON when non-nil) and returns the response,
// whatever its status. Failures before a complete response become *llm.Error
// with kind network or timeout; a caller cancellation returns the context's
// error unchanged.
//
// Callers put credentials in header, never in the URL, so they can't leak
// through error messages or logs that include the URL.
func Do(ctx context.Context, hc *http.Client, provider, method, url string, header http.Header, body any) (Response, error) {
	var reader io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			return Response{}, fmt.Errorf("%s: encoding request: %w", provider, err)
		}
		reader = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, url, reader)
	if err != nil {
		return Response{}, fmt.Errorf("%s: building request: %w", provider, err)
	}
	for k, vs := range header {
		for _, v := range vs {
			req.Header.Add(k, v)
		}
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	req.Header.Set("Accept", "application/json")
	req.Header.Set("User-Agent", UserAgent)

	resp, err := hc.Do(req)
	if err != nil {
		return Response{}, transportError(ctx, provider, err)
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, MaxResponseBytes+1))
	if err != nil {
		return Response{}, transportError(ctx, provider, err)
	}
	if len(data) > MaxResponseBytes {
		return Response{}, &llm.Error{Provider: provider, Kind: llm.ErrServer, Status: resp.StatusCode,
			Message: fmt.Sprintf("response larger than %d bytes", MaxResponseBytes)}
	}
	return Response{Status: resp.StatusCode, Header: resp.Header, Body: data}, nil
}

func transportError(ctx context.Context, provider string, err error) error {
	if ctxErr := ctx.Err(); ctxErr != nil {
		if errors.Is(ctxErr, context.DeadlineExceeded) {
			return &llm.Error{Provider: provider, Kind: llm.ErrTimeout, Message: "no response before the deadline", Err: ctxErr}
		}
		return ctxErr
	}
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return &llm.Error{Provider: provider, Kind: llm.ErrTimeout, Message: "request timed out", Err: err}
	}
	return &llm.Error{Provider: provider, Kind: llm.ErrNetwork, Err: err}
}

// KindForStatus is the default classification of an HTTP error status.
// Adapters refine it with the provider's own error codes.
func KindForStatus(status int) llm.ErrorKind {
	switch {
	case status == http.StatusUnauthorized, status == http.StatusForbidden:
		return llm.ErrAuth
	case status == http.StatusPaymentRequired:
		return llm.ErrQuota
	case status == http.StatusNotFound:
		return llm.ErrModelNotFound
	case status == http.StatusRequestTimeout, status == http.StatusGatewayTimeout:
		return llm.ErrTimeout
	case status == http.StatusTooManyRequests:
		return llm.ErrRateLimit
	case status == http.StatusServiceUnavailable, status == 529:
		return llm.ErrOverloaded
	case status >= 500:
		return llm.ErrServer
	default:
		return llm.ErrInvalidRequest
	}
}

// RetryAfter parses a Retry-After header (seconds or an HTTP date). It
// returns 0 when absent or unparsable.
func RetryAfter(h http.Header, now time.Time) time.Duration {
	v := h.Get("Retry-After")
	if v == "" {
		return 0
	}
	if secs, err := strconv.ParseFloat(v, 64); err == nil && secs > 0 {
		return time.Duration(secs * float64(time.Second))
	}
	if t, err := http.ParseTime(v); err == nil && t.After(now) {
		return t.Sub(now)
	}
	return 0
}

// NewCallID returns prefix followed by 16 random hex characters. Adapters use
// it when a provider sends a tool call without an ID: IDs must be unique across
// the whole conversation, not just one reply.
func NewCallID(prefix string) string {
	b := make([]byte, 8)
	_, _ = rand.Read(b) // never fails (crypto/rand panics instead)
	return prefix + hex.EncodeToString(b)
}

// ToolCall turns a tool call from a provider reply into one the harness can
// rely on, whatever the provider sent:
//   - a missing or repeated id gets a fresh one (prefix + random), so ids
//     stay unique; seen collects the ids of the reply so far;
//   - arguments that are not a JSON object become {} with the original text
//     in RawArguments, so the call is answered with an error the model can
//     act on instead of being run;
//   - a call without a name can't be answered at all, so the reply is
//     rejected as an ErrServer error (retryable: it is a provider glitch).
func ToolCall(provider, prefix, id, name string, args []byte, seen map[string]bool) (llm.ToolCall, error) {
	if name == "" {
		return llm.ToolCall{}, &llm.Error{Provider: provider, Kind: llm.ErrServer, Status: http.StatusOK,
			Message: "malformed response: tool call without a name"}
	}
	if id == "" || seen[id] {
		id = NewCallID(prefix)
	}
	seen[id] = true
	tc := llm.ToolCall{ID: id, Name: name, Arguments: json.RawMessage(`{}`)}
	trimmed := bytes.TrimSpace(args)
	if len(trimmed) == 0 || string(trimmed) == "null" {
		return tc, nil
	}
	var obj map[string]json.RawMessage
	var buf bytes.Buffer
	if json.Unmarshal(trimmed, &obj) == nil && obj != nil && json.Compact(&buf, trimmed) == nil {
		tc.Arguments = buf.Bytes()
		return tc, nil
	}
	tc.RawArguments = string(args)
	return tc, nil
}

// Snippet returns at most n bytes of body as text, for error messages when a
// provider's error body can't be parsed.
func Snippet(body []byte, n int) string {
	if len(body) > n {
		return string(body[:n]) + "…"
	}
	return string(body)
}
