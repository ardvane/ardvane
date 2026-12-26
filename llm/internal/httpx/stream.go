package httpx

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"sync"
	"time"

	"github.com/ardvane/ardvane/llm"
)

// Default stream limits (see StreamLimits).
const (
	DefaultStartTimeout = 30 * time.Second
	DefaultIdleTimeout  = 60 * time.Second
)

// StreamLimits bound a streamed response, so a stalled provider is noticed
// in about a minute rather than when the whole call's deadline runs out.
// With a non-streamed reply a stalled model and one thinking for minutes
// look the same: nothing arrives until the end. A stream tells them apart.
type StreamLimits struct {
	// Start is how long the server may take to send its response headers.
	// Streaming servers send them as soon as they accept the request, so a
	// long wait means the request isn't being served. 0: no limit.
	Start time.Duration
	// Idle is the longest gap with no bytes once the first event has
	// arrived. Before the first event a model may be thinking, which can
	// legitimately take minutes, so only the caller's deadline applies
	// there. 0: no limit.
	Idle time.Duration
}

var (
	errNoStart = errors.New("httpx: no response headers in time")
	errStalled = errors.New("httpx: stream stalled")
)

// Stream sends body and reads a server-sent events response, calling
// onEvent with the data of each event, in order, until the stream ends or
// onEvent returns an error. A "[DONE]" event ends it too.
//
// A status other than 200 is returned as a Response with its (bounded)
// body, for the adapter's own error decoding, and no events. A stall or a
// late start is an *llm.Error of kind timeout; a caller cancellation
// returns the context's error unchanged.
func Stream(ctx context.Context, hc *http.Client, provider, method, url string, header http.Header, body any,
	lim StreamLimits, onEvent func(data []byte) error) (Response, error) {
	var reader io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			return Response{}, fmt.Errorf("%s: encoding request: %w", provider, err)
		}
		reader = bytes.NewReader(b)
	}
	sctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	req, err := http.NewRequestWithContext(sctx, method, url, reader)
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
	req.Header.Set("Accept", "text/event-stream")
	req.Header.Set("User-Agent", UserAgent)

	var startTimer *time.Timer
	if lim.Start > 0 {
		startTimer = time.AfterFunc(lim.Start, func() { cancel(errNoStart) })
	}
	resp, err := hc.Do(req)
	if startTimer != nil {
		startTimer.Stop()
	}
	if err != nil {
		return Response{}, streamError(ctx, sctx, provider, lim, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		data, err := io.ReadAll(io.LimitReader(resp.Body, MaxResponseBytes))
		if err != nil {
			return Response{}, streamError(ctx, sctx, provider, lim, err)
		}
		return Response{Status: resp.StatusCode, Header: resp.Header, Body: data}, nil
	}

	w := &watchdog{r: resp.Body, idle: lim.Idle, stall: func() { cancel(errStalled) }}
	defer w.stop()
	err = readEvents(bufio.NewReaderSize(w, 64<<10), func(data []byte) error {
		w.arm() // the first event starts the idle watch
		return onEvent(data)
	})
	if err != nil {
		if errors.Is(err, errTooLarge) {
			return Response{}, &llm.Error{Provider: provider, Kind: llm.ErrServer, Status: resp.StatusCode,
				Message: fmt.Sprintf("stream larger than %d bytes", MaxResponseBytes)}
		}
		var le *llm.Error
		if errors.As(err, &le) || errors.Is(err, errStop) {
			return Response{Status: resp.StatusCode, Header: resp.Header}, err
		}
		return Response{}, streamError(ctx, sctx, provider, lim, err)
	}
	return Response{Status: resp.StatusCode, Header: resp.Header}, nil
}

// errStop lets onEvent end a stream early without it counting as a
// failure of the transport.
var errStop = errors.New("httpx: stop")

// Stop is returned by onEvent to end the stream early (for example after
// the provider's final event).
func Stop() error { return errStop }

var errTooLarge = errors.New("httpx: stream too large")

func streamError(ctx, sctx context.Context, provider string, lim StreamLimits, err error) error {
	switch context.Cause(sctx) {
	case errNoStart:
		return &llm.Error{Provider: provider, Kind: llm.ErrTimeout,
			Message: fmt.Sprintf("the server didn't start answering within %s", lim.Start), Err: err}
	case errStalled:
		return &llm.Error{Provider: provider, Kind: llm.ErrTimeout,
			Message: fmt.Sprintf("the stream stalled: no data for %s", lim.Idle), Err: err}
	}
	return transportError(ctx, provider, err)
}

// readEvents parses server-sent events: "data:" lines accumulate, a blank
// line dispatches them, comments (":") and other fields are ignored.
func readEvents(r *bufio.Reader, onEvent func([]byte) error) error {
	var data []byte
	total := 0
	dispatch := func() error {
		if len(data) == 0 {
			return nil
		}
		d := data
		data = nil
		if string(bytes.TrimSpace(d)) == "[DONE]" {
			return errStop
		}
		return onEvent(d)
	}
	for {
		line, err := r.ReadBytes('\n')
		total += len(line)
		if total > MaxResponseBytes {
			return errTooLarge
		}
		line = bytes.TrimRight(line, "\r\n")
		switch {
		case len(line) == 0 && err == nil:
			if derr := dispatch(); derr != nil {
				return stopIsOK(derr)
			}
		case bytes.HasPrefix(line, []byte("data:")):
			v := bytes.TrimPrefix(line[len("data:"):], []byte(" "))
			if len(data) > 0 {
				data = append(data, '\n')
			}
			data = append(data, v...)
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				return stopIsOK(dispatch())
			}
			return err
		}
	}
}

func stopIsOK(err error) error {
	if errors.Is(err, errStop) {
		return nil
	}
	return err
}

// watchdog cancels the request when no bytes arrive for idle, once armed.
type watchdog struct {
	r     io.Reader
	idle  time.Duration
	stall func()

	mu    sync.Mutex
	timer *time.Timer
}

func (w *watchdog) arm() {
	if w.idle <= 0 {
		return
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.timer == nil {
		w.timer = time.AfterFunc(w.idle, w.stall)
	}
}

func (w *watchdog) Read(p []byte) (int, error) {
	n, err := w.r.Read(p)
	if n > 0 {
		w.mu.Lock()
		if w.timer != nil {
			w.timer.Reset(w.idle)
		}
		w.mu.Unlock()
	}
	return n, err
}

func (w *watchdog) stop() {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.timer != nil {
		w.timer.Stop()
	}
}
