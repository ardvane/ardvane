package llmtest

import (
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/harnesscore/harnesscore/llm"
)

// CannedTransport is an http.RoundTripper that answers every request with
// the given status and body, without any network. Fuzz tests use it to feed
// arbitrary provider replies through an adapter's real Chat path.
func CannedTransport(status int, body string) http.RoundTripper {
	return roundTripFunc(func(req *http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode: status,
			Header:     http.Header{"Content-Type": {"application/json"}},
			Body:       io.NopCloser(strings.NewReader(body)),
			Request:    req,
		}, nil
	})
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

// FuzzStatus maps any fuzzed int to a valid HTTP status (100-599), keeping
// valid ones as they are.
func FuzzStatus(n int) int {
	if n >= 100 && n <= 599 {
		return n
	}
	if n < 0 {
		n = -n
	}
	if n < 0 { // math.MinInt
		n = 0
	}
	return 100 + n%500
}

// CheckChatResult fails t unless (resp, err) is something the engine can
// rely on: an error is an *llm.Error with a kind, and a reply is an
// assistant message whose parts are valid and whose tool call IDs are
// unique. A reply with no parts is allowed (an empty answer).
func CheckChatResult(t *testing.T, resp llm.Response, err error) {
	t.Helper()
	if err != nil {
		var le *llm.Error
		if !errors.As(err, &le) || le.Kind == "" {
			t.Fatalf("error is not a typed *llm.Error: %T %v", err, err)
		}
		return
	}
	if resp.Message.Role != llm.RoleAssistant {
		t.Fatalf("reply role = %q", resp.Message.Role)
	}
	ids := make(map[string]bool)
	for i, p := range resp.Message.Parts {
		if err := p.Validate(); err != nil {
			t.Fatalf("reply part %d is invalid: %v (%+v)", i, err, p)
		}
		if p.Type == llm.PartToolCall {
			if ids[p.ToolCall.ID] {
				t.Fatalf("duplicate tool call id %q", p.ToolCall.ID)
			}
			ids[p.ToolCall.ID] = true
		}
	}
	switch resp.StopReason {
	case llm.StopEndTurn, llm.StopToolUse, llm.StopMaxTokens, llm.StopRefusal, llm.StopOther:
	default:
		t.Fatalf("unknown stop reason %q", resp.StopReason)
	}
	u := resp.Usage
	if u.InputTokens < 0 || u.OutputTokens < 0 || u.CacheReadTokens < 0 || u.CacheWriteTokens < 0 || u.ThinkingTokens < 0 {
		t.Fatalf("negative usage %+v", u)
	}
}
