package anthropic_test

import (
	"context"
	"net/http"
	"testing"

	"github.com/harnesscore/harnesscore/llm"
	"github.com/harnesscore/harnesscore/llm/anthropic"
	"github.com/harnesscore/harnesscore/llm/llmtest"
)

// Any reply the provider (or something pretending to be it) sends must
// come out as a typed error or a valid message, never a panic.
func FuzzChatReply(f *testing.F) {
	f.Add(200, `{"model":"m","stop_reason":"tool_use","content":[{"type":"thinking","thinking":"","signature":"s"},{"type":"text","text":"hi"},{"type":"tool_use","id":"t1","name":"get","input":{"a":1}}],"usage":{"input_tokens":3,"output_tokens":2}}`)
	f.Add(200, `{"content":[{"type":"tool_use","id":"","name":"","input":null},{"type":"redacted_thinking","data":"x"}]}`)
	f.Add(200, `{"content":[{"type":"tool_use","id":"a","name":"x","input":[1]},{"type":"tool_use","id":"a","name":"x"}]}`)
	f.Add(429, `{"type":"error","error":{"type":"rate_limit_error","message":"slow down","details":{"error_code":"enforced_spend_limit_reached"}}}`)
	f.Add(529, `{"type":"error","error":{"type":"overloaded_error"}}`)
	f.Add(200, `not json`)
	f.Add(400, ``)
	req := llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}}
	f.Fuzz(func(t *testing.T, status int, body string) {
		c, err := anthropic.New("test-key-not-real", anthropic.WithBaseURL("http://fuzz.invalid"),
			anthropic.WithHTTPClient(&http.Client{Transport: llmtest.CannedTransport(llmtest.FuzzStatus(status), body)}))
		if err != nil {
			t.Fatal(err)
		}
		resp, err := c.Chat(context.Background(), req)
		llmtest.CheckChatResult(t, resp, err)
	})
}
