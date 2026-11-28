package openaicompat_test

import (
	"context"
	"net/http"
	"testing"

	"github.com/harnesscore/harnesscore/llm"
	"github.com/harnesscore/harnesscore/llm/llmtest"
	"github.com/harnesscore/harnesscore/llm/openaicompat"
)

func FuzzChatReply(f *testing.F) {
	f.Add(200, `{"model":"m","choices":[{"finish_reason":"tool_calls","message":{"content":"hi","reasoning_content":"r","tool_calls":[{"id":"c1","type":"function","function":{"name":"get","arguments":"{\"a\":1}"}},{"id":"c1","function":{"name":"get","arguments":"{broken"}}]}}],"usage":{"prompt_tokens":5,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":9}}}`)
	f.Add(200, `{"choices":[{"message":{"tool_calls":[{"id":"","function":{"name":"","arguments":"[1]"}}]}}]}`)
	f.Add(200, `{"choices":[]}`)
	f.Add(200, `{"choices":[{"message":{"content":null},"finish_reason":"length"}]}`)
	f.Add(429, `{"error":{"code":"insufficient_quota","message":"no credit"}}`)
	f.Add(500, `<html>oops</html>`)
	req := llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}}
	f.Fuzz(func(t *testing.T, status int, body string) {
		c, err := openaicompat.New(openaicompat.DeepSeek(), "test-key-not-real", openaicompat.WithBaseURL("http://fuzz.invalid"),
			openaicompat.WithHTTPClient(&http.Client{Transport: llmtest.CannedTransport(llmtest.FuzzStatus(status), body)}))
		if err != nil {
			t.Fatal(err)
		}
		resp, err := c.Chat(context.Background(), req)
		llmtest.CheckChatResult(t, resp, err)
	})
}
