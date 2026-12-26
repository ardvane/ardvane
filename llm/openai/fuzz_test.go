package openai_test

import (
	"context"
	"net/http"
	"testing"

	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/llm/llmtest"
	"github.com/ardvane/ardvane/llm/openai"
)

func FuzzChatReply(f *testing.F) {
	f.Add(200, `{"model":"m","status":"completed","output":[{"type":"reasoning","id":"r","content":[{"type":"reasoning_text","text":"t"}],"summary":[]},{"type":"message","content":[{"type":"output_text","text":"hi"},{"type":"refusal","refusal":"no"}]},{"type":"function_call","call_id":"c1","name":"get","arguments":"{\"a\":1}"},{"type":"function_call","call_id":"c1","name":"get","arguments":"{broken"}],"usage":{"input_tokens":5,"output_tokens":2,"input_tokens_details":{"cached_tokens":9}}}`)
	f.Add(200, `{"status":"completed","output":[{"type":"function_call","call_id":"","name":"","arguments":"[1]"}]}`)
	f.Add(200, `{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[]}`)
	f.Add(200, `{"status":"failed","error":{"message":"x"}}`)
	f.Add(200, `{"status":"completed","output":[{"type":"reasoning","summary":[{"text":"s"}],"encrypted_content":"e"}]}`)
	f.Add(429, `{"error":{"code":"insufficient_quota","message":"no credit"}}`)
	f.Add(500, `<html>oops</html>`)
	req := llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}}
	f.Fuzz(func(t *testing.T, status int, body string) {
		c, err := openai.New("test-key-not-real", openai.WithBaseURL("http://fuzz.invalid"),
			openai.WithHTTPClient(&http.Client{Transport: llmtest.CannedTransport(llmtest.FuzzStatus(status), body)}))
		if err != nil {
			t.Fatal(err)
		}
		resp, err := c.Chat(context.Background(), req)
		llmtest.CheckChatResult(t, resp, err)
	})
}
