package llmtest_test

import (
	"io"
	"math"
	"net/http"
	"testing"

	"github.com/harnesscore/harnesscore/llm"
	"github.com/harnesscore/harnesscore/llm/llmtest"
)

func TestFuzzStatus(t *testing.T) {
	for in, want := range map[int]int{200: 200, 599: 599, 100: 100, 0: 100, 600: 200, -5: 105, math.MinInt: llmtest.FuzzStatus(math.MinInt)} {
		got := llmtest.FuzzStatus(in)
		if got != want || got < 100 || got > 599 {
			t.Errorf("FuzzStatus(%d) = %d, want %d", in, got, want)
		}
	}
}

func TestCannedTransport(t *testing.T) {
	c := &http.Client{Transport: llmtest.CannedTransport(418, `{"x":1}`)}
	resp, err := c.Get("http://canned.invalid/")
	if err != nil {
		t.Fatal(err)
	}
	b, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != 418 || string(b) != `{"x":1}` {
		t.Errorf("got %d %s", resp.StatusCode, b)
	}
}

func TestCheckChatResultAcceptsGoodResults(t *testing.T) {
	llmtest.CheckChatResult(t, llm.Response{}, &llm.Error{Kind: llm.ErrServer})
	llmtest.CheckChatResult(t, llm.Response{
		Message: llm.Message{Role: llm.RoleAssistant, Parts: []llm.Part{
			llm.TextPart("x"), llm.ToolCallPart(llm.ToolCall{ID: "a", Name: "n"}), llm.ToolCallPart(llm.ToolCall{ID: "b", Name: "n"}),
		}},
		StopReason: llm.StopToolUse,
	}, nil)
}
