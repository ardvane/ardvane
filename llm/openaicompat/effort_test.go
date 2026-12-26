package openaicompat

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/ardvane/ardvane/llm"
)

func TestEffortIsSentAsReasoningEffort(t *testing.T) {
	for _, e := range append([]llm.Effort{""}, llm.Efforts()...) {
		c, got, _ := fake(t, OpenAI(), testKey, 200, okBody, nil)
		req := hello()
		req.Effort = e
		if _, err := c.Chat(context.Background(), req); err != nil {
			t.Fatal(err)
		}
		var w map[string]any
		if err := json.Unmarshal(got.body, &w); err != nil {
			t.Fatal(err)
		}
		sent, ok := w["reasoning_effort"]
		if e == "" && ok || e != "" && sent != string(e) {
			t.Errorf("effort %q: sent reasoning_effort %v (present %v)", e, sent, ok)
		}
	}
}

// Groq returns reasoning in "reasoning", not "reasoning_content".
func TestReasoningFieldIsRead(t *testing.T) {
	c, _, _ := fake(t, Preset{Name: "groq", BaseURL: "x"}, testKey, 200,
		`{"model":"m","choices":[{"message":{"role":"assistant","content":"391","reasoning":"Compute 17*23=391."},"finish_reason":"stop"}],
		  "usage":{"prompt_tokens":83,"completion_tokens":19,"completion_tokens_details":{"reasoning_tokens":9}}}`, nil)
	resp, err := c.Chat(context.Background(), hello())
	if err != nil {
		t.Fatal(err)
	}
	want := []llm.Part{llm.ThinkingPart(llm.Thinking{Text: "Compute 17*23=391."}), llm.TextPart("391")}
	if len(resp.Message.Parts) != 2 || resp.Message.Parts[0].Thinking == nil ||
		*resp.Message.Parts[0].Thinking != *want[0].Thinking || resp.Message.Parts[1].Text != "391" {
		t.Errorf("parts %+v", resp.Message.Parts)
	}
	if resp.Usage.ThinkingTokens != 9 {
		t.Errorf("usage %+v", resp.Usage)
	}
}

func TestStreamedReasoningFieldIsRead(t *testing.T) {
	c, _ := streaming(t, Preset{Name: "groq", BaseURL: "x"}, 200,
		`{"model":"m","choices":[{"index":0,"delta":{"role":"assistant","reasoning":"Compute "}}]}`,
		`{"choices":[{"index":0,"delta":{"reasoning":"17*23."}}]}`,
		`{"choices":[{"index":0,"delta":{"content":"391"},"finish_reason":"stop"}]}`,
	)
	resp, err := c.Chat(context.Background(), hello())
	if err != nil {
		t.Fatal(err)
	}
	if p := resp.Message.Parts; len(p) != 2 || p[0].Thinking == nil || p[0].Thinking.Text != "Compute 17*23." || resp.Message.Text() != "391" {
		t.Errorf("parts %+v", resp.Message.Parts)
	}
}
