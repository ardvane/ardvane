package anthropic

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/ardvane/ardvane/llm"
)

func mediaRequest(extra ...llm.Part) llm.Request {
	parts := append([]llm.Part{
		llm.TextPart("Compare these."),
		llm.ImagePart("image/png", []byte("png-bytes")),
		llm.MediaPart(llm.Media{MIMEType: "image/jpeg", URL: "https://example.com/a.jpg"}),
	}, extra...)
	return llm.Request{Model: "m", Messages: []llm.Message{{Role: llm.RoleUser, Parts: parts}}}
}

func TestMediaBlocks(t *testing.T) {
	c, got, _ := fake(t, 200, `{"model":"m","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{}}`, nil)
	req := mediaRequest(llm.PDFPart("terms.pdf", []byte("%PDF")), llm.MediaPart(llm.Media{MIMEType: "application/pdf", URL: "https://example.com/t.pdf"}))
	if _, err := c.Chat(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	var w struct {
		Messages []struct {
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(got.body, &w); err != nil {
		t.Fatal(err)
	}
	jsonEqual(t, w.Messages[0].Content, `[
		{"type":"text","text":"Compare these."},
		{"type":"image","source":{"type":"base64","media_type":"image/png","data":"cG5nLWJ5dGVz"}},
		{"type":"image","source":{"type":"url","url":"https://example.com/a.jpg"}},
		{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"JVBERg=="}},
		{"type":"document","source":{"type":"url","url":"https://example.com/t.pdf"}}]`)
}
