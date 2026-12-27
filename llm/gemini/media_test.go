package gemini

import (
	"context"
	"encoding/json"
	"strings"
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

func TestMediaInline(t *testing.T) {
	c, got, _ := fake(t, 200, okBody)
	req := mediaRequest()
	req.Messages[0].Parts = req.Messages[0].Parts[:2]
	req.Messages[0].Parts = append(req.Messages[0].Parts, llm.PDFPart("terms.pdf", []byte("%PDF")))
	if _, err := c.Chat(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	var w struct {
		Contents []struct {
			Parts json.RawMessage `json:"parts"`
		} `json:"contents"`
	}
	if err := json.Unmarshal(got.body, &w); err != nil {
		t.Fatal(err)
	}
	jsonEqual(t, w.Contents[0].Parts, `[
		{"text":"Compare these."},
		{"inlineData":{"mimeType":"image/png","data":"cG5nLWJ5dGVz"}},
		{"inlineData":{"mimeType":"application/pdf","data":"JVBERg=="}}]`)
}

// Gemini only takes files uploaded to Google by reference, so a web URL is
// refused before anything is sent.
func TestMediaURLIsRefused(t *testing.T) {
	c, got, calls := fake(t, 200, okBody)
	_, err := c.Chat(context.Background(), mediaRequest())
	if llm.KindOf(err) != llm.ErrInvalidRequest || !strings.Contains(err.Error(), "download https://example.com/a.jpg") || calls.Load() != 0 {
		t.Errorf("err = %v, calls %d, body %s", err, calls.Load(), got.body)
	}
}
