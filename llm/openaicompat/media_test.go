package openaicompat

import (
	"context"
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

func TestMediaContentParts(t *testing.T) {
	c, got, _ := fake(t, OpenAI(), testKey, 200, okBody, nil)
	req := mediaRequest(llm.PDFPart("terms.pdf", []byte("%PDF")))
	req.Messages = append(req.Messages, llm.Message{Role: llm.RoleAssistant, Parts: []llm.Part{llm.TextPart("Done.")}}, llm.UserText("Thanks."))
	if _, err := c.Chat(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	jsonEqual(t, got.body, `{"model":"m","messages":[
		{"role":"user","content":[
			{"type":"text","text":"Compare these."},
			{"type":"image_url","image_url":{"url":"data:image/png;base64,cG5nLWJ5dGVz"}},
			{"type":"image_url","image_url":{"url":"https://example.com/a.jpg"}},
			{"type":"file","file":{"filename":"terms.pdf","file_data":"data:application/pdf;base64,JVBERg=="}}]},
		{"role":"assistant","content":"Done."},
		{"role":"user","content":"Thanks."}]}`)
}

func TestPDFsAreRefusedWhereTheyCantGo(t *testing.T) {
	c, _, calls := fake(t, Groq(), testKey, 200, okBody, nil)
	if _, err := c.Chat(context.Background(), mediaRequest(llm.PDFPart("t.pdf", []byte("%PDF")))); llm.KindOf(err) != llm.ErrInvalidRequest ||
		!strings.Contains(err.Error(), "isn't known to read PDFs") || calls.Load() != 0 {
		t.Errorf("groq: err = %v, calls %d", err, calls.Load())
	}
	c2, _, calls2 := fake(t, OpenAI(), testKey, 200, okBody, nil)
	byURL := llm.MediaPart(llm.Media{MIMEType: "application/pdf", URL: "https://example.com/t.pdf"})
	if _, err := c2.Chat(context.Background(), mediaRequest(byURL)); llm.KindOf(err) != llm.ErrInvalidRequest ||
		!strings.Contains(err.Error(), "download https://example.com/t.pdf") || calls2.Load() != 0 {
		t.Errorf("pdf url: err = %v, calls %d", err, calls2.Load())
	}
	// Images go to every server.
	c3, _, calls3 := fake(t, Groq(), testKey, 200, okBody, nil)
	if _, err := c3.Chat(context.Background(), mediaRequest()); err != nil || calls3.Load() != 1 {
		t.Errorf("images on groq: %v", err)
	}
}
