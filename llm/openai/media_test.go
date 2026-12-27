package openai

import (
	"context"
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

func TestMediaInputParts(t *testing.T) {
	c, got := fake(t, 200, okBody)
	req := mediaRequest(llm.PDFPart("terms.pdf", []byte("%PDF")), llm.MediaPart(llm.Media{MIMEType: "application/pdf", Data: []byte("%PDF")}))
	if _, err := c.Chat(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	jsonEqual(t, got.body, `{"model":"m","store":false,"input":[{"role":"user","content":[
		{"type":"input_text","text":"Compare these."},
		{"type":"input_image","image_url":"data:image/png;base64,cG5nLWJ5dGVz"},
		{"type":"input_image","image_url":"https://example.com/a.jpg"},
		{"type":"input_file","filename":"terms.pdf","file_data":"data:application/pdf;base64,JVBERg=="},
		{"type":"input_file","filename":"document.pdf","file_data":"data:application/pdf;base64,JVBERg=="}]}]}`)
}

func TestPDFURLIsRefused(t *testing.T) {
	c, got := fake(t, 200, okBody)
	byURL := llm.MediaPart(llm.Media{MIMEType: "application/pdf", URL: "https://example.com/t.pdf"})
	if _, err := c.Chat(context.Background(), mediaRequest(byURL)); llm.KindOf(err) != llm.ErrInvalidRequest || got.body != nil {
		t.Errorf("err = %v, sent %s", err, got.body)
	}
}

func TestWithPDFInputOff(t *testing.T) {
	c, got := fake(t, 200, okBody, WithName("groq"), WithPDFInput(false))
	_, err := c.Chat(context.Background(), mediaRequest(llm.PDFPart("t.pdf", []byte("%PDF"))))
	if llm.KindOf(err) != llm.ErrInvalidRequest || got.body != nil {
		t.Errorf("err = %v, sent %s", err, got.body)
	}
	if _, err := c.Chat(context.Background(), mediaRequest()); err != nil {
		t.Errorf("images refused too: %v", err)
	}
}
