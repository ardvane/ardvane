package main

import (
	"bytes"
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/harnesscore/harnesscore/llm/auto"
)

// TestStranger runs the example as a newcomer would, with nothing but an
// API key in the environment, against a fake OpenAI-compatible provider
// (CI has no real keys; run it live with a real key and go run).
func TestStranger(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/models") {
			_, _ = io.WriteString(w, `{"data":[{"id":"fake-chat"}]}`)
			return
		}
		_, _ = io.WriteString(w, `{"model":"fake-chat","choices":[{"message":{"role":"assistant","content":"Hello!"},"finish_reason":"stop"}],"usage":{}}`)
	}))
	defer srv.Close()
	env := map[string]string{"OPENAI_API_KEY": "test-key-not-real", "OPENAI_BASE_URL": srv.URL + "/v1"}

	var out bytes.Buffer
	if err := run(context.Background(), nil, &out, auto.WithGetenv(func(k string) string { return env[k] })); err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(out.String()) != "Hello!" {
		t.Errorf("printed %q", out.String())
	}

	// Without any provider it says what to set.
	err := run(context.Background(), nil, &out, auto.WithGetenv(func(string) string { return "" }), auto.WithBaseURL("ollama", "http://127.0.0.1:1"))
	if err == nil || !strings.Contains(err.Error(), "OPENAI_API_KEY") {
		t.Errorf("err = %v", err)
	}
}
