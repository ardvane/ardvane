//go:build live

package auto_test

import (
	"context"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/harnesscore/harnesscore/llm/auto"
)

// TestLiveFromEnvOnOllama detects the local Ollama with an empty
// environment (so no real cloud key on this machine can be picked up),
// chooses a local model and probes it.
//
//	go test -tags=live -v -run TestLiveFromEnvOnOllama ./llm/auto/
func TestLiveFromEnvOnOllama(t *testing.T) {
	if resp, err := http.Get("http://localhost:11434/api/tags"); err != nil {
		t.Skip("Ollama is not running")
	} else {
		resp.Body.Close()
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	start := time.Now()
	c, err := auto.FromEnv(ctx, env(nil))
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("picked %s / %s in %s", c.Provider, c.Model, time.Since(start).Round(time.Millisecond))
	if c.Provider != "ollama" || strings.Contains(c.Model, "cloud") {
		t.Errorf("picked %s / %s", c.Provider, c.Model)
	}
}
