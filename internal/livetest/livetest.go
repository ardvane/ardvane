// Package livetest picks the model for live tests (go test -tags=live), so
// every live test can run on any provider:
//
//	go test -tags=live ./...                                  # local Ollama (default)
//	HARNESSCORE_LIVE_PROVIDER=gemini go test -tags=live ./... # a cloud provider
//
// The provider's key comes from the environment as usual (see llm/auto);
// HARNESSCORE_MODEL picks a model. Live tests run locally only, never in CI.
package livetest

import (
	"context"
	"os"
	"testing"
	"time"

	"github.com/harnesscore/harnesscore"
	"github.com/harnesscore/harnesscore/llm"
	"github.com/harnesscore/harnesscore/llm/auto"
)

// Model returns a client and a working model for the live provider. It
// skips the test when the default (Ollama) isn't running, and fails it when
// a provider that was asked for explicitly can't be used.
func Model(t testing.TB) (client llm.Client, model, provider string) {
	t.Helper()
	provider = os.Getenv("HARNESSCORE_LIVE_PROVIDER")
	explicit := provider != ""
	if !explicit {
		provider = "ollama"
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	c, err := auto.FromEnv(ctx, auto.WithProvider(provider), auto.WithGetenv(os.Getenv))
	if err != nil {
		if explicit {
			t.Fatalf("live provider %s: %v", provider, err)
		}
		t.Skipf("live provider %s unavailable: %v", provider, err)
	}
	t.Logf("live model: %s / %s", c.Provider, c.Model)
	return c.Client, c.Model, c.Provider
}

// Options caps what a live run may spend, so a test that goes wrong stops
// instead of burning quota or money.
func Options() []harnesscore.Option {
	return []harnesscore.Option{
		harnesscore.WithBudget(harnesscore.Budget{Tokens: 300_000, WallTime: 10 * time.Minute, ToolCalls: 100}),
		harnesscore.WithModelTimeout(2 * time.Minute),
	}
}
