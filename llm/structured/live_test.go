//go:build live

package structured

import (
	"context"
	"testing"
	"time"

	"github.com/ardvane/ardvane/internal/livetest"
	"github.com/ardvane/ardvane/llm"
)

type ticket struct {
	OrderID  int      `json:"order_id"`
	Item     string   `json:"item"`
	Amount   float64  `json:"amount_eur"`
	Wants    string   `json:"wants" jsonschema:"one of refund, replacement, information"`
	Problems []string `json:"problems"`
}

// TestLiveStructured extracts a typed ticket from a made-up email in both
// modes on a real model:
//
//	ARDVANE_LIVE_PROVIDER=gemini go test -tags=live -v -run TestLiveStructured ./llm/structured/
func TestLiveStructured(t *testing.T) {
	client, model, provider := livetest.Model(t)
	email := "Hi, my order 4417 (a ceramic kettle, EUR 39) arrived with a cracked lid and the handle is loose. I'd like my money back please. - Dana"
	for _, mode := range []Mode{Portable, Auto} {
		t.Run(string(mode), func(t *testing.T) {
			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
			defer cancel()
			req := llm.Request{Model: model, System: "You turn support emails into tickets.", Messages: []llm.Message{llm.UserText(email)}, MaxTokens: 1024}
			got, res, err := Generate[ticket](ctx, client, req, WithMode(mode), WithName("ticket"))
			if err != nil {
				t.Fatalf("%s/%s: %v (%+v)", provider, model, err, res)
			}
			t.Logf("%s/%s %s: native=%v fell_back=%v attempts=%d tokens=%d: %+v", provider, model, mode, res.Native, res.FellBack, res.Attempts,
				res.Usage.InputTokens+res.Usage.OutputTokens, got)
			if got.OrderID != 4417 || got.Amount != 39 || got.Wants != "refund" || len(got.Problems) < 2 {
				t.Errorf("wrong extraction: %+v", got)
			}
		})
	}
}
