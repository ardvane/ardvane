package gemini

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/ardvane/ardvane/llm"
)

func TestEffortIsSentAsThinkingConfig(t *testing.T) {
	cases := []struct {
		model  string
		effort llm.Effort
		want   string // generationConfig.thinkingConfig; "" = absent
	}{
		{"gemini-3.1-flash-lite", "", ""},
		// Gemini 3 and later take a level...
		{"gemini-3.1-flash-lite", llm.EffortNone, `{"thinkingLevel":"minimal"}`},
		{"gemini-3.1-flash-lite", llm.EffortLow, `{"thinkingLevel":"low"}`},
		{"gemini-3.1-flash-lite", llm.EffortMedium, `{"thinkingLevel":"medium"}`},
		{"gemini-4-neon", llm.EffortHigh, `{"thinkingLevel":"high"}`},
		{"models/gemini-4-neon", llm.EffortMax, `{"thinkingLevel":"xhigh"}`},
		// ...Gemini 2.5 a token budget, where 0 turns thinking off.
		{"gemini-2.5-flash-lite", llm.EffortNone, `{"thinkingBudget":0}`},
		{"gemini-2.5-flash", llm.EffortLow, `{"thinkingBudget":1024}`},
		{"gemini-2.5-flash", llm.EffortMedium, `{"thinkingBudget":8192}`},
		{"models/gemini-2.5-pro", llm.EffortHigh, `{"thinkingBudget":16384}`},
		{"gemini-2.5-flash", llm.EffortMax, `{"thinkingBudget":24576}`},
	}
	for _, tc := range cases {
		t.Run(tc.model+"/"+string(tc.effort), func(t *testing.T) {
			c, got, _ := fake(t, 200, okBody)
			req := simpleRequest()
			req.Model, req.Effort = tc.model, tc.effort
			if _, err := c.Chat(context.Background(), req); err != nil {
				t.Fatal(err)
			}
			var w struct {
				GenerationConfig *struct {
					ThinkingConfig json.RawMessage `json:"thinkingConfig"`
				} `json:"generationConfig"`
			}
			if err := json.Unmarshal(got.body, &w); err != nil {
				t.Fatal(err)
			}
			sent := ""
			if w.GenerationConfig != nil {
				sent = string(w.GenerationConfig.ThinkingConfig)
			}
			if sent != tc.want {
				t.Errorf("thinkingConfig %s, want %s", sent, tc.want)
			}
		})
	}
}

// Effort keeps the other generation settings.
func TestEffortKeepsMaxOutputTokens(t *testing.T) {
	c, got, _ := fake(t, 200, okBody)
	req := simpleRequest()
	req.Effort, req.MaxTokens = llm.EffortLow, 300
	if _, err := c.Chat(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	var w struct {
		GenerationConfig json.RawMessage `json:"generationConfig"`
	}
	json.Unmarshal(got.body, &w)
	jsonEqual(t, w.GenerationConfig, `{"maxOutputTokens":300,"thinkingConfig":{"thinkingLevel":"low"}}`)
}
