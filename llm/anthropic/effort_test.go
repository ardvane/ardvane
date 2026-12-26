package anthropic

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/ardvane/ardvane/llm"
)

// sentFields returns the request's max_tokens, output_config and thinking.
func sentFields(t *testing.T, body []byte) (int, string, string) {
	t.Helper()
	var w struct {
		MaxTokens    int             `json:"max_tokens"`
		OutputConfig json.RawMessage `json:"output_config"`
		Thinking     json.RawMessage `json:"thinking"`
	}
	if err := json.Unmarshal(body, &w); err != nil {
		t.Fatal(err)
	}
	return w.MaxTokens, string(w.OutputConfig), string(w.Thinking)
}

func TestEffortIsSentAsOutputConfigEffort(t *testing.T) {
	cases := []struct {
		effort    llm.Effort
		maxTokens int // set on the request; 0 = adapter default
		wantMax   int
		wantOut   string
		wantThink string
	}{
		{"", 0, DefaultMaxTokens, "", ""},
		{llm.EffortLow, 0, DefaultMaxTokens, `{"effort":"low"}`, ""},
		{llm.EffortMedium, 0, DefaultMaxTokens, `{"effort":"medium"}`, ""},
		// High and max get room to think when the request sets no cap...
		{llm.EffortHigh, 0, HighEffortMaxTokens, `{"effort":"high"}`, ""},
		{llm.EffortMax, 0, MaxEffortMaxTokens, `{"effort":"max"}`, ""},
		// ...but a cap the caller set is kept.
		{llm.EffortMax, 2000, 2000, `{"effort":"max"}`, ""},
		// Effort has no "none": thinking is turned off instead.
		{llm.EffortNone, 0, DefaultMaxTokens, "", `{"type":"disabled"}`},
	}
	for _, tc := range cases {
		t.Run(string(tc.effort), func(t *testing.T) {
			c, got, _ := fake(t, 200, textReply, nil)
			req := hello()
			req.Effort, req.MaxTokens = tc.effort, tc.maxTokens
			if _, err := c.Chat(context.Background(), req); err != nil {
				t.Fatal(err)
			}
			maxTokens, out, think := sentFields(t, got.body)
			if maxTokens != tc.wantMax || out != tc.wantOut || think != tc.wantThink {
				t.Errorf("sent max_tokens %d, output_config %s, thinking %s; want %d, %s, %s",
					maxTokens, out, think, tc.wantMax, tc.wantOut, tc.wantThink)
			}
		})
	}
}

func TestEffortAndStructuredOutputShareOutputConfig(t *testing.T) {
	c, got, _ := fake(t, 200, textReply, nil)
	req := outputRequest(`{"type":"object","properties":{"n":{"type":"integer"}}}`)
	req.Effort = llm.EffortLow
	if _, err := c.Chat(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	_, out, _ := sentFields(t, got.body)
	jsonEqual(t, []byte(out), `{"effort":"low","format":{"type":"json_schema",
	 "schema":{"type":"object","properties":{"n":{"type":"integer"}},"additionalProperties":false}}}`)
}

func TestADefaultMaxTokensAboveTheEffortFloorIsKept(t *testing.T) {
	for _, e := range []llm.Effort{llm.EffortHigh, llm.EffortMax} {
		c, got, _ := fake(t, 200, textReply, nil)
		WithDefaultMaxTokens(50000)(c)
		req := hello()
		req.Effort = e
		if _, err := c.Chat(context.Background(), req); err != nil {
			t.Fatal(err)
		}
		if maxTokens, _, _ := sentFields(t, got.body); maxTokens != 50000 {
			t.Errorf("%s: max_tokens %d, want the configured 50000", e, maxTokens)
		}
	}
}

func TestThinkingTokensAreReported(t *testing.T) {
	c, _, _ := fake(t, 200, `{"model":"m","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn",
		"usage":{"input_tokens":5,"output_tokens":505,"output_tokens_details":{"thinking_tokens":163}}}`, nil)
	resp, err := c.Chat(context.Background(), hello())
	if err != nil {
		t.Fatal(err)
	}
	if resp.Usage != (llm.Usage{InputTokens: 5, OutputTokens: 505, ThinkingTokens: 163}) {
		t.Errorf("usage %+v", resp.Usage)
	}
}

func TestStreamedThinkingTokensAreReported(t *testing.T) {
	c, _ := streaming(t, 200,
		ev("message_start", `{"type":"message_start","message":{"model":"m","content":[],"usage":{"input_tokens":5,"output_tokens":1}}}`)+
			ev("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`)+
			ev("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}`)+
			ev("content_block_stop", `{"type":"content_block_stop","index":0}`)+
			ev("message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":505,"output_tokens_details":{"thinking_tokens":163}}}`)+
			ev("message_stop", `{"type":"message_stop"}`))
	resp, err := c.Chat(context.Background(), hello())
	if err != nil {
		t.Fatal(err)
	}
	if resp.Usage != (llm.Usage{InputTokens: 5, OutputTokens: 505, ThinkingTokens: 163}) {
		t.Errorf("usage %+v", resp.Usage)
	}
}
