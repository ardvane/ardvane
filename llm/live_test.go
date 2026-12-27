//go:build live

// Live tests call real provider APIs. They never run in CI. Run them locally:
//
//	GEMINI_API_KEY=... go test -tags=live -v -run Live ./llm/
//
// Each provider runs only if its key is set (Ollama: if it's running).
// ARDVANE_LIVE_STREAM=1 runs the same checks with streaming on, and
// ARDVANE_LIVE_EFFORTS=low,high picks the levels TestLiveEffort tries.
// Prompts are synthetic, so free-tier keys are fine. Pick a model with
// ARDVANE_<PROVIDER>_MODEL, otherwise one is chosen from the provider's
// list and probed first.
package llm_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"net/http"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/llm/anthropic"
	"github.com/ardvane/ardvane/llm/gemini"
	"github.com/ardvane/ardvane/llm/openai"
	"github.com/ardvane/ardvane/llm/openaicompat"
)

type liveProvider struct {
	name     string
	modelEnv string
	prefs    []string
	// newClient returns nil when the provider isn't available.
	newClient func(key string) (llm.Client, error)
	keyEnvs   []string
	// bad returns a client with an invalid key, or nil to skip the auth check.
	bad func() (llm.Client, error)
}

func providers() []liveProvider {
	return []liveProvider{
		{
			name: "gemini", modelEnv: "ARDVANE_GEMINI_MODEL", keyEnvs: []string{"GEMINI_API_KEY", "GOOGLE_API_KEY"},
			prefs:     []string{"gemini-flash-lite-latest", "flash-lite", "flash"},
			newClient: func(k string) (llm.Client, error) { return gemini.New(k, gemini.WithStreaming(streamOn())) },
			bad: func() (llm.Client, error) {
				return gemini.New("invalid-key-for-test", gemini.WithStreaming(streamOn()))
			},
		},
		{
			name: "anthropic", modelEnv: "ARDVANE_ANTHROPIC_MODEL", keyEnvs: []string{"ANTHROPIC_API_KEY"},
			prefs:     []string{"haiku", "sonnet"},
			newClient: func(k string) (llm.Client, error) { return anthropic.New(k, anthropic.WithStreaming(streamOn())) },
			bad: func() (llm.Client, error) {
				return anthropic.New("invalid-key-for-test", anthropic.WithStreaming(streamOn()))
			},
		},
		{
			name: "openai", modelEnv: "ARDVANE_OPENAI_MODEL", keyEnvs: []string{"OPENAI_API_KEY"},
			prefs:     []string{"mini"},
			newClient: func(k string) (llm.Client, error) { return openai.New(k, openai.WithStreaming(streamOn())) },
			bad: func() (llm.Client, error) {
				return openai.New("invalid-key-for-test", openai.WithStreaming(streamOn()))
			},
		},
		{
			name: "openai-chat", modelEnv: "ARDVANE_OPENAI_MODEL", keyEnvs: []string{"OPENAI_API_KEY"},
			prefs:     []string{"mini"},
			newClient: func(k string) (llm.Client, error) { return openaicompat.New(openaicompat.OpenAI(), k, compatStream()) },
			bad: func() (llm.Client, error) {
				return openaicompat.New(openaicompat.OpenAI(), "invalid-key-for-test", compatStream())
			},
		},
		{
			name: "deepseek", modelEnv: "ARDVANE_DEEPSEEK_MODEL", keyEnvs: []string{"DEEPSEEK_API_KEY"},
			prefs: []string{"deepseek-flash", "flash", "deepseek-chat"},
			newClient: func(k string) (llm.Client, error) {
				return openaicompat.New(openaicompat.DeepSeek(), k, compatStream())
			},
			bad: func() (llm.Client, error) {
				return openaicompat.New(openaicompat.DeepSeek(), "invalid-key-for-test", compatStream())
			},
		},
		{
			name: "qwen", modelEnv: "ARDVANE_QWEN_MODEL", keyEnvs: []string{"DASHSCOPE_API_KEY"},
			prefs:     []string{"qwen-plus", "qwen-flash", "qwen"},
			newClient: func(k string) (llm.Client, error) { return openaicompat.New(openaicompat.Qwen(), k, compatStream()) },
			bad: func() (llm.Client, error) {
				return openaicompat.New(openaicompat.Qwen(), "invalid-key-for-test", compatStream())
			},
		},
		{
			name: "groq", modelEnv: "ARDVANE_GROQ_MODEL", keyEnvs: []string{"GROQ_API_KEY"},
			prefs:     []string{"gpt-oss-20b", "gpt-oss"},
			newClient: func(k string) (llm.Client, error) { return openaicompat.New(openaicompat.Groq(), k, compatStream()) },
			bad: func() (llm.Client, error) {
				return openaicompat.New(openaicompat.Groq(), "invalid-key-for-test", compatStream())
			},
		},
		{
			// Groq's Responses API (beta), through the OpenAI Responses adapter.
			name: "groq-responses", modelEnv: "ARDVANE_GROQ_MODEL", keyEnvs: []string{"GROQ_API_KEY"},
			prefs: []string{"gpt-oss-20b", "gpt-oss"},
			newClient: func(k string) (llm.Client, error) {
				return openai.New(k, openai.WithBaseURL(openai.GroqBaseURL), openai.WithName("groq"), openai.WithPDFInput(false), openai.WithStreaming(streamOn()))
			},
			bad: func() (llm.Client, error) {
				return openai.New("invalid-key-for-test", openai.WithBaseURL(openai.GroqBaseURL), openai.WithName("groq"))
			},
		},
		{
			// Local only: ":cloud" models are never chosen (they send data off the machine).
			name: "ollama", modelEnv: "ARDVANE_OLLAMA_MODEL",
			// qwen2.5-coder is listed last: its Ollama template writes tool calls
			// as plain text instead of real tool calls (seen 2026-11-25).
			prefs: []string{"llama3.2:latest", "llama3", "qwen2.5-coder:7b"},
			newClient: func(string) (llm.Client, error) {
				resp, err := http.Get("http://localhost:11434/api/tags")
				if err != nil {
					return nil, nil
				}
				resp.Body.Close()
				return openaicompat.New(openaicompat.Ollama(), "", compatStream())
			},
		},
	}
}

func streamOn() bool { return os.Getenv("ARDVANE_LIVE_STREAM") == "1" }

func compatStream() openaicompat.Option { return openaicompat.WithStreaming(streamOn()) }

func (p liveProvider) client(t *testing.T) llm.Client {
	t.Helper()
	key := ""
	for _, env := range p.keyEnvs {
		if v := os.Getenv(env); v != "" {
			key = v
			break
		}
	}
	if len(p.keyEnvs) > 0 && key == "" {
		t.Skipf("%s not set", strings.Join(p.keyEnvs, " / "))
	}
	c, err := p.newClient(key)
	if err != nil {
		t.Fatal(err)
	}
	if c == nil {
		t.Skipf("%s not available", p.name)
	}
	return c
}

// pickModel uses the env override, or lists models, picks by preference and
// probes the pick (the 2026-11-15 lesson: a listed model is not a working one).
func (p liveProvider) pickModel(t *testing.T, c llm.Client) string {
	t.Helper()
	ctx := context.Background()
	if m := os.Getenv(p.modelEnv); m != "" {
		if err := llm.ProbeModel(ctx, c, m, 60*time.Second); err != nil {
			t.Fatalf("probe %s: %v", m, err)
		}
		return m
	}
	models, err := c.(llm.ModelLister).ListModels(ctx)
	if err != nil {
		t.Fatalf("ListModels: %v", err)
	}
	if len(models) == 0 {
		t.Fatal("ListModels returned nothing")
	}
	t.Logf("%s lists %d models", p.name, len(models))
	var local []llm.ModelInfo
	for _, m := range models {
		if !strings.Contains(m.ID, ":cloud") {
			local = append(local, m)
		}
	}
	model, ok := llm.PreferredModel(local, p.prefs)
	if !ok {
		t.Fatalf("no model matches %v; set %s", p.prefs, p.modelEnv)
	}
	start := time.Now()
	if err := llm.ProbeModel(ctx, c, model, 60*time.Second); err != nil {
		t.Fatalf("probe %s: %v (set %s to choose another)", model, err, p.modelEnv)
	}
	t.Logf("picked %s, probe took %s", model, time.Since(start).Round(time.Millisecond))
	return model
}

// The tool schema deliberately carries $schema and additionalProperties,
// which Gemini rejects unless the adapter cleans them.
var orderTool = llm.Tool{
	Name:        "get_order_status",
	Description: "Look up the shipping status of an order by its number.",
	InputSchema: json.RawMessage(`{
		"$schema": "https://json-schema.org/draft/2020-12/schema",
		"type": "object",
		"additionalProperties": false,
		"properties": {"order_id": {"type": "integer", "description": "The order number"}},
		"required": ["order_id"]
	}`),
}

func TestLiveProviders(t *testing.T) {
	for _, p := range providers() {
		t.Run(p.name, func(t *testing.T) {
			c := p.client(t)
			model := p.pickModel(t, c)
			ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
			defer cancel()

			t.Run("plain reply", func(t *testing.T) {
				resp, err := c.Chat(ctx, llm.Request{
					Model:     model,
					System:    "You answer in one short sentence.",
					Messages:  []llm.Message{llm.UserText("What is the capital of France?")},
					MaxTokens: 1024,
				})
				if err != nil {
					t.Fatal(err)
				}
				t.Logf("reply %q stop=%s usage=%+v model=%s", resp.Message.Text(), resp.StopReason, resp.Usage, resp.Model)
				if !strings.Contains(strings.ToLower(resp.Message.Text()), "paris") {
					t.Errorf("unexpected reply %q", resp.Message.Text())
				}
				if resp.Usage.InputTokens+resp.Usage.CacheReadTokens == 0 || resp.Usage.OutputTokens == 0 {
					t.Errorf("usage not reported: %+v", resp.Usage)
				}
			})

			// A full tool loop: call -> result -> final answer. The second
			// request sends the first reply back unchanged, so signatures,
			// thinking and call IDs must survive the round trip.
			t.Run("tool loop", func(t *testing.T) {
				req := llm.Request{
					Model:     model,
					System:    "Use the get_order_status tool to answer questions about orders. Never guess.",
					Messages:  []llm.Message{llm.UserText("What is the status of order 42?")},
					Tools:     []llm.Tool{orderTool},
					MaxTokens: 2048,
				}
				first, err := c.Chat(ctx, req)
				if err != nil {
					t.Fatal(err)
				}
				calls := first.Message.ToolCalls()
				t.Logf("first: stop=%s calls=%+v text=%q", first.StopReason, calls, first.Message.Text())
				if first.StopReason != llm.StopToolUse || len(calls) == 0 {
					t.Fatalf("model did not call the tool (stop=%s)", first.StopReason)
				}
				call := calls[0]
				if call.Name != "get_order_status" || call.RawArguments != "" {
					t.Fatalf("bad call %+v", call)
				}
				var args struct {
					OrderID json.Number `json:"order_id"`
				}
				if err := json.Unmarshal(call.Arguments, &args); err != nil || args.OrderID.String() != "42" {
					t.Errorf("arguments %s, want order_id 42", call.Arguments)
				}

				req.Messages = append(req.Messages, first.Message)
				var results []llm.Part
				for _, c := range calls {
					results = append(results, llm.ToolResultPart(llm.ToolResult{
						CallID: c.ID, Name: c.Name, Content: `{"order_id":42,"status":"shipped","carrier":"Falcon Post"}`,
					}))
				}
				req.Messages = append(req.Messages, llm.Message{Role: llm.RoleTool, Parts: results})
				final, err := c.Chat(ctx, req)
				if err != nil {
					t.Fatalf("second turn failed (history not accepted back?): %v", err)
				}
				t.Logf("final: stop=%s text=%q", final.StopReason, final.Message.Text())
				if !strings.Contains(strings.ToLower(final.Message.Text()), "shipped") {
					t.Errorf("final answer ignores the tool result: %q", final.Message.Text())
				}
			})

			t.Run("unknown model", func(t *testing.T) {
				_, err := c.Chat(ctx, llm.Request{Model: "no-such-model-ardvane-test", Messages: []llm.Message{llm.UserText("hi")}})
				t.Logf("error: %v", err)
				if k := llm.KindOf(err); k != llm.ErrModelNotFound && k != llm.ErrInvalidRequest {
					t.Errorf("kind = %q, want model_not_found (or invalid_request)", k)
				}
			})

			if p.bad != nil {
				t.Run("invalid key", func(t *testing.T) {
					bad, err := p.bad()
					if err != nil {
						t.Fatal(err)
					}
					_, err = bad.Chat(ctx, llm.Request{Model: model, Messages: []llm.Message{llm.UserText("hi")}})
					t.Logf("error: %v", err)
					if llm.KindOf(err) != llm.ErrAuth {
						t.Errorf("kind = %q, want auth", llm.KindOf(err))
					}
				})
			}
		})
	}
}

// liveEfforts are the levels TestLiveEffort tries: ARDVANE_LIVE_EFFORTS
// (comma-separated), or low and high, which every reasoning model takes.
func liveEfforts() []llm.Effort {
	v := os.Getenv("ARDVANE_LIVE_EFFORTS")
	if v == "" {
		return []llm.Effort{llm.EffortLow, llm.EffortHigh}
	}
	var out []llm.Effort
	for _, e := range strings.Split(v, ",") {
		out = append(out, llm.Effort(strings.TrimSpace(e)))
	}
	return out
}

// TestLiveEffort checks that the provider accepts each effort level, that
// the model still answers correctly, and that at the highest level the
// reasoning it returns is accepted back in a tool loop. It logs the
// thinking tokens per level (not every provider reports them).
func TestLiveEffort(t *testing.T) {
	for _, p := range providers() {
		t.Run(p.name, func(t *testing.T) {
			c := p.client(t)
			model := p.pickModel(t, c)
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
			defer cancel()
			efforts := liveEfforts()
			for _, e := range efforts {
				t.Run(string(e), func(t *testing.T) {
					resp, err := c.Chat(ctx, llm.Request{
						Model:    model,
						Messages: []llm.Message{llm.UserText("Pens cost 4 dollars for 3. How many dollars do 15 pens cost? Reply with the number only.")},
						Effort:   e,
					})
					if err != nil {
						t.Fatal(err)
					}
					t.Logf("effort %s: reply %q stop=%s usage=%+v", e, resp.Message.Text(), resp.StopReason, resp.Usage)
					if !strings.Contains(resp.Message.Text(), "20") {
						t.Errorf("reply %q, want 20", resp.Message.Text())
					}
				})
			}
			top := efforts[len(efforts)-1]
			t.Run("tool loop at "+string(top), func(t *testing.T) {
				req := llm.Request{
					Model:    model,
					System:   "Use the get_order_status tool to answer questions about orders. Never guess.",
					Messages: []llm.Message{llm.UserText("What is the status of order 42?")},
					Tools:    []llm.Tool{orderTool},
					Effort:   top,
				}
				first, err := c.Chat(ctx, req)
				if err != nil {
					t.Fatal(err)
				}
				calls := first.Message.ToolCalls()
				thinking := 0
				for _, part := range first.Message.Parts {
					if part.Type == llm.PartThinking {
						thinking++
					}
				}
				t.Logf("first: stop=%s calls=%d thinking parts=%d usage=%+v", first.StopReason, len(calls), thinking, first.Usage)
				if len(calls) == 0 {
					t.Fatalf("model did not call the tool (stop=%s)", first.StopReason)
				}
				req.Messages = append(req.Messages, first.Message)
				var results []llm.Part
				for _, c := range calls {
					results = append(results, llm.ToolResultPart(llm.ToolResult{CallID: c.ID, Name: c.Name, Content: `{"order_id":42,"status":"shipped"}`}))
				}
				req.Messages = append(req.Messages, llm.Message{Role: llm.RoleTool, Parts: results})
				final, err := c.Chat(ctx, req)
				if err != nil {
					t.Fatalf("second turn failed (reasoning not accepted back?): %v", err)
				}
				t.Logf("final: %q usage=%+v", final.Message.Text(), final.Usage)
				if !strings.Contains(strings.ToLower(final.Message.Text()), "shipped") {
					t.Errorf("final answer ignores the tool result: %q", final.Message.Text())
				}
			})
		})
	}
}

// redSquare is a synthetic 64x64 PNG, solid red.
func redSquare(t *testing.T) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, 64, 64))
	draw.Draw(img, img.Bounds(), &image.Uniform{C: color.RGBA{R: 220, G: 20, B: 20, A: 255}}, image.Point{}, draw.Src)
	var b bytes.Buffer
	if err := png.Encode(&b, img); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

// codeWordPDF is a synthetic one-page PDF whose only text is a code word.
func codeWordPDF() []byte {
	stream := "BT /F1 24 Tf 72 700 Td (The code word is PELICAN.) Tj ET"
	objs := []string{
		"<< /Type /Catalog /Pages 2 0 R >>",
		"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
		"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
		fmt.Sprintf("<< /Length %d >>\nstream\n%s\nendstream", len(stream), stream),
		"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
	}
	var b bytes.Buffer
	b.WriteString("%PDF-1.4\n")
	offsets := make([]int, len(objs))
	for i, o := range objs {
		offsets[i] = b.Len()
		fmt.Fprintf(&b, "%d 0 obj\n%s\nendobj\n", i+1, o)
	}
	xref := b.Len()
	fmt.Fprintf(&b, "xref\n0 %d\n0000000000 65535 f \n", len(objs)+1)
	for _, off := range offsets {
		fmt.Fprintf(&b, "%010d 00000 n \n", off)
	}
	fmt.Fprintf(&b, "trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n", len(objs)+1, xref)
	return b.Bytes()
}

// TestLiveMedia sends a synthetic image and a synthetic PDF. The model must
// support vision (ARDVANE_<PROVIDER>_MODEL picks one). A medium the adapter
// refuses before sending (Gemini URLs, PDFs over most Chat Completions
// servers) is logged and skipped.
func TestLiveMedia(t *testing.T) {
	for _, p := range providers() {
		t.Run(p.name, func(t *testing.T) {
			c := p.client(t)
			model := p.pickModel(t, c)
			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
			defer cancel()
			for _, tc := range []struct {
				name, question, want string
				part                 llm.Part
			}{
				{"image", "What colour is this square? Answer in one word.", "red", llm.ImagePart("image/png", redSquare(t))},
				{"pdf", "What is the code word in this document? Answer with the word only.", "pelican", llm.PDFPart("code.pdf", codeWordPDF())},
			} {
				t.Run(tc.name, func(t *testing.T) {
					resp, err := c.Chat(ctx, llm.Request{Model: model, MaxTokens: 1024, Messages: []llm.Message{
						{Role: llm.RoleUser, Parts: []llm.Part{tc.part, llm.TextPart(tc.question)}},
					}})
					var e *llm.Error
					if errors.As(err, &e) && e.Kind == llm.ErrInvalidRequest && e.Status == 0 {
						t.Skipf("refused by the adapter before sending: %v", err)
					}
					if err != nil {
						t.Fatal(err)
					}
					t.Logf("reply %q usage %+v", resp.Message.Text(), resp.Usage)
					if !strings.Contains(strings.ToLower(resp.Message.Text()), tc.want) {
						t.Errorf("reply %q, want %q", resp.Message.Text(), tc.want)
					}
				})
			}
		})
	}
}
