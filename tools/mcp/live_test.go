//go:build live

// Live end-to-end check: a real model (local Ollama, so no key and no data
// leaves the machine) is offered an MCP server's tools, calls one through
// the executor and answers from the result.
//
//	go test -tags=live -v -run Live ./tools/mcp/
package mcp

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	sdk "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/harnesscore/harnesscore/internal/livetest"
	"github.com/harnesscore/harnesscore/llm"
	"github.com/harnesscore/harnesscore/tools"
)

func TestLiveModelCallsMCPTool(t *testing.T) {
	client, model, _ := livetest.Model(t)

	s := &seen{}
	serverT, clientT := sdk.NewInMemoryTransports()
	ss, err := newServer(s).Connect(context.Background(), serverT, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer ss.Close()
	src, err := Connect(context.Background(), clientT, TrustAnnotations(),
		WithInclude(func(name string) bool { return name == "get_order" }))
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	offered, err := src.List(ctx)
	if err != nil {
		t.Fatal(err)
	}
	req := llm.Request{
		Model:    model,
		System:   "Use the get_order tool to answer questions about orders. Never guess. If a tool returns an error, fix the arguments and call it again.",
		Messages: []llm.Message{llm.UserText("What is the status of order 42?")},
	}
	for _, d := range offered {
		req.Tools = append(req.Tools, d.LLM())
	}

	// A real agent loop: small models sometimes get the arguments wrong
	// (such as "42" for an integer), see the schema error and retry.
	var final llm.Response
	called := false
	for round := 1; ; round++ {
		if round > 4 {
			t.Fatal("model still calling tools after 4 rounds")
		}
		resp, err := client.Chat(ctx, req)
		var le *llm.Error
		if errors.As(err, &le) && le.Kind == llm.ErrRateLimit && le.RetryAfter > 0 && le.RetryAfter < time.Minute {
			// A free tier's per-minute limit: wait as asked, once (the
			// engine does this itself; this test calls the client directly).
			t.Logf("rate limited; waiting %s as the provider asked", le.RetryAfter.Round(time.Second))
			time.Sleep(le.RetryAfter)
			resp, err = client.Chat(ctx, req)
		}
		if err != nil {
			t.Fatal(err)
		}
		calls := resp.Message.ToolCalls()
		if len(calls) == 0 {
			final = resp
			break
		}
		called = true
		t.Logf("round %d: model called %+v", round, calls)
		var results []llm.Part
		for _, o := range tools.NewExecutor(src).Run(ctx, offered, calls) {
			t.Logf("tool %s -> %q (is error %v, err %v)", o.Call.Name, o.Result.Content, o.Result.IsError, o.Err)
			if o.Err != nil {
				t.Fatalf("tool call failed: %v", o.Err)
			}
			results = append(results, llm.ToolResultPart(o.Result))
		}
		req.Messages = append(req.Messages, resp.Message, llm.Message{Role: llm.RoleTool, Parts: results})
	}
	if !called {
		t.Fatalf("model made no tool call (stop=%s, text=%q)", final.StopReason, final.Message.Text())
	}
	s.mu.Lock()
	t.Logf("MCP server received arguments %s", s.args)
	s.mu.Unlock()
	t.Logf("final answer: %q", final.Message.Text())
	if !strings.Contains(strings.ToLower(final.Message.Text()), "shipped") {
		t.Errorf("answer ignores the tool result: %q", final.Message.Text())
	}
}
