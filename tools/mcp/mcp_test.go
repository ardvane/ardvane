package mcp

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"strings"
	"sync"
	"testing"
	"time"

	sdk "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/harnesscore/harnesscore/llm"
	"github.com/harnesscore/harnesscore/tools"
)

// The test binary doubles as a stdio MCP server when this variable is set.
const serverEnv = "HARNESSCORE_TEST_MCP_SERVER"

func TestMain(m *testing.M) {
	if os.Getenv(serverEnv) == "1" {
		if err := newServer(&seen{}).Run(context.Background(), &sdk.StdioTransport{}); err != nil {
			os.Exit(1)
		}
		os.Exit(0)
	}
	os.Exit(m.Run())
}

// seen records what the server received.
type seen struct {
	mu   sync.Mutex
	meta map[string]any
	args string
}

type orderIn struct {
	OrderID int `json:"order_id" jsonschema:"the order number as a JSON integer, such as 42 (not a string)"`
}

func boolPtr(b bool) *bool { return &b }

func newServer(s *seen) *sdk.Server {
	srv := sdk.NewServer(&sdk.Implementation{Name: "test-server", Version: "1"}, nil)
	sdk.AddTool(srv, &sdk.Tool{Name: "get_order", Description: "Look up an order.", Annotations: &sdk.ToolAnnotations{ReadOnlyHint: true}},
		func(_ context.Context, req *sdk.CallToolRequest, in orderIn) (*sdk.CallToolResult, any, error) {
			s.mu.Lock()
			s.meta = req.Params.Meta
			s.args = string(req.Params.Arguments)
			s.mu.Unlock()
			if in.OrderID <= 0 {
				return &sdk.CallToolResult{IsError: true, Content: []sdk.Content{&sdk.TextContent{Text: "order_id must be a positive integer"}}}, nil, nil
			}
			return &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{Text: "order shipped"}}}, nil, nil
		})
	object := map[string]any{"type": "object", "properties": map[string]any{}}
	srv.AddTool(&sdk.Tool{Name: "add_note", InputSchema: object, Annotations: &sdk.ToolAnnotations{DestructiveHint: boolPtr(false), IdempotentHint: true}},
		func(context.Context, *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
			return &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{Text: "noted"}}}, nil
		})
	srv.AddTool(&sdk.Tool{Name: "delete_all", InputSchema: object},
		func(context.Context, *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
			return &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{Text: "deleted"}}}, nil
		})
	srv.AddTool(&sdk.Tool{Name: "mixed", InputSchema: object},
		func(context.Context, *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
			return &sdk.CallToolResult{Content: []sdk.Content{
				&sdk.TextContent{Text: "chart attached"},
				&sdk.ImageContent{MIMEType: "image/png", Data: []byte("png-bytes")},
				&sdk.AudioContent{MIMEType: "audio/wav", Data: []byte("wav")},
				&sdk.ResourceLink{Name: "report", URI: "file:///report.pdf"},
				&sdk.EmbeddedResource{Resource: &sdk.ResourceContents{URI: "file:///notes.txt", Text: "embedded notes"}},
				&sdk.EmbeddedResource{Resource: &sdk.ResourceContents{URI: "file:///blob.bin", MIMEType: "application/octet-stream", Blob: []byte("abc")}},
			}}, nil
		})
	srv.AddTool(&sdk.Tool{Name: "structured_only", InputSchema: object},
		func(context.Context, *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
			return &sdk.CallToolResult{StructuredContent: map[string]any{"total": 3}}, nil
		})
	srv.AddTool(&sdk.Tool{Name: "slow", InputSchema: object},
		func(ctx context.Context, _ *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
			<-ctx.Done()
			return nil, ctx.Err()
		})
	return srv
}

// connectInMemory serves newServer over an in-memory transport.
func connectInMemory(t *testing.T, s *seen, opts ...Option) *Source {
	t.Helper()
	serverT, clientT := sdk.NewInMemoryTransports()
	ctx := context.Background()
	ss, err := newServer(s).Connect(ctx, serverT, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ss.Close() })
	src, err := Connect(ctx, clientT, opts...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = src.Close() })
	return src
}

func defs(t *testing.T, src tools.Source) map[string]tools.Def {
	t.Helper()
	list, err := src.List(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	out := make(map[string]tools.Def, len(list))
	for _, d := range list {
		out[d.Name] = d
	}
	return out
}

func call(t *testing.T, src tools.Source, name, args string, meta map[string]any) tools.Result {
	t.Helper()
	res, err := src.Call(context.Background(), tools.Request{
		Call: llm.ToolCall{ID: "call_1", Name: name, Arguments: json.RawMessage(args)},
		Meta: meta,
	})
	if err != nil {
		t.Fatal(err)
	}
	return res
}

func TestListsTools(t *testing.T) {
	d := defs(t, connectInMemory(t, &seen{}))
	if len(d) != 6 {
		t.Fatalf("got %d tools: %v", len(d), d)
	}
	g := d["get_order"]
	if g.Description != "Look up an order." {
		t.Errorf("description = %q", g.Description)
	}
	var schema struct {
		Type       string                     `json:"type"`
		Properties map[string]json.RawMessage `json:"properties"`
	}
	if err := json.Unmarshal(g.InputSchema, &schema); err != nil || schema.Type != "object" || schema.Properties["order_id"] == nil {
		t.Errorf("input schema = %s (%v)", g.InputSchema, err)
	}
}

// Annotations are the server's claims, so they're ignored unless trusted.
func TestRiskIsDestructiveUnlessTrustedOrSet(t *testing.T) {
	d := defs(t, connectInMemory(t, &seen{}))
	for name, def := range d {
		if def.Risk != tools.RiskDestructive {
			t.Errorf("untrusted %s: risk %q, want destructive", name, def.Risk)
		}
	}

	d = defs(t, connectInMemory(t, &seen{}, TrustAnnotations()))
	want := map[string]tools.Risk{"get_order": tools.RiskRead, "add_note": tools.RiskWrite, "delete_all": tools.RiskDestructive}
	for name, r := range want {
		if d[name].Risk != r {
			t.Errorf("trusted %s: risk %q, want %q", name, d[name].Risk, r)
		}
	}

	d = defs(t, connectInMemory(t, &seen{}, TrustAnnotations(), WithRisk(map[string]tools.Risk{"get_order": tools.RiskWrite, "delete_all": tools.RiskRead})))
	if d["get_order"].Risk != tools.RiskWrite || d["delete_all"].Risk != tools.RiskRead {
		t.Errorf("WithRisk did not override annotations: %q %q", d["get_order"].Risk, d["delete_all"].Risk)
	}
}

func TestPrefixIncludeAndTimeout(t *testing.T) {
	src := connectInMemory(t, &seen{}, WithPrefix("shop_"), WithTimeout(7*time.Second),
		WithInclude(func(name string) bool { return name == "get_order" || name == "add_note" }))
	d := defs(t, src)
	if len(d) != 2 || d["shop_get_order"].Name == "" || d["shop_add_note"].Name == "" {
		t.Fatalf("tools = %v", d)
	}
	if d["shop_get_order"].Timeout != 7*time.Second {
		t.Errorf("timeout = %s", d["shop_get_order"].Timeout)
	}
	if res := call(t, src, "shop_get_order", `{"order_id":42}`, nil); res.Content != "order shipped" {
		t.Errorf("prefixed call = %+v", res)
	}
	// Excluded and unprefixed names are not callable.
	for _, name := range []string{"delete_all", "shop_delete_all", "get_order"} {
		if _, err := src.Call(context.Background(), tools.Request{Call: llm.ToolCall{ID: "c", Name: name}}); err == nil {
			t.Errorf("%s: call succeeded", name)
		}
	}
}

func TestInvalidServerToolName(t *testing.T) {
	serverT, clientT := sdk.NewInMemoryTransports()
	srv := sdk.NewServer(&sdk.Implementation{Name: "bad", Version: "1"}, nil)
	object := map[string]any{"type": "object"}
	srv.AddTool(&sdk.Tool{Name: "has.dot", InputSchema: object}, func(context.Context, *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
		return &sdk.CallToolResult{}, nil
	})
	srv.AddTool(&sdk.Tool{Name: "fine", InputSchema: object}, func(context.Context, *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
		return &sdk.CallToolResult{}, nil
	})
	ss, err := srv.Connect(context.Background(), serverT, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer ss.Close()

	src, err := Connect(context.Background(), clientT)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	if _, err := src.List(context.Background()); err == nil || !strings.Contains(err.Error(), "has.dot") {
		t.Errorf("List err = %v, want an error naming the bad tool", err)
	}
	src.cfg.include = func(name string) bool { return name != "has.dot" }
	if d := defs(t, src); len(d) != 1 || d["fine"].Name == "" {
		t.Errorf("after excluding: %v", d)
	}
}

// A server must not be able to ask this client for anything.
func TestClientAdvertisesNoCapabilities(t *testing.T) {
	serverT, clientT := sdk.NewInMemoryTransports()
	ss, err := newServer(&seen{}).Connect(context.Background(), serverT, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer ss.Close()
	src, err := Connect(context.Background(), clientT, WithClientInfo("my-agent", "1.2.3"))
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	p := ss.InitializeParams()
	if p == nil {
		t.Fatal("no initialize params")
	}
	wire, err := json.Marshal(p.Capabilities)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []string{"listChanged", "sampling", "elicitation"} {
		if strings.Contains(string(wire), c) {
			t.Errorf("client advertises %s: %s", c, wire)
		}
	}
	if p.ClientInfo == nil || p.ClientInfo.Name != "my-agent" || p.ClientInfo.Version != "1.2.3" {
		t.Errorf("client info = %+v", p.ClientInfo)
	}
}

// Lesson from the reference engine: credentials travel as _meta, kept out of the
// arguments the model wrote and sees.
func TestMetaReachesServerOutsideArguments(t *testing.T) {
	s := &seen{}
	src := connectInMemory(t, s)
	defs(t, src)
	res := call(t, src, "get_order", `{"order_id":42}`, map[string]any{"credential": "token-for-test"})
	if res.IsError || res.Content != "order shipped" {
		t.Fatalf("result = %+v", res)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.meta["credential"] != "token-for-test" {
		t.Errorf("server _meta = %v, want the credential", s.meta)
	}
	if strings.Contains(s.args, "token-for-test") || s.args != `{"order_id":42}` {
		t.Errorf("server arguments = %s; the credential must not be in them", s.args)
	}
}

func TestToolErrorIsAResultNotAnError(t *testing.T) {
	src := connectInMemory(t, &seen{})
	defs(t, src)
	res := call(t, src, "get_order", `{"order_id":-1}`, nil)
	if !res.IsError || res.Content != "order_id must be a positive integer" {
		t.Errorf("result = %+v", res)
	}
	// Arguments that fail the server's schema are also reported to the model.
	res = call(t, src, "get_order", `{"order_id":"forty-two"}`, nil)
	if !res.IsError || res.Content == "" {
		t.Errorf("schema-invalid arguments: %+v", res)
	}
}

func TestContentConversion(t *testing.T) {
	src := connectInMemory(t, &seen{})
	defs(t, src)
	got := call(t, src, "mixed", `{}`, nil).Content
	for _, want := range []string{
		"chart attached",
		"[image image/png, 9 bytes, not shown]",
		"[audio audio/wav, 3 bytes, not shown]",
		`[resource link "report": file:///report.pdf]`,
		"embedded notes",
		"[resource file:///blob.bin (application/octet-stream), 3 bytes, not shown]",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("content missing %q:\n%s", want, got)
		}
	}
	if got := call(t, src, "structured_only", `{}`, nil).Content; got != `{"total":3}` {
		t.Errorf("structured-only content = %q", got)
	}
	if got := call(t, src, "add_note", ``, nil).Content; got != "noted" {
		t.Errorf("empty arguments: %q", got)
	}
}

// Cancelling the context stops a call that the server never finishes.
func TestCallHonoursContext(t *testing.T) {
	src := connectInMemory(t, &seen{})
	defs(t, src)
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	start := time.Now()
	_, err := src.Call(ctx, tools.Request{Call: llm.ToolCall{ID: "c", Name: "slow", Arguments: json.RawMessage(`{}`)}})
	if err == nil || time.Since(start) > 2*time.Second {
		t.Errorf("err = %v after %s", err, time.Since(start))
	}
}

// End to end through the executor: parallel reads, write alone, credential
// injected by an interceptor.
func TestWithExecutor(t *testing.T) {
	s := &seen{}
	src := connectInMemory(t, s, TrustAnnotations())
	list, err := src.List(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	inject := func(next tools.CallFunc) tools.CallFunc {
		return func(ctx context.Context, req tools.Request) (tools.Result, error) {
			req.Meta = map[string]any{"credential": "token-for-test"}
			return next(ctx, req)
		}
	}
	calls := []llm.ToolCall{
		{ID: "a", Name: "get_order", Arguments: json.RawMessage(`{"order_id":1}`)},
		{ID: "b", Name: "get_order", Arguments: json.RawMessage(`{"order_id":2}`)},
		{ID: "c", Name: "add_note", Arguments: json.RawMessage(`{}`)},
	}
	out := tools.NewExecutor(src, tools.WithInterceptors(inject)).Run(context.Background(), list, calls)
	for i, want := range []string{"order shipped", "order shipped", "noted"} {
		if out[i].Err != nil || out[i].Result.Content != want || out[i].Result.CallID != calls[i].ID {
			t.Errorf("call %d: %+v err %v", i, out[i].Result, out[i].Err)
		}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.meta["credential"] != "token-for-test" {
		t.Errorf("interceptor credential did not reach the server: %v", s.meta)
	}
}

func TestStdio(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(exe, "-test.run=^$")
	cmd.Env = []string{serverEnv + "=1"} // only what the server needs
	src, err := Stdio(context.Background(), cmd)
	if err != nil {
		t.Fatal(err)
	}
	if d := defs(t, src); len(d) != 6 {
		t.Errorf("stdio server listed %d tools", len(d))
	}
	if res := call(t, src, "get_order", `{"order_id":5}`, nil); res.Content != "order shipped" {
		t.Errorf("stdio call = %+v", res)
	}
	if err := src.Close(); err != nil {
		t.Errorf("Close: %v", err)
	}
	if cmd.ProcessState == nil {
		t.Error("server process still running after Close")
	}
}

// headerTransport adds an auth header the way a host would for a remote
// server: in the HTTP client, never in tool arguments.
type headerTransport struct{ base http.RoundTripper }

func (h headerTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	r = r.Clone(r.Context())
	r.Header.Set("Authorization", "Bearer token-for-test")
	return h.base.RoundTrip(r)
}

func TestStreamableHTTP(t *testing.T) {
	s := &seen{}
	srv := newServer(s)
	var authOK, authMissing int
	var mu sync.Mutex
	handler := sdk.NewStreamableHTTPHandler(func(*http.Request) *sdk.Server { return srv }, nil)
	hs := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		if r.Header.Get("Authorization") == "Bearer token-for-test" {
			authOK++
		} else {
			authMissing++
		}
		mu.Unlock()
		handler.ServeHTTP(w, r)
	}))
	defer hs.Close()

	hc := &http.Client{Transport: headerTransport{base: hs.Client().Transport}}
	src, err := HTTP(context.Background(), hs.URL, hc)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	defs(t, src)
	if res := call(t, src, "get_order", `{"order_id":9}`, nil); res.Content != "order shipped" {
		t.Errorf("HTTP call = %+v", res)
	}
	mu.Lock()
	defer mu.Unlock()
	if authOK == 0 || authMissing != 0 {
		t.Errorf("auth header on %d requests, missing on %d", authOK, authMissing)
	}
}

func TestConnectErrors(t *testing.T) {
	if _, err := Stdio(context.Background(), nil); err == nil {
		t.Error("Stdio(nil) succeeded")
	}
	if _, err := HTTP(context.Background(), "", nil); err == nil {
		t.Error("HTTP with no endpoint succeeded")
	}
	cmd := exec.Command("/nonexistent/mcp-server")
	if _, err := Stdio(context.Background(), cmd); err == nil {
		t.Error("Stdio with a missing binary succeeded")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	hs := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "nope", http.StatusInternalServerError)
	}))
	defer hs.Close()
	_, err := HTTP(ctx, hs.URL, hs.Client())
	if err == nil {
		t.Error("HTTP to a failing server succeeded")
	}
}

func TestIdempotencyKeyReachesServerInMeta(t *testing.T) {
	s := &seen{}
	src := connectInMemory(t, s)
	defs(t, src)
	meta := map[string]any{"credential": "token-for-test"}
	_, err := src.Call(context.Background(), tools.Request{
		Call:           llm.ToolCall{ID: "c1", Name: "get_order", Arguments: json.RawMessage(`{"order_id":42}`)},
		Meta:           meta,
		IdempotencyKey: "run-1-3",
	})
	if err != nil {
		t.Fatal(err)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.meta[IdempotencyKeyMeta] != "run-1-3" || s.meta["credential"] != "token-for-test" {
		t.Errorf("server _meta = %v", s.meta)
	}
	if _, changed := meta[IdempotencyKeyMeta]; changed {
		t.Error("the caller's Meta map was modified")
	}
}

func TestIdempotentHintNeedsTrust(t *testing.T) {
	if d := defs(t, connectInMemory(t, &seen{})); d["add_note"].Idempotent {
		t.Error("idempotentHint trusted without TrustAnnotations")
	}
	d := defs(t, connectInMemory(t, &seen{}, TrustAnnotations()))
	if !d["add_note"].Idempotent || d["get_order"].Idempotent {
		t.Errorf("trusted: add_note %v, get_order %v", d["add_note"].Idempotent, d["get_order"].Idempotent)
	}
}
