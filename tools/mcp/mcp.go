// Package mcp turns an MCP server's tools into a tools.Source, using the
// official MCP Go SDK (see ADR-0002).
//
// Connect with Stdio (a local server process), HTTP (a streamable-HTTP
// server) or Connect (any SDK transport, such as an in-memory one in tests).
//
// Safety defaults:
//   - Every tool is RiskDestructive unless the host says otherwise with
//     WithRisk, or opts into the server's own hints with TrustAnnotations.
//     Annotations come from the server, so they are only hints.
//   - Values that the model must not see, such as credentials, travel in
//     tools.Request.Meta and reach the server as _meta, never as arguments.
//   - Request.IdempotencyKey reaches the server in _meta as
//     "harnesscore/idempotency-key".
//   - The client advertises no capabilities (no roots, sampling or
//     elicitation), so a server can't ask it for anything.
//
// Stdio servers run as ordinary child processes until the sandbox (M6)
// wraps them: only run servers you trust.
package mcp

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os/exec"
	"strings"
	"sync"
	"time"

	sdk "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/harnesscore/harnesscore/tools"
)

// IdempotencyKeyMeta is the _meta key that carries a call's idempotency key.
const IdempotencyKeyMeta = "harnesscore/idempotency-key"

// Source is a connected MCP server. It is safe for concurrent use.
type Source struct {
	session *sdk.ClientSession
	cfg     config

	mu    sync.Mutex
	names map[string]string // our tool name -> server tool name, from the last List
}

var _ tools.Source = (*Source)(nil)

type config struct {
	prefix    string
	risk      map[string]tools.Risk
	trustHint bool
	timeout   time.Duration
	include   func(name string) bool
	name      string
	version   string
}

// Option configures a Source.
type Option func(*config)

// WithPrefix puts prefix in front of every tool name, such as "github_",
// to keep names from different servers apart.
func WithPrefix(prefix string) Option { return func(c *config) { c.prefix = prefix } }

// WithRisk sets the risk of tools by their name on the server. It overrides
// annotations. Tools not listed get TrustAnnotations' result or
// RiskDestructive.
func WithRisk(risk map[string]tools.Risk) Option {
	return func(c *config) {
		for k, v := range risk {
			c.risk[k] = v
		}
	}
}

// TrustAnnotations derives risk from the server's tool annotations:
// readOnlyHint means RiskRead, destructiveHint false means RiskWrite, and
// idempotentHint marks the tool Idempotent. Use it only for servers you
// trust, since a server can claim anything.
func TrustAnnotations() Option { return func(c *config) { c.trustHint = true } }

// WithTimeout sets the timeout of every tool from this server (otherwise
// the executor's default applies).
func WithTimeout(d time.Duration) Option { return func(c *config) { c.timeout = d } }

// WithInclude offers only the tools for which include returns true, given
// their name on the server. Use it to expose only what an agent needs.
func WithInclude(include func(name string) bool) Option {
	return func(c *config) { c.include = include }
}

// WithClientInfo sets the client name and version sent to the server.
func WithClientInfo(name, version string) Option {
	return func(c *config) { c.name, c.version = name, version }
}

// Connect starts an MCP session over transport.
func Connect(ctx context.Context, transport sdk.Transport, opts ...Option) (*Source, error) {
	cfg := config{risk: map[string]tools.Risk{}, name: "harnesscore", version: "dev"}
	for _, o := range opts {
		o(&cfg)
	}
	client := sdk.NewClient(&sdk.Implementation{Name: cfg.name, Version: cfg.version}, &sdk.ClientOptions{
		Capabilities: &sdk.ClientCapabilities{}, // advertise nothing
	})
	session, err := client.Connect(ctx, transport, nil)
	if err != nil {
		return nil, fmt.Errorf("mcp: connect: %w", err)
	}
	return &Source{session: session, cfg: cfg}, nil
}

// Stdio starts cmd and talks MCP over its stdin and stdout. Set cmd.Env
// explicitly: the server gets only what it needs, not the whole environment.
func Stdio(ctx context.Context, cmd *exec.Cmd, opts ...Option) (*Source, error) {
	if cmd == nil {
		return nil, errors.New("mcp: Stdio needs a command")
	}
	return Connect(ctx, &sdk.CommandTransport{Command: cmd}, opts...)
}

// HTTP connects to a streamable-HTTP MCP server. Use hc to add
// authentication headers and timeouts; nil means http.DefaultClient.
func HTTP(ctx context.Context, endpoint string, hc *http.Client, opts ...Option) (*Source, error) {
	if endpoint == "" {
		return nil, errors.New("mcp: HTTP needs an endpoint")
	}
	return Connect(ctx, &sdk.StreamableClientTransport{Endpoint: endpoint, HTTPClient: hc}, opts...)
}

// Close ends the session (and stops a stdio server).
func (s *Source) Close() error { return s.session.Close() }

// List fetches the server's current tools (following pagination).
func (s *Source) List(ctx context.Context) ([]tools.Def, error) {
	var defs []tools.Def
	names := make(map[string]string)
	for t, err := range s.session.Tools(ctx, nil) {
		if err != nil {
			return nil, fmt.Errorf("mcp: list tools: %w", err)
		}
		if s.cfg.include != nil && !s.cfg.include(t.Name) {
			continue
		}
		name := s.cfg.prefix + t.Name
		if err := tools.ValidateName(name); err != nil {
			return nil, fmt.Errorf("mcp: server tool %q: %w (exclude it with WithInclude)", t.Name, err)
		}
		if _, dup := names[name]; dup {
			return nil, fmt.Errorf("mcp: server lists tool %q twice", t.Name)
		}
		schema, err := json.Marshal(t.InputSchema)
		if err != nil {
			return nil, fmt.Errorf("mcp: tool %q input schema: %w", t.Name, err)
		}
		if string(schema) == "null" {
			schema = nil
		}
		names[name] = t.Name
		defs = append(defs, tools.Def{
			Name:        name,
			Description: t.Description,
			InputSchema: schema,
			Risk:        s.risk(t),
			Timeout:     s.cfg.timeout,
			Idempotent:  s.cfg.trustHint && t.Annotations != nil && t.Annotations.IdempotentHint,
		})
	}
	s.mu.Lock()
	s.names = names
	s.mu.Unlock()
	return defs, nil
}

func (s *Source) risk(t *sdk.Tool) tools.Risk {
	if r, ok := s.cfg.risk[t.Name]; ok {
		return r
	}
	if s.cfg.trustHint && t.Annotations != nil {
		switch {
		case t.Annotations.ReadOnlyHint:
			return tools.RiskRead
		case t.Annotations.DestructiveHint != nil && !*t.Annotations.DestructiveHint:
			return tools.RiskWrite
		}
	}
	return tools.RiskDestructive
}

// Call calls a tool listed by the last List. Protocol and connection
// failures are errors; a tool's own failure is a Result with IsError.
func (s *Source) Call(ctx context.Context, req tools.Request) (tools.Result, error) {
	s.mu.Lock()
	server, ok := s.names[req.Call.Name]
	s.mu.Unlock()
	if !ok {
		return tools.Result{}, fmt.Errorf("mcp: tool %q was not listed", req.Call.Name)
	}
	args := req.Call.Arguments
	if len(args) == 0 {
		args = json.RawMessage(`{}`)
	}
	meta := req.Meta
	if req.IdempotencyKey != "" {
		meta = make(map[string]any, len(req.Meta)+1)
		for k, v := range req.Meta {
			meta[k] = v
		}
		meta[IdempotencyKeyMeta] = req.IdempotencyKey
	}
	res, err := s.session.CallTool(ctx, &sdk.CallToolParams{
		Name:      server,
		Arguments: args,
		Meta:      sdk.Meta(meta),
	})
	if err != nil {
		return tools.Result{}, fmt.Errorf("mcp: call %s: %w", server, err)
	}
	return tools.Result{Content: text(res), IsError: res.IsError}, nil
}

// text turns a result into the text the model sees. Non-text content is
// described, not dropped, so the model knows it exists. Multimodal results
// come later.
func text(res *sdk.CallToolResult) string {
	var parts []string
	for _, c := range res.Content {
		switch v := c.(type) {
		case *sdk.TextContent:
			parts = append(parts, v.Text)
		case *sdk.ImageContent:
			parts = append(parts, fmt.Sprintf("[image %s, %d bytes, not shown]", v.MIMEType, len(v.Data)))
		case *sdk.AudioContent:
			parts = append(parts, fmt.Sprintf("[audio %s, %d bytes, not shown]", v.MIMEType, len(v.Data)))
		case *sdk.ResourceLink:
			parts = append(parts, fmt.Sprintf("[resource link %q: %s]", v.Name, v.URI))
		case *sdk.EmbeddedResource:
			switch r := v.Resource; {
			case r == nil:
			case r.Text != "":
				parts = append(parts, r.Text)
			default:
				parts = append(parts, fmt.Sprintf("[resource %s (%s), %d bytes, not shown]", r.URI, r.MIMEType, len(r.Blob)))
			}
		}
	}
	if len(parts) == 0 && res.StructuredContent != nil {
		if b, err := json.Marshal(res.StructuredContent); err == nil {
			return string(b)
		}
	}
	return strings.Join(parts, "\n")
}
