// Package auto picks an LLM provider and a working model from the
// environment, so a user with one API key (or a local Ollama) can start
// without configuring anything.
//
// Providers are tried in this order, and the first one available wins:
//
//	ANTHROPIC_API_KEY                 anthropic
//	OPENAI_API_KEY (+OPENAI_BASE_URL) openai
//	GEMINI_API_KEY or GOOGLE_API_KEY  gemini
//	DEEPSEEK_API_KEY                  deepseek
//	DASHSCOPE_API_KEY                 qwen
//	a running Ollama (OLLAMA_HOST)    ollama
//
// ARDVANE_PROVIDER picks one explicitly and ARDVANE_MODEL a model
// (or use WithProvider and WithModel).
//
// ARDVANE_FALLBACK=model,... adds backup models tried when the chosen one
// fails (route.Fallback); ARDVANE_CASCADE=model,... adds stronger models
// asked only when a reply fails route.Basic (route.Cascade). Entries are
// [provider:]model, for example "gpt-oss-120b" or "gemini:gemini-flash-latest".
//
// OpenAI is reached through its Responses API (llm/openai), which carries
// reasoning across tool calls. With OPENAI_BASE_URL set, the server is
// assumed to speak only Chat Completions (llm/openaicompat), as most
// OpenAI-compatible servers do. ARDVANE_OPENAI_API=responses or chat
// overrides either default.
//
// The model comes from the provider's own live list, matched against
// preferences that are only hints, because model IDs are retired often.
// Every pick is then probed with one tiny real call: providers list models
// they refuse or stall on, so a listed model is not proof that it works.
// Ollama models served from the cloud (":cloud") are never picked
// automatically: a local run must stay local.
package auto

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/llm/anthropic"
	"github.com/ardvane/ardvane/llm/gemini"
	"github.com/ardvane/ardvane/llm/openai"
	"github.com/ardvane/ardvane/llm/openaicompat"
	"github.com/ardvane/ardvane/llm/route"
)

// Choice is the provider and model to use.
type Choice struct {
	Client   llm.Client
	Provider string
	// Model is the model to request: the first (or cheapest) one when
	// Client is a fallback chain or cascade, which choose per call.
	Model string
	// Route describes the chain or cascade when one was built
	// (ARDVANE_FALLBACK, ARDVANE_CASCADE), else "".
	Route string
}

// Label is Model, or Route when there is one, for display.
func (c Choice) Label() string {
	if c.Route != "" {
		return c.Route
	}
	return c.Model
}

// ErrNoProvider means no API key was set and no local Ollama answered.
var ErrNoProvider = errors.New("auto: no LLM provider found: set one of ANTHROPIC_API_KEY, OPENAI_API_KEY, " +
	"GEMINI_API_KEY, DEEPSEEK_API_KEY or DASHSCOPE_API_KEY, or start Ollama")

// maxProbes is how many listed models are tried before giving up.
const maxProbes = 3

type config struct {
	getenv       func(string) string
	provider     string
	model        string
	hc           *http.Client
	probeTimeout time.Duration
	baseURLs     map[string]string
}

// Option configures FromEnv.
type Option func(*config)

// WithProvider uses this provider instead of detecting one (anthropic,
// openai, gemini, deepseek, qwen or ollama).
func WithProvider(name string) Option { return func(c *config) { c.provider = name } }

// WithModel uses this model instead of picking one. It is still probed.
func WithModel(id string) Option { return func(c *config) { c.model = id } }

// WithGetenv reads environment variables through f (tests use it).
func WithGetenv(f func(string) string) Option { return func(c *config) { c.getenv = f } }

// WithHTTPClient sets the HTTP client for the provider and for detecting
// Ollama.
func WithHTTPClient(hc *http.Client) Option { return func(c *config) { c.hc = hc } }

// WithProbeTimeout bounds each probe call (default llm.DefaultProbeTimeout).
func WithProbeTimeout(d time.Duration) Option { return func(c *config) { c.probeTimeout = d } }

// WithBaseURL points a provider at another address (tests and proxies).
func WithBaseURL(provider, url string) Option {
	return func(c *config) { c.baseURLs[provider] = strings.TrimRight(url, "/") }
}

type provider struct {
	name  string
	keys  []string // environment variables holding the key; empty for ollama
	prefs []string // model preferences: hints, matched against the live list
}

// providers returns the known providers, in detection order. (A function,
// not a package variable, so nothing can change the table at run time.)
func providers() []provider {
	return []provider{
		{name: "anthropic", keys: []string{"ANTHROPIC_API_KEY"}, prefs: []string{"claude-sonnet-5-5", "sonnet", "haiku"}},
		{name: "openai", keys: []string{"OPENAI_API_KEY"}, prefs: []string{"gpt-5-mini", "gpt-5", "gpt-4.1-mini", "gpt-4o", "gpt-4"}},
		{name: "gemini", keys: []string{"GEMINI_API_KEY", "GOOGLE_API_KEY"}, prefs: []string{"gemini-flash-lite-latest", "gemini-flash-latest", "flash", "pro"}},
		{name: "deepseek", keys: []string{"DEEPSEEK_API_KEY"}, prefs: []string{"deepseek-chat", "chat"}},
		{name: "qwen", keys: []string{"DASHSCOPE_API_KEY"}, prefs: []string{"qwen-plus", "qwen-turbo", "qwen"}},
		{name: "ollama", prefs: []string{"llama3.2", "qwen3", "qwen2.5", "llama", "gemma", "mistral"}},
	}
}

// Names returns the provider names FromEnv knows, in detection order.
func Names() []string {
	ps := providers()
	names := make([]string, len(ps))
	for i, p := range ps {
		names[i] = p.name
	}
	return names
}

// FromEnv detects a provider, builds its client and picks a model that
// answers.
func FromEnv(ctx context.Context, opts ...Option) (Choice, error) {
	c := config{getenv: os.Getenv, hc: http.DefaultClient, baseURLs: map[string]string{}}
	for _, o := range opts {
		o(&c)
	}
	if c.provider == "" {
		c.provider = strings.TrimSpace(c.getenv("ARDVANE_PROVIDER"))
	}
	if c.model == "" {
		c.model = strings.TrimSpace(c.getenv("ARDVANE_MODEL"))
	}

	p, key, err := c.pick(ctx)
	if err != nil {
		return Choice{}, err
	}
	client, err := c.client(p, key)
	if err != nil {
		return Choice{}, err
	}
	model := c.model
	if model != "" {
		if err := llm.ProbeModel(ctx, client, model, c.probeTimeout); err != nil {
			return Choice{}, fmt.Errorf("auto: %s model %s doesn't answer: %w", p.name, model, err)
		}
	} else if model, err = c.chooseModel(ctx, p, client); err != nil {
		return Choice{}, err
	}
	return c.route(ctx, Choice{Client: client, Provider: p.name, Model: model})
}

// route wraps the choice in a fallback chain (ARDVANE_FALLBACK) or a
// cascade (ARDVANE_CASCADE) when one is asked for. Each is a comma-separated
// list of [provider:]model entries that come after the chosen model: backups
// in order, or stronger tiers in order. An entry without a provider uses the
// chosen provider. Every entry is probed first, so a mistyped model fails
// here and not in the middle of a run.
func (c *config) route(ctx context.Context, first Choice) (Choice, error) {
	fallback := strings.TrimSpace(c.getenv("ARDVANE_FALLBACK"))
	cascade := strings.TrimSpace(c.getenv("ARDVANE_CASCADE"))
	if fallback == "" && cascade == "" {
		return first, nil
	}
	if fallback != "" && cascade != "" {
		return Choice{}, errors.New("auto: set ARDVANE_FALLBACK or ARDVANE_CASCADE, not both")
	}
	list, kind, sep := fallback, "fallback", ", "
	if cascade != "" {
		list, kind, sep = cascade, "cascade", " > "
	}
	entries := []route.Entry{{Name: first.Model, Client: first.Client, Model: first.Model}}
	names := []string{first.Model}
	for _, spec := range strings.Split(list, ",") {
		spec = strings.TrimSpace(spec)
		if spec == "" {
			continue
		}
		e, err := c.entry(ctx, first, spec)
		if err != nil {
			return Choice{}, err
		}
		if err := llm.ProbeModel(ctx, e.Client, e.Model, c.probeTimeout); err != nil {
			return Choice{}, fmt.Errorf("auto: %s entry %s doesn't answer: %w", kind, spec, err)
		}
		entries = append(entries, e)
		names = append(names, e.Name)
	}
	if len(entries) == 1 {
		return Choice{}, fmt.Errorf("auto: ARDVANE_%s lists no models", strings.ToUpper(kind))
	}
	var client llm.Client
	var err error
	if kind == "cascade" {
		client, err = route.NewCascade(entries)
	} else {
		client, err = route.NewFallback(entries)
	}
	if err != nil {
		return Choice{}, fmt.Errorf("auto: %w", err)
	}
	first.Client, first.Route = client, kind+": "+strings.Join(names, sep)
	return first, nil
}

// entry builds the route entry for one [provider:]model spec. The prefix
// counts as a provider only if it names one, since model IDs contain
// colons too (llama3.2:latest).
func (c *config) entry(ctx context.Context, first Choice, spec string) (route.Entry, error) {
	name, model, found := strings.Cut(spec, ":")
	if !found || !slices.Contains(Names(), name) || model == "" {
		return route.Entry{Name: spec, Client: first.Client, Model: spec}, nil
	}
	if name == first.Provider {
		return route.Entry{Name: model, Client: first.Client, Model: model}, nil
	}
	ps := providers()
	p := ps[slices.IndexFunc(ps, func(p provider) bool { return p.name == name })]
	key := c.key(p)
	switch {
	case p.name == "ollama" && !c.ollamaUp(ctx):
		return route.Entry{}, fmt.Errorf("auto: entry %s: Ollama is not running at %s", spec, c.ollamaURL())
	case p.name != "ollama" && key == "":
		return route.Entry{}, fmt.Errorf("auto: entry %s needs %s", spec, strings.Join(p.keys, " or "))
	}
	client, err := c.client(p, key)
	if err != nil {
		return route.Entry{}, err
	}
	return route.Entry{Name: spec, Client: client, Model: model}, nil
}

// pick returns the provider to use and its key.
func (c *config) pick(ctx context.Context) (provider, string, error) {
	if c.provider != "" {
		ps := providers()
		i := slices.IndexFunc(ps, func(p provider) bool { return p.name == c.provider })
		if i < 0 {
			return provider{}, "", fmt.Errorf("auto: unknown provider %q: want one of %s", c.provider, strings.Join(Names(), ", "))
		}
		p := ps[i]
		if p.name == "ollama" {
			if !c.ollamaUp(ctx) {
				return provider{}, "", fmt.Errorf("auto: Ollama is not running at %s", c.ollamaURL())
			}
			return p, "", nil
		}
		if key := c.key(p); key != "" {
			return p, key, nil
		}
		return provider{}, "", fmt.Errorf("auto: provider %s needs %s", p.name, strings.Join(p.keys, " or "))
	}
	for _, p := range providers() {
		if p.name == "ollama" {
			if c.ollamaUp(ctx) {
				return p, "", nil
			}
			continue
		}
		if key := c.key(p); key != "" {
			return p, key, nil
		}
	}
	return provider{}, "", ErrNoProvider
}

func (c *config) key(p provider) string {
	for _, k := range p.keys {
		if v := strings.TrimSpace(c.getenv(k)); v != "" {
			return v
		}
	}
	return ""
}

func (c *config) ollamaURL() string {
	if u, ok := c.baseURLs["ollama"]; ok {
		return u
	}
	host := strings.TrimSpace(c.getenv("OLLAMA_HOST"))
	switch {
	case host == "":
		return "http://localhost:11434"
	case strings.HasPrefix(host, "http://"), strings.HasPrefix(host, "https://"):
		return strings.TrimRight(host, "/")
	default:
		return "http://" + strings.TrimRight(host, "/")
	}
}

// ollamaUp reports whether an Ollama server answers, within a second.
func (c *config) ollamaUp(ctx context.Context) bool {
	ctx, cancel := context.WithTimeout(ctx, time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.ollamaURL()+"/api/tags", nil)
	if err != nil {
		return false
	}
	resp, err := c.hc.Do(req)
	if err != nil {
		return false
	}
	resp.Body.Close()
	return resp.StatusCode == http.StatusOK
}

func (c *config) client(p provider, key string) (llm.Client, error) {
	base, hasBase := c.baseURLs[p.name]
	switch p.name {
	case "anthropic":
		opts := []anthropic.Option{anthropic.WithHTTPClient(c.hc)}
		if hasBase {
			opts = append(opts, anthropic.WithBaseURL(base))
		}
		return anthropic.New(key, opts...)
	case "gemini":
		opts := []gemini.Option{gemini.WithHTTPClient(c.hc)}
		if hasBase {
			opts = append(opts, gemini.WithBaseURL(base))
		}
		return gemini.New(key, opts...)
	}
	var preset openaicompat.Preset
	switch p.name {
	case "openai":
		envBase := strings.TrimSpace(c.getenv("OPENAI_BASE_URL"))
		if envBase != "" && !hasBase {
			base, hasBase = envBase, true
		}
		api := strings.TrimSpace(c.getenv("ARDVANE_OPENAI_API"))
		switch api {
		case "":
			api = "responses"
			if envBase != "" {
				api = "chat"
			}
		case "responses", "chat":
		default:
			return nil, fmt.Errorf("auto: ARDVANE_OPENAI_API is %q; use responses or chat", api)
		}
		if api == "responses" {
			opts := []openai.Option{openai.WithHTTPClient(c.hc)}
			if hasBase {
				opts = append(opts, openai.WithBaseURL(base))
			}
			return openai.New(key, opts...)
		}
		preset = openaicompat.OpenAI()
	case "deepseek":
		preset = openaicompat.DeepSeek()
	case "qwen":
		preset = openaicompat.Qwen()
	case "ollama":
		preset = openaicompat.Ollama()
		base, hasBase = c.ollamaURL()+"/v1", true
	}
	opts := []openaicompat.Option{openaicompat.WithHTTPClient(c.hc)}
	if hasBase {
		opts = append(opts, openaicompat.WithBaseURL(base))
	}
	if p.name == "ollama" {
		// Streaming lets a stalled model be noticed in about a minute
		// (ADR-0012). On only where it has been verified live (Ollama,
		// 2026-12-26).
		opts = append(opts, openaicompat.WithStreaming(true))
	}
	return openaicompat.New(preset, key, opts...)
}

// chooseModel lists the provider's models, orders them by preference and
// returns the first that answers a probe.
func (c *config) chooseModel(ctx context.Context, p provider, client llm.Client) (string, error) {
	lister, ok := client.(llm.ModelLister)
	if !ok {
		return "", fmt.Errorf("auto: %s can't list models; set ARDVANE_MODEL", p.name)
	}
	listed, err := lister.ListModels(ctx)
	if err != nil {
		return "", fmt.Errorf("auto: listing %s models: %w", p.name, err)
	}
	var models []llm.ModelInfo
	for _, m := range listed {
		if usableChatModel(p.name, m.ID) {
			models = append(models, m)
		}
	}
	if len(models) == 0 {
		hint := ""
		if p.name == "ollama" {
			hint = " (pull one, for example: ollama pull llama3.2)"
		}
		return "", fmt.Errorf("auto: %s offers no chat model this harness can use%s", p.name, hint)
	}

	var tried []string
	var errs []error
	describer, _ := client.(llm.ModelDescriber)
	for _, id := range candidates(models, p.prefs) {
		if len(tried) == maxProbes {
			break
		}
		// An agent needs tools: skip a model that reports it has none
		// (Ollama does, for example for deepseek-r1). Unknown is tried.
		if describer != nil {
			if info, err := describer.DescribeModel(ctx, id); err == nil && info.Capabilities.Tools == llm.Unsupported {
				errs = append(errs, fmt.Errorf("%s doesn't support tools", id))
				continue
			}
		}
		tried = append(tried, id)
		err := llm.ProbeModel(ctx, client, id, c.probeTimeout)
		if err == nil {
			return id, nil
		}
		if ctx.Err() != nil {
			return "", context.Cause(ctx)
		}
		errs = append(errs, err)
	}
	if len(tried) == 0 {
		hint := ""
		if p.name == "ollama" {
			hint = " (pull one that does, for example: ollama pull llama3.2)"
		}
		return "", fmt.Errorf("auto: no %s model supports tools, which the agent needs%s: %w", p.name, hint, errors.Join(errs...))
	}
	return "", fmt.Errorf("auto: no %s model answered (tried %s; set ARDVANE_MODEL to choose one): %w",
		p.name, strings.Join(tried, ", "), errors.Join(errs...))
}

// candidates orders models: preferred ones first (in preference order, as
// PreferredModel matches them), then the rest as listed.
func candidates(models []llm.ModelInfo, prefs []string) []string {
	var out []string
	seen := map[string]bool{}
	remaining := slices.Clone(models)
	for {
		id, ok := llm.PreferredModel(remaining, prefs)
		if !ok {
			break
		}
		out = append(out, id)
		seen[id] = true
		remaining = slices.DeleteFunc(remaining, func(m llm.ModelInfo) bool { return m.ID == id })
	}
	for _, m := range models {
		if !seen[m.ID] {
			out = append(out, m.ID)
			seen[m.ID] = true
		}
	}
	return out
}

// usableChatModel reports whether a listed model may be picked
// automatically.
func usableChatModel(provider, id string) bool {
	lower := strings.ToLower(id)
	if provider == "ollama" && (strings.HasSuffix(lower, ":cloud") || strings.Contains(lower, "-cloud")) {
		return false // served remotely: never picked for a local run
	}
	// Parts of model IDs that mark models which can't hold a conversation
	// with tools (some providers list them all together).
	for _, s := range []string{"embed", "image", "dall-e", "tts", "whisper", "audio", "realtime", "transcribe", "moderation", "search", "vision-preview", "guard"} {
		if strings.Contains(lower, s) {
			return false
		}
	}
	return true
}
