package auto_test

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/ardvane/ardvane/llm/auto"
	"github.com/ardvane/ardvane/llm/route"
)

// fakeProvider is an OpenAI-compatible server (also Ollama's /api/tags).
type fakeProvider struct {
	models  []string
	broken  map[string]bool // models whose chat calls fail
	noTools map[string]bool // models Ollama's /api/show reports without tools
	mu      sync.Mutex
	probed  []string
	// streamed says, per chat request, whether it asked for a stream.
	streamed []bool
	listed   int
	authKey  string
	// apis records which API each chat request used: responses or chat.
	apis []string
}

func (f *fakeProvider) serve(t *testing.T) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		f.mu.Lock()
		defer f.mu.Unlock()
		f.authKey = strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
		switch {
		case r.URL.Path == "/api/tags":
			_, _ = io.WriteString(w, `{"models":[]}`)
		case r.URL.Path == "/api/show" && f.noTools != nil:
			var req struct {
				Model string `json:"model"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			caps := `["completion","tools"]`
			if f.noTools[req.Model] {
				caps = `["completion","thinking"]`
			}
			_, _ = io.WriteString(w, `{"capabilities":`+caps+`}`)
		case strings.HasSuffix(r.URL.Path, "/models"):
			f.listed++
			var data []map[string]string
			for _, m := range f.models {
				data = append(data, map[string]string{"id": m})
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"data": data})
		case strings.HasSuffix(r.URL.Path, "/responses"):
			var req struct {
				Model  string `json:"model"`
				Stream bool   `json:"stream"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			f.probed = append(f.probed, req.Model)
			f.streamed = append(f.streamed, req.Stream)
			f.apis = append(f.apis, "responses")
			if f.broken[req.Model] {
				w.WriteHeader(http.StatusNotFound)
				_, _ = io.WriteString(w, `{"error":{"message":"model not available"}}`)
				return
			}
			_, _ = io.WriteString(w, `{"model":"`+req.Model+`","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"OK"}]}]}`)
		case strings.HasSuffix(r.URL.Path, "/chat/completions"):
			var req struct {
				Model  string `json:"model"`
				Stream bool   `json:"stream"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			f.probed = append(f.probed, req.Model)
			f.streamed = append(f.streamed, req.Stream)
			f.apis = append(f.apis, "chat")
			if f.broken[req.Model] {
				w.WriteHeader(http.StatusNotFound)
				_, _ = io.WriteString(w, `{"error":{"message":"model not available"}}`)
				return
			}
			if req.Stream {
				_, _ = io.WriteString(w, `data: {"model":"`+req.Model+`","choices":[{"index":0,"delta":{"role":"assistant","content":"OK"},"finish_reason":"stop"}]}`+"\n\ndata: [DONE]\n\n")
				return
			}
			_, _ = io.WriteString(w, `{"model":"`+req.Model+`","choices":[{"message":{"role":"assistant","content":"OK"},"finish_reason":"stop"}],"usage":{}}`)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	return srv
}

func env(vars map[string]string) auto.Option {
	return auto.WithGetenv(func(k string) string { return vars[k] })
}

// noOllama points Ollama detection at a closed port.
func noOllama(t *testing.T) auto.Option {
	srv := httptest.NewServer(http.NotFoundHandler())
	url := srv.URL
	srv.Close()
	return auto.WithBaseURL("ollama", url)
}

func TestNoProvider(t *testing.T) {
	_, err := auto.FromEnv(context.Background(), env(nil), noOllama(t))
	if !errors.Is(err, auto.ErrNoProvider) {
		t.Fatalf("err = %v, want ErrNoProvider", err)
	}
	for _, v := range []string{"ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "Ollama"} {
		if !strings.Contains(err.Error(), v) {
			t.Errorf("error doesn't mention %s: %v", v, err)
		}
	}
}

func TestPicksTheFirstProviderAndAPreferredModel(t *testing.T) {
	f := &fakeProvider{models: []string{"text-embedding-3-small", "gpt-image-1", "gpt-4o", "gpt-5-mini", "tts-1"}}
	srv := f.serve(t)
	c, err := auto.FromEnv(context.Background(),
		env(map[string]string{"OPENAI_API_KEY": "test-key-not-real", "DEEPSEEK_API_KEY": "other-test-key"}),
		auto.WithBaseURL("openai", srv.URL+"/v1"), auto.WithBaseURL("deepseek", "http://127.0.0.1:1"), noOllama(t))
	if err != nil {
		t.Fatal(err)
	}
	if c.Provider != "openai" || c.Model != "gpt-5-mini" || c.Client == nil {
		t.Errorf("choice %s/%s", c.Provider, c.Model)
	}
	if f.authKey != "test-key-not-real" || !slices.Equal(f.probed, []string{"gpt-5-mini"}) {
		t.Errorf("key %q, probed %v", f.authKey, f.probed)
	}
}

func TestOpenAIBaseURLFromEnv(t *testing.T) {
	f := &fakeProvider{models: []string{"gpt-4o"}}
	srv := f.serve(t)
	c, err := auto.FromEnv(context.Background(),
		env(map[string]string{"OPENAI_API_KEY": "test-key-not-real", "OPENAI_BASE_URL": srv.URL + "/v1"}), noOllama(t))
	if err != nil || c.Model != "gpt-4o" {
		t.Fatalf("%v, %+v", err, c)
	}
}

// OpenAI itself goes through the Responses API; a custom OPENAI_BASE_URL
// through Chat Completions; ARDVANE_OPENAI_API overrides both.
func TestOpenAIAPIChoice(t *testing.T) {
	tests := []struct {
		name    string
		vars    map[string]string
		viaOpt  bool // base URL from WithBaseURL instead of OPENAI_BASE_URL
		wantAPI string
	}{
		{"default is responses", nil, true, "responses"},
		{"env base URL means chat", map[string]string{"OPENAI_BASE_URL": "SRV"}, false, "chat"},
		{"forced responses with env base URL", map[string]string{"OPENAI_BASE_URL": "SRV", "ARDVANE_OPENAI_API": "responses"}, false, "responses"},
		{"forced chat", map[string]string{"ARDVANE_OPENAI_API": "chat"}, true, "chat"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := &fakeProvider{models: []string{"gpt-5-mini"}}
			srv := f.serve(t)
			vars := map[string]string{"OPENAI_API_KEY": "test-key-not-real"}
			for k, v := range tt.vars {
				vars[k] = strings.ReplaceAll(v, "SRV", srv.URL+"/v1")
			}
			opts := []auto.Option{env(vars), noOllama(t)}
			if tt.viaOpt {
				opts = append(opts, auto.WithBaseURL("openai", srv.URL+"/v1"))
			}
			if _, err := auto.FromEnv(context.Background(), opts...); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(f.apis, []string{tt.wantAPI}) {
				t.Errorf("apis %v, want [%s]", f.apis, tt.wantAPI)
			}
		})
	}
	_, err := auto.FromEnv(context.Background(), env(map[string]string{"OPENAI_API_KEY": "test-key-not-real", "ARDVANE_OPENAI_API": "completions"}), noOllama(t))
	if err == nil || !strings.Contains(err.Error(), "use responses or chat") {
		t.Errorf("err = %v", err)
	}
}

func TestABrokenModelFallsBackToTheNext(t *testing.T) {
	f := &fakeProvider{models: []string{"gpt-4o", "gpt-5-mini"}, broken: map[string]bool{"gpt-5-mini": true}}
	srv := f.serve(t)
	c, err := auto.FromEnv(context.Background(), env(map[string]string{"OPENAI_API_KEY": "k"}),
		auto.WithBaseURL("openai", srv.URL+"/v1"), noOllama(t))
	if err != nil || c.Model != "gpt-4o" || !slices.Equal(f.probed, []string{"gpt-5-mini", "gpt-4o"}) {
		t.Fatalf("%v, model %s, probed %v", err, c.Model, f.probed)
	}
}

func TestNonChatModelsAreNeverPicked(t *testing.T) {
	// No preference matches, so the first listed model would be tried, but
	// the embedding and audio models are filtered out first.
	f := &fakeProvider{models: []string{"text-embedding-3-small", "whisper-1", "tts-1-hd", "my-chat-model"}}
	srv := f.serve(t)
	c, err := auto.FromEnv(context.Background(), env(map[string]string{"DASHSCOPE_API_KEY": "k"}),
		auto.WithBaseURL("qwen", srv.URL+"/v1"), noOllama(t))
	if err != nil || c.Model != "my-chat-model" || !slices.Equal(f.probed, []string{"my-chat-model"}) {
		t.Fatalf("%v, model %s, probed %v", err, c.Model, f.probed)
	}
}

func TestGivesUpAfterThreeProbes(t *testing.T) {
	f := &fakeProvider{models: []string{"a", "b", "c", "d"}, broken: map[string]bool{"a": true, "b": true, "c": true, "d": true}}
	srv := f.serve(t)
	_, err := auto.FromEnv(context.Background(), env(map[string]string{"DEEPSEEK_API_KEY": "k"}),
		auto.WithBaseURL("deepseek", srv.URL+"/v1"), noOllama(t))
	if err == nil || len(f.probed) != 3 || !strings.Contains(err.Error(), "ARDVANE_MODEL") {
		t.Fatalf("err %v, probed %v", err, f.probed)
	}
}

func TestOllamaNeverPicksCloudModels(t *testing.T) {
	f := &fakeProvider{models: []string{"gpt-oss:120b-cloud", "qwen3-coder:480b-cloud", "deepseek-v3.1:671b-cloud", "llama3.2:latest"}}
	srv := f.serve(t)
	c, err := auto.FromEnv(context.Background(), env(nil), auto.WithBaseURL("ollama", srv.URL))
	if err != nil || c.Provider != "ollama" || c.Model != "llama3.2:latest" {
		t.Fatalf("%v, %+v", err, c)
	}
	for _, m := range f.probed {
		if strings.Contains(m, "cloud") {
			t.Errorf("probed a cloud model: %s", m)
		}
	}

	// Only cloud models: refuse, with a hint.
	f2 := &fakeProvider{models: []string{"gpt-oss:20b-cloud", "kimi-k2:1t-cloud"}}
	srv2 := f2.serve(t)
	_, err = auto.FromEnv(context.Background(), env(nil), auto.WithBaseURL("ollama", srv2.URL))
	if err == nil || !strings.Contains(err.Error(), "ollama pull") || len(f2.probed) != 0 {
		t.Fatalf("err %v, probed %v", err, f2.probed)
	}
}

func TestExplicitModelIsProbedNotListed(t *testing.T) {
	f := &fakeProvider{models: []string{"gpt-4o"}}
	srv := f.serve(t)
	opts := []auto.Option{env(map[string]string{"OPENAI_API_KEY": "k", "ARDVANE_MODEL": "my-model"}), auto.WithBaseURL("openai", srv.URL+"/v1"), noOllama(t)}
	c, err := auto.FromEnv(context.Background(), opts...)
	if err != nil || c.Model != "my-model" || f.listed != 0 || !slices.Equal(f.probed, []string{"my-model"}) {
		t.Fatalf("%v, %+v, listed %d, probed %v", err, c, f.listed, f.probed)
	}
	f.broken = map[string]bool{"bad-model": true}
	_, err = auto.FromEnv(context.Background(), append(opts, auto.WithModel("bad-model"))...)
	if err == nil || !strings.Contains(err.Error(), "bad-model") {
		t.Errorf("a model that doesn't answer was accepted: %v", err)
	}
}

func TestExplicitProvider(t *testing.T) {
	f := &fakeProvider{models: []string{"deepseek-chat"}}
	srv := f.serve(t)
	vars := map[string]string{"OPENAI_API_KEY": "k1", "DEEPSEEK_API_KEY": "k2", "ARDVANE_PROVIDER": "deepseek"}
	c, err := auto.FromEnv(context.Background(), env(vars), auto.WithBaseURL("deepseek", srv.URL+"/v1"), noOllama(t))
	if err != nil || c.Provider != "deepseek" || f.authKey != "k2" {
		t.Fatalf("%v, %+v", err, c)
	}
	if _, err := auto.FromEnv(context.Background(), env(nil), auto.WithProvider("nope")); err == nil || !strings.Contains(err.Error(), "anthropic") {
		t.Errorf("unknown provider: %v", err)
	}
	if _, err := auto.FromEnv(context.Background(), env(nil), auto.WithProvider("gemini")); err == nil || !strings.Contains(err.Error(), "GEMINI_API_KEY") {
		t.Errorf("provider without a key: %v", err)
	}
	if _, err := auto.FromEnv(context.Background(), env(nil), auto.WithProvider("ollama"), noOllama(t)); err == nil || !strings.Contains(err.Error(), "not running") {
		t.Errorf("ollama not running: %v", err)
	}
}

func TestOllamaHost(t *testing.T) {
	f := &fakeProvider{models: []string{"llama3.2:latest"}}
	srv := f.serve(t)
	host := strings.TrimPrefix(srv.URL, "http://")
	for _, v := range []string{host, srv.URL, srv.URL + "/"} {
		c, err := auto.FromEnv(context.Background(), env(map[string]string{"OLLAMA_HOST": v}))
		if err != nil || c.Provider != "ollama" {
			t.Errorf("OLLAMA_HOST=%q: %v", v, err)
		}
	}
}

func TestNames(t *testing.T) {
	if got := strings.Join(auto.Names(), ","); got != "anthropic,openai,gemini,deepseek,qwen,ollama" {
		t.Errorf("Names() = %s", got)
	}
}

// A model that reports no tool support can't run an agent: it is skipped
// without being probed.
func TestModelsWithoutToolsAreSkipped(t *testing.T) {
	f := &fakeProvider{models: []string{"deepseek-r1:latest", "mistral:latest"}, noTools: map[string]bool{"deepseek-r1:latest": true}}
	srv := f.serve(t)
	c, err := auto.FromEnv(context.Background(), env(nil), auto.WithBaseURL("ollama", srv.URL))
	if err != nil || c.Model != "mistral:latest" {
		t.Fatalf("%v, %+v", err, c)
	}
	if strings.Join(f.probed, ",") != "mistral:latest" {
		t.Errorf("probed %v", f.probed)
	}
	// Nothing with tools: a clear error, and nothing probed.
	f2 := &fakeProvider{models: []string{"deepseek-r1:latest"}, noTools: map[string]bool{"deepseek-r1:latest": true}}
	srv2 := f2.serve(t)
	_, err = auto.FromEnv(context.Background(), env(nil), auto.WithBaseURL("ollama", srv2.URL))
	if err == nil || !strings.Contains(err.Error(), "no ollama model supports tools") || !strings.Contains(err.Error(), "deepseek-r1:latest doesn't support tools") || len(f2.probed) != 0 {
		t.Errorf("err %v, probed %v", err, f2.probed)
	}
}

// Ollama is streamed (verified live); the cloud providers are not yet.
func TestOllamaIsStreamedOthersAreNot(t *testing.T) {
	f := &fakeProvider{models: []string{"llama3.2:latest"}}
	srv := f.serve(t)
	if _, err := auto.FromEnv(context.Background(), env(nil), auto.WithBaseURL("ollama", srv.URL)); err != nil {
		t.Fatal(err)
	}
	if len(f.streamed) == 0 || !f.streamed[0] {
		t.Errorf("ollama probe streamed=%v", f.streamed)
	}
	g := &fakeProvider{models: []string{"gpt-x"}}
	srv2 := g.serve(t)
	if _, err := auto.FromEnv(context.Background(), env(map[string]string{"OPENAI_API_KEY": "test-key-not-real"}), auto.WithBaseURL("openai", srv2.URL), noOllama(t)); err != nil {
		t.Fatal(err)
	}
	if len(g.streamed) == 0 || g.streamed[0] {
		t.Errorf("openai probe streamed=%v", g.streamed)
	}
}

func routeEnv(srvURL string, extra map[string]string) auto.Option {
	vars := map[string]string{"OPENAI_API_KEY": "test-key-not-real", "ARDVANE_MODEL": "small"}
	for k, v := range extra {
		vars[k] = v
	}
	return env(vars)
}

// ARDVANE_CASCADE and ARDVANE_FALLBACK wrap the chosen model in a route,
// probing every entry first.
func TestRoutesFromEnv(t *testing.T) {
	for _, tc := range []struct {
		name, variable, want string
	}{
		{"cascade", "ARDVANE_CASCADE", "cascade: small > big > huge"},
		{"fallback", "ARDVANE_FALLBACK", "fallback: small, big, huge"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := &fakeProvider{models: []string{"small", "big", "huge"}}
			srv := f.serve(t)
			c, err := auto.FromEnv(context.Background(), routeEnv(srv.URL, map[string]string{tc.variable: " big, openai:huge ,"}),
				auto.WithBaseURL("openai", srv.URL+"/v1"), noOllama(t))
			if err != nil {
				t.Fatal(err)
			}
			if c.Route != tc.want || c.Label() != tc.want || c.Model != "small" || c.Provider != "openai" {
				t.Errorf("choice %+v", c)
			}
			_, isCascade := c.Client.(*route.Cascade)
			_, isFallback := c.Client.(*route.Fallback)
			if isCascade != (tc.name == "cascade") || isFallback != (tc.name == "fallback") {
				t.Errorf("client is %T", c.Client)
			}
			if !slices.Equal(f.probed, []string{"small", "big", "huge"}) {
				t.Errorf("probed %v", f.probed)
			}
		})
	}
}

func TestRouteEnvErrors(t *testing.T) {
	f := &fakeProvider{models: []string{"small", "big"}, broken: map[string]bool{"gone": true}}
	srv := f.serve(t)
	tests := []struct {
		name string
		vars map[string]string
		want string
	}{
		{"both", map[string]string{"ARDVANE_CASCADE": "big", "ARDVANE_FALLBACK": "big"}, "not both"},
		{"empty list", map[string]string{"ARDVANE_CASCADE": " , "}, "ARDVANE_CASCADE lists no models"},
		{"entry doesn't answer", map[string]string{"ARDVANE_FALLBACK": "gone"}, "fallback entry gone doesn't answer"},
		{"other provider without key", map[string]string{"ARDVANE_CASCADE": "gemini:gemini-flash-latest"}, "entry gemini:gemini-flash-latest needs GEMINI_API_KEY or GOOGLE_API_KEY"},
		{"ollama not running", map[string]string{"ARDVANE_FALLBACK": "ollama:llama3.2"}, "Ollama is not running"},
		{"same name twice", map[string]string{"ARDVANE_FALLBACK": "small"}, "used twice"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := auto.FromEnv(context.Background(), routeEnv(srv.URL, tt.vars), auto.WithBaseURL("openai", srv.URL+"/v1"), noOllama(t))
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("err = %v, want %q", err, tt.want)
			}
		})
	}
}

// An entry naming another provider gets that provider's client; a prefix
// that isn't a provider name is part of the model ID.
func TestRouteEntriesOnOtherProviders(t *testing.T) {
	f := &fakeProvider{models: []string{"small"}}
	srv := f.serve(t)
	g := &fakeProvider{models: []string{"llama3.2:latest"}}
	srv2 := g.serve(t)
	c, err := auto.FromEnv(context.Background(),
		routeEnv(srv.URL, map[string]string{"DEEPSEEK_API_KEY": "other-test-key", "ARDVANE_FALLBACK": "deepseek:llama3.2:latest, mistral:7b"}),
		auto.WithBaseURL("openai", srv.URL+"/v1"), auto.WithBaseURL("deepseek", srv2.URL+"/v1"), noOllama(t))
	if err != nil {
		t.Fatal(err)
	}
	if c.Route != "fallback: small, deepseek:llama3.2:latest, mistral:7b" {
		t.Errorf("route %q", c.Route)
	}
	if !slices.Equal(g.probed, []string{"llama3.2:latest"}) || !slices.Equal(f.probed, []string{"small", "mistral:7b"}) {
		t.Errorf("probed openai %v, deepseek %v", f.probed, g.probed)
	}
}
