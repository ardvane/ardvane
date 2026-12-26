package cli

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ardvane/ardvane"
	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/llm/auto"
	"github.com/ardvane/ardvane/store/filestore"
	"github.com/ardvane/ardvane/tools"
)

// fakeModel is an OpenAI-compatible provider with a scripted model: it
// reads README.md with a tool call, then answers with what the file said.
type fakeModel struct {
	mu       sync.Mutex
	requests []chatReq // chat requests, probes excluded
	// stall, if set, blocks the first chat request until the client gives up.
	stall bool
	// failChat makes every chat request (not probes) fail with this status.
	failChat int
	// alwaysCall makes the model call a tool every turn.
	alwaysCall bool
	// tool and args, if set, replace the read_file call.
	tool, args string
	// rateLimited chat requests (probes aside) answer 429 with retryAfter.
	rateLimited int
	retryAfter  string
}

type chatReq struct {
	Model           string `json:"model"`
	ReasoningEffort string `json:"reasoning_effort"`
	Messages        []struct {
		Role       string `json:"role"`
		Content    any    `json:"content"`
		ToolCallID string `json:"tool_call_id"`
	} `json:"messages"`
}

func (r chatReq) text() string {
	var b strings.Builder
	for _, m := range r.Messages {
		if s, ok := m.Content.(string); ok {
			b.WriteString(m.Role + ": " + s + "\n")
		}
	}
	return b.String()
}

func (f *fakeModel) serve(t *testing.T) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/models") {
			_, _ = io.WriteString(w, `{"data":[{"id":"fake-chat"}]}`)
			return
		}
		var req chatReq
		_ = json.NewDecoder(r.Body).Decode(&req)
		if strings.Contains(req.text(), "Reply with the single word OK.") { // auto's probe
			_, _ = io.WriteString(w, reply("OK"))
			return
		}
		f.mu.Lock()
		f.requests = append(f.requests, req)
		n := len(f.requests)
		stall, failChat, alwaysCall, tool, args := f.stall, f.failChat, f.alwaysCall, f.tool, f.args
		limited := f.rateLimited > 0
		if limited {
			f.rateLimited--
		}
		retryAfter := f.retryAfter
		f.mu.Unlock()
		if limited {
			w.Header().Set("Retry-After", retryAfter)
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = io.WriteString(w, `{"error":{"message":"injected rate limit"}}`)
			return
		}
		switch {
		case stall && n == 1:
			<-r.Context().Done()
			return
		case failChat != 0:
			w.WriteHeader(failChat)
			_, _ = io.WriteString(w, `{"error":{"message":"injected failure"}}`)
			return
		}
		last := req.Messages[len(req.Messages)-1]
		if last.Role != "tool" || alwaysCall {
			_, _ = io.WriteString(w, toolCall(n, tool, args))
			return
		}
		content, _ := last.Content.(string)
		if tool != "" {
			_, _ = io.WriteString(w, reply("Tool said: "+content))
			return
		}
		_, _ = io.WriteString(w, reply("The README says: "+firstLine(content)))
	}))
	t.Cleanup(srv.Close)
	return srv
}

func firstLine(s string) string {
	for line := range strings.SplitSeq(s, "\n") {
		if i := strings.Index(line, "#"); i >= 0 {
			return strings.TrimSpace(line[i:]) // after read_file's line number
		}
	}
	return s
}

func reply(text string) string {
	b, _ := json.Marshal(map[string]any{
		"model":   "fake-chat",
		"choices": []any{map[string]any{"message": map[string]any{"role": "assistant", "content": text}, "finish_reason": "stop"}},
		"usage":   map[string]any{"prompt_tokens": 10, "completion_tokens": 5},
	})
	return string(b)
}

func toolCall(n int, tool, args string) string {
	if tool == "" {
		tool, args = "read_file", `{"path":"README.md"}`
	}
	b, _ := json.Marshal(map[string]any{
		"model": "fake-chat",
		"choices": []any{map[string]any{"message": map[string]any{"role": "assistant", "content": nil,
			"tool_calls": []any{map[string]any{"id": "call_" + string(rune('a'+n)), "type": "function",
				"function": map[string]any{"name": tool, "arguments": args}}}},
			"finish_reason": "tool_calls"}},
		"usage": map[string]any{"prompt_tokens": 10, "completion_tokens": 5},
	})
	return string(b)
}

func (f *fakeModel) chats() []chatReq {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]chatReq(nil), f.requests...)
}

type harness struct {
	t           *testing.T
	dir         string
	model       *fakeModel
	srv         *httptest.Server
	stdin       string
	interactive bool
	tools       tools.Source
}

func newHarness(t *testing.T) *harness {
	t.Helper()
	dir := t.TempDir()
	write(t, dir, "README.md", "# Pizza Tracker\nTracks pizza orders.\n")
	write(t, dir, "AGENTS.md", "Always answer in one sentence.\n")
	write(t, dir, ".env", "API_KEY=test-key-not-real\n")
	h := &harness{t: t, dir: dir, model: &fakeModel{}}
	h.srv = h.model.serve(t)
	return h
}

func write(t *testing.T, dir, name, body string) {
	t.Helper()
	full := filepath.Join(dir, name)
	if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(full, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
}

// run runs the command and returns its exit code, stdout and stderr.
func (h *harness) run(ctx context.Context, args ...string) (int, string, string) {
	h.t.Helper()
	var out, errOut bytes.Buffer
	code := Main(ctx, args, Env{
		Stdin: strings.NewReader(h.stdin), Stdout: &out, Stderr: &errOut,
		Getenv: func(k string) string {
			// The fake server speaks Chat Completions.
			return map[string]string{"OPENAI_API_KEY": "test-key-not-real", "ARDVANE_OPENAI_API": "chat"}[k]
		},
		Dir: h.dir, Home: filepath.Dir(h.dir), Interactive: h.interactive, Version: "test",
		Auto:  []auto.Option{auto.WithBaseURL("openai", h.srv.URL+"/v1")},
		Tools: h.tools,
	})
	return code, out.String(), errOut.String()
}

func sessionDirs(t *testing.T, dir string) []string {
	t.Helper()
	entries, _ := os.ReadDir(filepath.Join(dir, ".ardvane", "sessions"))
	var out []string
	for _, e := range entries {
		if e.IsDir() {
			out = append(out, e.Name())
		}
	}
	return out
}

func TestRunStartsASession(t *testing.T) {
	h := newHarness(t)
	code, out, errOut := h.run(context.Background(), "run", "What is this project?")
	if code != exitOK {
		t.Fatalf("exit %d\n%s", code, errOut)
	}
	if strings.TrimSpace(out) != "The README says: # Pizza Tracker" {
		t.Errorf("stdout %q", out)
	}
	for _, want := range []string{"starting session", "openai / fake-chat", "> read_file", "done in 2 turns"} {
		if !strings.Contains(errOut, want) {
			t.Errorf("stderr lacks %q:\n%s", want, errOut)
		}
	}

	// The model saw the project's top level and its AGENTS.md, never .env.
	sys := h.model.chats()[0].text()
	if !strings.Contains(sys, "README.md") || !strings.Contains(sys, "Always answer in one sentence.") || strings.Contains(sys, ".env\n") {
		t.Errorf("system prompt:\n%s", sys)
	}
	for _, r := range h.model.chats() {
		if strings.Contains(r.text(), "test-key-not-real") {
			t.Error("the .env secret reached the model")
		}
	}

	// The session is on disk, private and git-ignored.
	ids := sessionDirs(t, h.dir)
	if len(ids) != 1 {
		t.Fatalf("sessions %v", ids)
	}
	sdir := filepath.Join(h.dir, ".ardvane", "sessions", ids[0])
	m, err := readMeta(sdir)
	if err != nil || m.Title != "What is this project?" || m.Provider != "openai" || m.Model != "fake-chat" || m.Parent != "" {
		t.Errorf("meta %+v, %v", m, err)
	}
	for _, f := range []string{"checkpoint.json", "journal.jsonl", "events.jsonl"} {
		if st, err := os.Stat(filepath.Join(sdir, f)); err != nil || st.Size() == 0 {
			t.Errorf("%s: %v", f, err)
		}
	}
	ignore, _ := os.ReadFile(filepath.Join(h.dir, ".ardvane", ".gitignore"))
	if !strings.Contains(string(ignore), "sessions/") {
		t.Errorf(".gitignore %q", ignore)
	}
	if st, _ := os.Stat(filepath.Join(h.dir, ".ardvane", "sessions")); st.Mode().Perm()&^0o700 != 0 {
		t.Errorf("sessions folder mode %v", st.Mode().Perm())
	}
}

func TestSessionsLists(t *testing.T) {
	h := newHarness(t)
	code, out, _ := h.run(context.Background(), "sessions")
	if code != exitOK || !strings.Contains(out, "No sessions") {
		t.Fatalf("exit %d: %s", code, out)
	}
	if _, err := os.Stat(filepath.Join(h.dir, ".ardvane")); err == nil {
		t.Error("listing created the .ardvane folder")
	}
	h.run(context.Background(), "run", "first task")
	code, out, _ = h.run(context.Background(), "sessions", "ls")
	if code != exitOK || !strings.Contains(out, "completed") || !strings.Contains(out, "first task") || !strings.Contains(out, "openai/fake-chat") {
		t.Errorf("exit %d:\n%s", code, out)
	}
	if code, _, _ := h.run(context.Background(), "sessions", "rm"); code != exitUsage {
		t.Errorf("sessions rm: exit %d", code)
	}
}

func TestContinueFollowsUpOnAFinishedSession(t *testing.T) {
	h := newHarness(t)
	h.run(context.Background(), "run", "first task")
	first := sessionDirs(t, h.dir)[0]
	code, _, errOut := h.run(context.Background(), "run", "--continue", "second task")
	if code != exitOK || !strings.Contains(errOut, "following up on "+first) {
		t.Fatalf("exit %d\n%s", code, errOut)
	}
	ids := sessionDirs(t, h.dir)
	if len(ids) != 2 {
		t.Fatalf("sessions %v", ids)
	}
	var second string
	for _, id := range ids {
		if id != first {
			second = id
		}
	}
	m, _ := readMeta(filepath.Join(h.dir, ".ardvane", "sessions", second))
	if m.Parent != first {
		t.Errorf("parent %q, want %q", m.Parent, first)
	}
	// The follow-up carries the earlier conversation.
	chats := h.model.chats()
	if last := chats[len(chats)-1].text(); !strings.Contains(last, "first task") || !strings.Contains(last, "second task") {
		t.Errorf("follow-up request:\n%s", last)
	}
	// --continue picks the latest session.
	if code, _, errOut := h.run(context.Background(), "run", "--continue", "third task"); code != exitOK || !strings.Contains(errOut, "following up on "+second) {
		t.Errorf("--continue didn't pick the latest session (%s): exit %d\n%s", second, code, errOut)
	}
	// Following up by ID works too.
	if code, _, errOut := h.run(context.Background(), "run", "--resume", first, "third task"); code != exitOK {
		t.Errorf("exit %d\n%s", code, errOut)
	}
}

func TestCtrlCThenContinueResumes(t *testing.T) {
	h := newHarness(t)
	h.model.stall = true
	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		for len(h.model.chats()) == 0 {
			time.Sleep(time.Millisecond)
		}
		cancel()
	}()
	code, _, errOut := h.run(ctx, "run", "first task")
	if code != exitCancelled || !strings.Contains(errOut, "stopped. Pick up where it left off with: ardvane run --resume") {
		t.Fatalf("exit %d\n%s", code, errOut)
	}
	if strings.Contains(errOut, "model call") {
		t.Errorf("noise on Ctrl-C:\n%s", errOut)
	}
	id := sessionDirs(t, h.dir)[0]

	code, out, errOut := h.run(context.Background(), "run", "--continue")
	if code != exitOK || !strings.Contains(errOut, "resuming session "+id) || !strings.Contains(out, "Pizza Tracker") {
		t.Fatalf("exit %d\n%s\n%s", code, out, errOut)
	}
	if ids := sessionDirs(t, h.dir); len(ids) != 1 {
		t.Errorf("resuming made a new session: %v", ids)
	}
}

func TestContinueRefusals(t *testing.T) {
	h := newHarness(t)
	if code, _, errOut := h.run(context.Background(), "run", "--continue"); code != exitFailed || !strings.Contains(errOut, "no sessions") {
		t.Errorf("no sessions: exit %d %s", code, errOut)
	}
	h.run(context.Background(), "run", "first task")
	if code, _, errOut := h.run(context.Background(), "run", "--continue"); code != exitFailed || !strings.Contains(errOut, "nothing to resume") {
		t.Errorf("finished session: exit %d %s", code, errOut)
	}
	if code, _, errOut := h.run(context.Background(), "run", "--resume", "no-such-session"); code != exitFailed || !strings.Contains(errOut, "no session") {
		t.Errorf("unknown session: exit %d %s", code, errOut)
	}

	// An interrupted session must be resumed before following up on it.
	h2 := newHarness(t)
	h2.model.stall = true
	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		for len(h2.model.chats()) == 0 {
			time.Sleep(time.Millisecond)
		}
		cancel()
	}()
	h2.run(ctx, "run", "first task")
	if code, _, errOut := h2.run(context.Background(), "run", "--continue", "another task"); code != exitFailed || !strings.Contains(errOut, "resume it first") {
		t.Errorf("follow-up on a cancelled session: exit %d %s", code, errOut)
	}
}

func TestASessionRunsInOneTerminalAtATime(t *testing.T) {
	h := newHarness(t)
	h.model.stall = true
	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		for len(h.model.chats()) == 0 {
			time.Sleep(time.Millisecond)
		}
		cancel()
	}()
	h.run(ctx, "run", "first task")
	id := sessionDirs(t, h.dir)[0]
	store, _ := filestore.New(filepath.Join(h.dir, ".ardvane", "sessions"))
	release, err := store.Lock(id) // another terminal holds it
	if err != nil {
		t.Fatal(err)
	}
	defer release()
	if code, _, errOut := h.run(context.Background(), "run", "--resume", id); code != exitFailed || !strings.Contains(errOut, "running in another terminal") {
		t.Errorf("exit %d %s", code, errOut)
	}
}

func TestFailuresAndLimitsExitNonZero(t *testing.T) {
	h := newHarness(t)
	h.model.failChat = http.StatusBadRequest
	code, out, errOut := h.run(context.Background(), "run", "task")
	if code != exitFailed || out != "" || !strings.Contains(errOut, "the run failed (model_error)") || strings.Contains(errOut, "model call") {
		t.Errorf("exit %d, %q, %s", code, out, errOut)
	}

	h2 := newHarness(t)
	h2.model.alwaysCall = true
	code, _, errOut = h2.run(context.Background(), "run", "--max-turns", "2", "task")
	if code != exitFailed || !strings.Contains(errOut, "max_turns") {
		t.Errorf("exit %d %s", code, errOut)
	}
}

// writeTool is a write tool that counts its runs.
func writeTool(t *testing.T, runs *int) tools.Source {
	t.Helper()
	src, err := tools.NewStatic(tools.Func(tools.Def{Name: "save_note", Description: "Save a note.", Risk: tools.RiskWrite},
		func(context.Context, json.RawMessage) (tools.Result, error) {
			*runs++
			return tools.Result{Content: "saved"}, nil
		}))
	if err != nil {
		t.Fatal(err)
	}
	return src
}

func TestWritesNeedApprovalAtTheTerminal(t *testing.T) {
	// No terminal: the write is rejected and never runs.
	h := newHarness(t)
	var runs int
	h.tools = writeTool(t, &runs)
	h.model.tool, h.model.args = "save_note", `{"text":"hi"}`
	code, out, errOut := h.run(context.Background(), "run", "save a note")
	if code != exitOK || runs != 0 || !strings.Contains(out, "approval was declined") {
		t.Fatalf("exit %d, runs %d\n%s%s", code, runs, out, errOut)
	}

	// At a terminal, "y" lets it run.
	h2 := newHarness(t)
	var runs2 int
	h2.tools = writeTool(t, &runs2)
	h2.model.tool, h2.model.args = "save_note", `{"text":"hi"}`
	h2.interactive, h2.stdin = true, "y\n"
	code, out, errOut = h2.run(context.Background(), "run", "save a note")
	if code != exitOK || runs2 != 1 || !strings.Contains(out, "saved") || !strings.Contains(errOut, "Allow it? [y/N]") {
		t.Fatalf("exit %d, runs %d\n%s%s", code, runs2, out, errOut)
	}
}

func TestRateLimitsAreWaitedOutVisibly(t *testing.T) {
	h := newHarness(t)
	h.model.rateLimited, h.model.retryAfter = 1, "1"
	code, out, errOut := h.run(context.Background(), "run", "task")
	if code != exitOK || !strings.Contains(out, "Pizza Tracker") {
		t.Fatalf("exit %d\n%s%s", code, out, errOut)
	}
	if !strings.Contains(errOut, "the provider said rate_limit; retrying in") {
		t.Errorf("the wait wasn't shown:\n%s", errOut)
	}
}

func TestAnUnavailableProviderLeavesTheSessionResumable(t *testing.T) {
	h := newHarness(t)
	// A wait longer than the CLI's 90 seconds: not retried, not failed.
	h.model.rateLimited, h.model.retryAfter = 1, "600"
	code, out, errOut := h.run(context.Background(), "run", "task")
	if code != exitLater || out != "" || !strings.Contains(errOut, "isn't available right now (rate_limit)") ||
		!strings.Contains(errOut, "try again later with: ardvane run --resume") || !strings.Contains(errOut, "injected rate limit") {
		t.Fatalf("exit %d\n%s%s", code, out, errOut)
	}
	id := sessionDirs(t, h.dir)[0]
	// Later, the provider is back.
	code, out, errOut = h.run(context.Background(), "run", "--resume", id)
	if code != exitOK || !strings.Contains(out, "Pizza Tracker") {
		t.Fatalf("resume: exit %d\n%s%s", code, out, errOut)
	}
}

func TestRetryPolicyWaitsOutFreeTierLimits(t *testing.T) {
	// Free tiers ask for waits of up to a minute (Gemini asked for 37s and
	// 58s in live testing); the engine's default gives up after 30s.
	p := retryPolicy()
	if p.MaxDelay < 60*time.Second || p.MaxAttempts < 3 || p.Budget < p.MaxAttempts {
		t.Errorf("retry policy %+v", p)
	}
}

func TestUsage(t *testing.T) {
	h := newHarness(t)
	for _, c := range []struct {
		args []string
		code int
		want string
	}{
		{nil, exitUsage, "Usage:"},
		{[]string{"nope"}, exitUsage, "unknown command"},
		{[]string{"run"}, exitUsage, "what should the agent do"},
		{[]string{"run", "--continue", "--resume", "x"}, exitUsage, "not both"},
		{[]string{"run", "--max-turns", "0", "task"}, exitUsage, "must be positive"},
		{[]string{"run", "--bogus"}, exitUsage, "flag provided but not defined"},
		{[]string{"run", "-h"}, exitOK, "-token-budget"},
		{[]string{"help"}, exitOK, "Usage:"},
		{[]string{"version"}, exitOK, "ardvane test"},
	} {
		code, out, errOut := h.run(context.Background(), c.args...)
		if code != c.code || !strings.Contains(out+errOut, c.want) {
			t.Errorf("%v: exit %d, want %d with %q\n%s%s", c.args, code, c.code, c.want, out, errOut)
		}
	}
}

func TestFindProject(t *testing.T) {
	home := t.TempDir()
	proj := filepath.Join(home, "code", "app")
	deep := filepath.Join(proj, "src", "pkg")
	os.MkdirAll(deep, 0o755)
	os.MkdirAll(filepath.Join(proj, dirName), 0o700)

	if p, _ := findProject(deep, home); p.root != proj {
		t.Errorf("found %s, want %s", p.root, proj)
	}
	other := filepath.Join(home, "elsewhere")
	os.MkdirAll(other, 0o755)
	if p, _ := findProject(other, home); p.root != other {
		t.Errorf("without .ardvane the start folder is the project; got %s", p.root)
	}
	// A stray ~/.ardvane doesn't capture folders below home.
	os.MkdirAll(filepath.Join(home, dirName), 0o700)
	if p, _ := findProject(other, home); p.root != other {
		t.Errorf("walked up into home: %s", p.root)
	}
	if p, _ := findProject(home, home); p.root != home {
		t.Errorf("in home itself: %s", p.root)
	}
}

func TestInstructionsAreCapped(t *testing.T) {
	dir := t.TempDir()
	p := project{root: dir, dir: filepath.Join(dir, dirName)}
	if p.instructions() != "" {
		t.Error("instructions without AGENTS.md")
	}
	write(t, dir, "AGENTS.md", strings.Repeat("x", maxInstructions+100))
	if got := p.instructions(); len(got) > maxInstructions+100 || !strings.Contains(got, "cut off") {
		t.Errorf("%d bytes", len(got))
	}
	// .ardvane/AGENTS.md wins.
	write(t, dir, filepath.Join(dirName, "AGENTS.md"), "harness-specific")
	if got := p.instructions(); got != "harness-specific" {
		t.Errorf("%q", got)
	}
}

func TestTerminalApprover(t *testing.T) {
	req := ardvane.ApprovalRequest{Call: llm.ToolCall{Name: "send_email", Arguments: json.RawMessage(`{"to":"a@example.com"}`)}, Risk: "write"}
	ctx := context.Background()

	var out bytes.Buffer
	d, err := newTerminalApprover(strings.NewReader("y\n"), &out, false).Approve(ctx, req)
	if err != nil || d.Verdict != ardvane.VerdictReject || !strings.Contains(d.Reason, "interactive") || out.Len() != 0 {
		t.Errorf("not interactive: %+v %v %q", d, err, out.String())
	}

	for input, want := range map[string]ardvane.Verdict{"y\n": ardvane.VerdictApprove, "YES\n": ardvane.VerdictApprove, "n\n": ardvane.VerdictReject, "\n": ardvane.VerdictReject, "": ardvane.VerdictReject} {
		out.Reset()
		d, err := newTerminalApprover(strings.NewReader(input), &out, true).Approve(ctx, req)
		if err != nil || d.Verdict != want {
			t.Errorf("input %q: %+v %v", input, d, err)
		}
		if !strings.Contains(out.String(), "send_email (write)") || !strings.Contains(out.String(), `"to":"a@example.com"`) {
			t.Errorf("prompt %q", out.String())
		}
	}

	// Two questions read two answers from one input.
	a := newTerminalApprover(strings.NewReader("y\nn\n"), io.Discard, true)
	d1, _ := a.Approve(ctx, req)
	d2, _ := a.Approve(ctx, req)
	if d1.Verdict != ardvane.VerdictApprove || d2.Verdict != ardvane.VerdictReject {
		t.Errorf("%s then %s", d1.Verdict, d2.Verdict)
	}

	// Cancelled while waiting for an answer.
	pr, pw := io.Pipe()
	defer pw.Close()
	cctx, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := newTerminalApprover(pr, io.Discard, true).Approve(cctx, req); err == nil {
		t.Error("a cancelled question returned a decision")
	}
}

func TestTitle(t *testing.T) {
	if got := title("  fix   the\n\tbug  "); got != "fix the bug" {
		t.Errorf("%q", got)
	}
	if got := title(strings.Repeat("ab", 50)); len([]rune(got)) != 60 || !strings.HasSuffix(got, "...") {
		t.Errorf("%q", got)
	}
}
