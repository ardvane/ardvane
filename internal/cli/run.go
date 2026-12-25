package cli

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/harnesscore/harnesscore"
	"github.com/harnesscore/harnesscore/llm"
	"github.com/harnesscore/harnesscore/llm/auto"
	"github.com/harnesscore/harnesscore/store/filestore"
	"github.com/harnesscore/harnesscore/tools"
	"github.com/harnesscore/harnesscore/tools/fstools"
)

// retryPolicy waits longer than the engine's default: free tiers ask for
// waits of up to a minute when a per-minute limit runs out, and a person at
// a terminal would rather wait than start over.
func retryPolicy() harnesscore.RetryPolicy {
	return harnesscore.RetryPolicy{MaxAttempts: 4, Budget: 20, BaseDelay: 2 * time.Second, MaxDelay: 90 * time.Second}
}

// Safe defaults for a run (principle 14): every one can be raised with a
// flag, none can be turned off.
const (
	defaultMaxTurns    = 30
	defaultTokenBudget = 1_000_000
	defaultTimeBudget  = 30 * time.Minute
	defaultToolBudget  = 200
)

type runFlags struct {
	cont        bool
	resume      string
	provider    string
	model       string
	maxTurns    int
	tokenBudget int
	timeBudget  time.Duration
}

func runCmd(ctx context.Context, args []string, env Env) int {
	var f runFlags
	fs := flag.NewFlagSet("harnesscore run", flag.ContinueOnError)
	fs.SetOutput(env.Stderr)
	fs.BoolVar(&f.cont, "continue", false, "continue the latest session: resume it if it was interrupted, or follow up on it with a new task")
	fs.StringVar(&f.resume, "resume", "", "continue the session with this ID (see harnesscore sessions)")
	fs.StringVar(&f.provider, "provider", "", "provider to use ("+strings.Join(auto.Names(), ", ")+")")
	fs.StringVar(&f.model, "model", "", "model to use (default: picked from the provider's list and tested)")
	fs.IntVar(&f.maxTurns, "max-turns", defaultMaxTurns, "most model calls in the run")
	fs.IntVar(&f.tokenBudget, "token-budget", defaultTokenBudget, "most tokens (input, output and cache) the run may use")
	fs.DurationVar(&f.timeBudget, "time-budget", defaultTimeBudget, "most time the run may spend running")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return exitOK
		}
		return exitUsage
	}
	task := strings.TrimSpace(strings.Join(fs.Args(), " "))
	switch {
	case f.cont && f.resume != "":
		fmt.Fprintln(env.Stderr, "harnesscore: use --continue or --resume, not both")
		return exitUsage
	case !f.cont && f.resume == "" && task == "":
		fmt.Fprintln(env.Stderr, "harnesscore: what should the agent do? usage: harnesscore run \"task\"")
		return exitUsage
	case f.maxTurns <= 0 || f.tokenBudget <= 0 || f.timeBudget <= 0:
		fmt.Fprintln(env.Stderr, "harnesscore: --max-turns, --token-budget and --time-budget must be positive")
		return exitUsage
	}
	r := &runner{env: env, flags: f, task: task}
	return r.run(ctx)
}

// runner carries one "harnesscore run".
type runner struct {
	env   Env
	flags runFlags
	task  string

	proj  project
	store *filestore.Store
}

func (r *runner) fail(format string, args ...any) int {
	fmt.Fprintf(r.env.Stderr, "harnesscore: "+format+"\n", args...)
	return exitFailed
}

func (r *runner) run(ctx context.Context) int {
	var err error
	if r.proj, err = findProject(r.env.Dir, r.env.Home); err != nil {
		return r.fail("%v", err)
	}
	if err := r.proj.ensure(); err != nil {
		return r.fail("%v", err)
	}
	if r.store, err = filestore.New(r.proj.sessionsDir()); err != nil {
		return r.fail("%v", err)
	}

	// Decide what this run is: a new session, a resume, or a follow-up.
	var (
		resume   bool
		prev     session
		messages []llm.Message
	)
	if r.flags.cont || r.flags.resume != "" {
		prev, err = r.pickSession(ctx)
		if err != nil {
			return r.fail("%v", err)
		}
		st := prev.State
		switch {
		case r.task == "" && st.Status.Done():
			return r.fail("session %s is %s, so there's nothing to resume. To follow up on it, give a task: harnesscore run --resume %s \"next task\"", prev.ID, st.Status, prev.ID)
		case r.task == "":
			resume = true
		case st.Status != harnesscore.StatusCompleted:
			return r.fail("session %s is %s, not completed: resume it first (harnesscore run --resume %s, without a task)", prev.ID, st.Status, prev.ID)
		default:
			messages = append(append([]llm.Message(nil), st.Messages...), llm.UserText(r.task))
		}
	}

	// The provider and model: a resumed or followed-up session keeps its
	// own unless the flags say otherwise.
	opts := append([]auto.Option{auto.WithGetenv(r.env.Getenv)}, r.env.Auto...)
	provider, model := r.flags.provider, r.flags.model
	if prev.ID != "" && provider == "" {
		provider = prev.Provider
		if model == "" {
			model = prev.State.Model
		}
	}
	if provider != "" {
		opts = append(opts, auto.WithProvider(provider))
	}
	if model != "" {
		opts = append(opts, auto.WithModel(model))
	}
	choice, err := auto.FromEnv(ctx, opts...)
	if err != nil {
		return r.fail("%v", err)
	}

	files, err := fstools.New(r.proj.root)
	if err != nil {
		return r.fail("%v", err)
	}
	defer files.Close()
	var src tools.Source = files
	if r.env.Tools != nil {
		src = tools.NewSet(files, r.env.Tools) // a name clash fails when tools are listed
	}

	id := prev.ID
	m := prev.meta
	if !resume {
		id = newSessionID(r.env.Now())
		m = meta{ID: id, Title: title(r.task), Provider: choice.Provider, Model: choice.Model, Parent: prev.ID, CreatedAt: r.env.Now().UTC()}
	}
	release, err := r.store.Lock(id)
	if errors.Is(err, filestore.ErrLocked) {
		return r.fail("session %s is running in another terminal", id)
	}
	if err != nil {
		return r.fail("%v", err)
	}
	defer release()
	dir := filepath.Join(r.proj.sessionsDir(), id)
	if !resume {
		if err := writeMeta(dir, m); err != nil {
			return r.fail("saving the session: %v", err)
		}
	}

	events, err := os.OpenFile(filepath.Join(dir, "events.jsonl"), os.O_WRONLY|os.O_APPEND|os.O_CREATE, 0o600)
	if err != nil {
		return r.fail("%v", err)
	}
	defer events.Close()
	logFile, err := os.OpenFile(filepath.Join(dir, "harnesscore.log"), os.O_WRONLY|os.O_APPEND|os.O_CREATE, 0o600)
	if err != nil {
		return r.fail("%v", err)
	}
	defer logFile.Close()

	engine, err := harnesscore.New(choice.Client, r.store,
		harnesscore.WithEvents(harnesscore.MultiSink(harnesscore.NewJSONLSink(events), newPrinter(r.env.Stderr))),
		harnesscore.WithLogger(slog.New(&noticeHandler{Handler: slog.NewTextHandler(logFile, nil), out: r.env.Stderr})),
		harnesscore.WithRetry(retryPolicy()),
		harnesscore.WithApprover(newTerminalApprover(r.env.Stdin, r.env.Stderr, r.env.Interactive)),
		// Writes need approval too, not only destructive calls.
		harnesscore.WithApprovalFor(tools.RiskWrite, tools.RiskDestructive),
		harnesscore.WithMaxTurns(r.flags.maxTurns),
		harnesscore.WithBudget(harnesscore.Budget{Tokens: r.flags.tokenBudget, WallTime: r.flags.timeBudget, ToolCalls: defaultToolBudget}),
	)
	if err != nil {
		return r.fail("%v", err)
	}

	verb := "starting"
	switch {
	case resume:
		verb = "resuming"
	case prev.ID != "":
		verb = "following up on " + prev.ID + " in"
	}
	fmt.Fprintf(r.env.Stderr, "harnesscore (experimental): %s session %s with %s / %s\n", verb, id, choice.Provider, choice.Model)

	var st harnesscore.State
	if resume {
		st, err = engine.Resume(ctx, id, src)
	} else {
		spec := harnesscore.RunSpec{RunID: id, Model: choice.Model, System: r.systemPrompt(ctx, src), Tools: src}
		if messages != nil {
			spec.Messages = messages
		} else {
			spec.Input = r.task
		}
		st, err = engine.Run(ctx, spec)
	}
	return r.report(id, st, err)
}

// pickSession returns the session --continue or --resume names.
func (r *runner) pickSession(ctx context.Context) (session, error) {
	if r.flags.resume != "" {
		dir := filepath.Join(r.proj.sessionsDir(), r.flags.resume)
		m, err := readMeta(dir)
		if err != nil {
			return session{}, fmt.Errorf("no session %q in %s (see harnesscore sessions)", r.flags.resume, r.proj.root)
		}
		cp, err := r.store.Load(ctx, r.flags.resume)
		if err != nil {
			return session{}, fmt.Errorf("session %s has no saved state: %v", r.flags.resume, err)
		}
		return session{meta: m, State: cp.State}, nil
	}
	list, err := listSessions(ctx, r.proj.sessionsDir(), r.store)
	if err != nil {
		return session{}, err
	}
	if len(list) == 0 {
		return session{}, fmt.Errorf("no sessions in %s yet; start one with: harnesscore run \"task\"", r.proj.root)
	}
	return list[0], nil
}

// systemPrompt tells the model where it is and what the project holds at
// the top level, so it reads files that exist instead of guessing names.
func (r *runner) systemPrompt(ctx context.Context, src tools.Source) string {
	var b strings.Builder
	b.WriteString("You are harnesscore, an assistant working on a project folder.\n" +
		"Use the tools to read the project's files before answering questions about it, and don't guess what a file says " +
		"or which files exist. Paths are relative to the project folder: \".\" is the folder itself. " +
		"You can't change files or run commands. Answer clearly and concisely.")
	listing, err := src.Call(ctx, tools.Request{Call: llm.ToolCall{ID: "init", Name: "list_dir", Arguments: []byte(`{"path":"."}`)}})
	if err == nil && !listing.IsError {
		b.WriteString("\n\nThe project folder contains:\n" + strings.TrimSpace(listing.Content))
	}
	if text := r.proj.instructions(); text != "" {
		b.WriteString("\n\nThe project's own instructions (AGENTS.md):\n\n" + text)
	}
	return b.String()
}

// report prints the outcome and returns the exit code.
func (r *runner) report(id string, st harnesscore.State, err error) int {
	var re *harnesscore.RunError
	switch {
	case err == nil:
		fmt.Fprintln(r.env.Stdout, st.Output)
		fmt.Fprintf(r.env.Stderr, "harnesscore: done in %d turns, %d tool calls, %d tokens. Follow up with: harnesscore run --continue \"...\"\n",
			st.Turns, st.ToolCalls, st.Usage.InputTokens+st.Usage.OutputTokens+st.Usage.CacheReadTokens+st.Usage.CacheWriteTokens)
		return exitOK
	case errors.Is(err, harnesscore.ErrProviderUnavailable):
		detail := err.Error()
		var le *llm.Error
		if errors.As(err, &le) {
			detail = le.Error()
		}
		fmt.Fprintf(r.env.Stderr, "harnesscore: the provider isn't available right now (%s). The session is saved; try again later with: harnesscore run --resume %s\n  %s\n",
			llm.KindOf(err), id, detail)
		return exitLater
	case errors.Is(err, harnesscore.ErrSuspended):
		fmt.Fprintf(r.env.Stderr, "harnesscore: session %s is waiting for an approval. Run it in an interactive terminal: harnesscore run --resume %s\n", id, id)
		return exitSuspended
	case errors.As(err, &re):
		fmt.Fprintf(r.env.Stderr, "harnesscore: the run failed (%s): %s\n", re.Kind, re.Message)
		return exitFailed
	case st.Status == harnesscore.StatusCancelled:
		fmt.Fprintf(r.env.Stderr, "\nharnesscore: stopped. Pick up where it left off with: harnesscore run --resume %s\n", id)
		return exitCancelled
	default:
		// Not saved as failed (for example, a checkpoint couldn't be
		// written): the run can be resumed.
		fmt.Fprintf(r.env.Stderr, "harnesscore: the run stopped: %v\nTry again with: harnesscore run --resume %s\n", err, id)
		return exitFailed
	}
}

// noticeHandler writes the engine's log to the session's log file and also
// tells the person at the terminal when a model call is waiting to be
// retried, so a minute's wait for a rate limit isn't a silent hang.
type noticeHandler struct {
	slog.Handler
	out io.Writer
}

func (h *noticeHandler) Handle(ctx context.Context, rec slog.Record) error {
	if rec.Message == "harnesscore: retrying model call" {
		var wait time.Duration
		var kind string
		rec.Attrs(func(a slog.Attr) bool {
			switch a.Key {
			case "wait":
				wait, _ = a.Value.Any().(time.Duration)
			case "error":
				if err, ok := a.Value.Any().(error); ok {
					kind = string(llm.KindOf(err))
				}
			}
			return true
		})
		fmt.Fprintf(h.out, "  (the provider said %s; retrying in %s)\n", kind, wait.Round(time.Second))
	}
	return h.Handler.Handle(ctx, rec)
}

func (h *noticeHandler) WithAttrs(attrs []slog.Attr) slog.Handler {
	return &noticeHandler{Handler: h.Handler.WithAttrs(attrs), out: h.out}
}

func (h *noticeHandler) WithGroup(name string) slog.Handler {
	return &noticeHandler{Handler: h.Handler.WithGroup(name), out: h.out}
}

// printer shows the run's progress on the terminal. Events carry no
// content, so it shows what happens, not what was said.
type printer struct {
	mu  sync.Mutex
	out io.Writer
}

func newPrinter(out io.Writer) *printer { return &printer{out: out} }

func (p *printer) Publish(e harnesscore.Event) {
	p.mu.Lock()
	defer p.mu.Unlock()
	switch e.Type {
	case harnesscore.EventToolCall:
		line := "  > " + e.Tool.Name
		switch {
		case e.Tool.InDoubt:
			line += " (cut off by a crash; not run again)"
		case e.Tool.Replayed:
			line += " (from the session's record)"
		case e.Tool.IsError || e.Tool.Error != "":
			line += " (error)"
		}
		fmt.Fprintln(p.out, line)
	case harnesscore.EventLLMCall:
		// A failed call ends the run, and report says why.
		if e.LLM.Error == "" && e.LLM.Attempts > 1 {
			fmt.Fprintf(p.out, "  (model call needed %d attempts)\n", e.LLM.Attempts)
		}
	case harnesscore.EventStuckWarning:
		fmt.Fprintf(p.out, "  ! the model repeated the same calls %d times; it has been told to change course\n", e.Stuck.Repeats)
	case harnesscore.EventStageStarted:
		fmt.Fprintf(p.out, "  [%s]\n", e.Stage)
	}
}
