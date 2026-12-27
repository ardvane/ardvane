// Package cli is the ardvane command (experimental): run an agent on
// the project in the working directory, with sessions kept in
// .ardvane/sessions so a run can be continued or resumed.
package cli

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/ardvane/ardvane/llm/auto"
	"github.com/ardvane/ardvane/store/filestore"
	"github.com/ardvane/ardvane/tools"
)

// Exit codes.
const (
	exitOK        = 0
	exitFailed    = 1   // the run failed, or the command couldn't do its job
	exitUsage     = 2   // bad command line
	exitSuspended = 3   // the run is waiting for an approval
	exitLater     = 4   // the provider is unavailable for now; the run is saved and resumable
	exitCancelled = 130 // stopped with Ctrl-C; resumable
)

// Env is everything the command takes from its surroundings, so tests can
// supply their own.
type Env struct {
	Stdin          io.Reader
	Stdout, Stderr io.Writer
	Getenv         func(string) string
	Dir            string // the working directory
	Home           string // the user's home folder
	Interactive    bool   // stdin is a terminal a person can answer at
	Now            func() time.Time
	// Auto adds options for picking the provider (tests point it at fakes).
	Auto []auto.Option
	// Version is printed by "ardvane version".
	Version string
	// Tools are offered alongside the file tools (tests use it; later, MCP
	// servers from the project's config).
	Tools tools.Source
}

const usage = `ardvane (experimental): an agent for the project in this folder

Usage:
  ardvane run [flags] "task"     start a session
  ardvane run --continue         resume the latest session if it was interrupted
  ardvane run --continue "task"  follow up on the latest finished session
  ardvane run --resume ID [...]  the same, for a given session
  ardvane sessions               list this project's sessions
  ardvane eval [scenarios...]    measure the agent on eval scenarios (default: the built-in suite)
  ardvane version

The provider comes from the environment: ANTHROPIC_API_KEY, OPENAI_API_KEY,
GEMINI_API_KEY, DEEPSEEK_API_KEY or DASHSCOPE_API_KEY, or a running Ollama.
Set ARDVANE_PROVIDER or ARDVANE_MODEL (or the flags) to choose.
ARDVANE_FALLBACK=model,... adds backups for when the model fails;
ARDVANE_CASCADE=model,... adds stronger models asked only when a reply
fails basic checks. Entries are [provider:]model.

The agent can read the project's files (not .env files, keys, .git or
.ardvane). It can't change files or run commands yet.

Run "ardvane run -h" for the run flags.
`

// Main runs the command and returns its exit code.
func Main(ctx context.Context, args []string, env Env) int {
	if env.Now == nil {
		env.Now = time.Now
	}
	if len(args) == 0 {
		fmt.Fprint(env.Stderr, usage)
		return exitUsage
	}
	switch args[0] {
	case "run":
		return runCmd(ctx, args[1:], env)
	case "sessions":
		return sessionsCmd(ctx, args[1:], env)
	case "eval":
		return evalCmd(ctx, args[1:], env)
	case "version", "--version":
		fmt.Fprintf(env.Stdout, "ardvane %s\n", env.Version)
		return exitOK
	case "help", "-h", "--help":
		fmt.Fprint(env.Stdout, usage)
		return exitOK
	default:
		fmt.Fprintf(env.Stderr, "ardvane: unknown command %q\n\n%s", args[0], usage)
		return exitUsage
	}
}

func sessionsCmd(ctx context.Context, args []string, env Env) int {
	if len(args) > 1 || (len(args) == 1 && args[0] != "ls") {
		fmt.Fprintln(env.Stderr, "usage: ardvane sessions [ls]")
		return exitUsage
	}
	proj, err := findProject(env.Dir, env.Home)
	if err != nil {
		fmt.Fprintf(env.Stderr, "ardvane: %v\n", err)
		return exitFailed
	}
	// Looking must not create anything: no sessions folder, no sessions.
	if _, err := os.Stat(proj.sessionsDir()); errors.Is(err, fs.ErrNotExist) {
		fmt.Fprintf(env.Stdout, "No sessions in %s yet. Start one with: ardvane run \"task\"\n", proj.root)
		return exitOK
	}
	store, err := filestore.New(proj.sessionsDir())
	if err != nil {
		fmt.Fprintf(env.Stderr, "ardvane: %v\n", err)
		return exitFailed
	}
	list, err := listSessions(ctx, proj.sessionsDir(), store)
	if err != nil {
		fmt.Fprintf(env.Stderr, "ardvane: %v\n", err)
		return exitFailed
	}
	if len(list) == 0 {
		fmt.Fprintf(env.Stdout, "No sessions in %s yet. Start one with: ardvane run \"task\"\n", proj.root)
		return exitOK
	}
	tw := tabwriter.NewWriter(env.Stdout, 0, 4, 2, ' ', 0)
	fmt.Fprintln(tw, "ID\tSTATUS\tUPDATED\tMODEL\tTITLE")
	for _, s := range list {
		status := string(s.State.Status)
		if s.State.Error != nil {
			status += " (" + string(s.State.Error.Kind) + ")"
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\n", s.ID, status, s.State.UpdatedAt.Local().Format("2006-01-02 15:04"),
			s.Provider+"/"+s.Model, strings.ReplaceAll(s.Title, "\t", " "))
	}
	tw.Flush()
	return exitOK
}
