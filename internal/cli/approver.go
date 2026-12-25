package cli

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"strings"
	"sync"

	"github.com/harnesscore/harnesscore"
)

// terminalApprover asks the person at the terminal whether a risky tool
// call may run. Without a terminal it rejects every call: no one asked
// means no.
type terminalApprover struct {
	interactive bool
	out         io.Writer

	mu    sync.Mutex // one question at a time
	lines chan string
}

func newTerminalApprover(in io.Reader, out io.Writer, interactive bool) *terminalApprover {
	a := &terminalApprover{interactive: interactive, out: out}
	if interactive {
		// One reader for the whole process, so an abandoned question (the
		// run was cancelled) doesn't leave a second reader on stdin.
		a.lines = make(chan string)
		go func() {
			sc := bufio.NewScanner(in)
			for sc.Scan() {
				a.lines <- sc.Text()
			}
			close(a.lines)
		}()
	}
	return a
}

const maxShownArgs = 800

func (a *terminalApprover) Approve(ctx context.Context, req harnesscore.ApprovalRequest) (harnesscore.Decision, error) {
	if !a.interactive {
		return harnesscore.Decision{
			Verdict: harnesscore.VerdictReject, By: "harnesscore-cli",
			Reason: "no one could be asked: harnesscore isn't running in an interactive terminal",
		}, nil
	}
	a.mu.Lock()
	defer a.mu.Unlock()

	args := strings.TrimSpace(string(req.Call.Arguments))
	if r := []rune(args); len(r) > maxShownArgs {
		args = string(r[:maxShownArgs]) + "..."
	}
	fmt.Fprintf(a.out, "\nThe agent wants to run %s (%s).\n  arguments: %s\nAllow it? [y/N] ", req.Call.Name, req.Risk, args)

	select {
	case <-ctx.Done():
		fmt.Fprintln(a.out)
		return harnesscore.Decision{}, context.Cause(ctx)
	case line, ok := <-a.lines:
		answer := strings.ToLower(strings.TrimSpace(line))
		if ok && (answer == "y" || answer == "yes") {
			return harnesscore.Decision{Verdict: harnesscore.VerdictApprove, By: "terminal"}, nil
		}
		reason := "declined at the terminal"
		if !ok {
			reason = "no answer: the terminal's input was closed"
		}
		return harnesscore.Decision{Verdict: harnesscore.VerdictReject, By: "terminal", Reason: reason}, nil
	}
}
