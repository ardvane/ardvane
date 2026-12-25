// Support-agent is a customer support agent for an invented online shop,
// built on harnesscore. It shows the parts working together on one task:
// read tools, a refund that needs approval and can never be paid twice
// (idempotency keys), an email that needs approval, business rules enforced
// by the tools, a reply policy checked by a validator, a report stage that
// writes the customer's reply, and a budget.
//
// All customers and orders are made up. Run it with any provider:
//
//	export GEMINI_API_KEY=...   # or another provider's key, or run Ollama
//	go run ./examples/support-agent "Hi, I'm maya.okafor@example.com. My desk lamp arrived broken. Can I get a refund?"
//
// Refunds and emails are approved at the terminal (-approve=ask, the
// default); -approve=yes or -approve=no decide without asking.
package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/harnesscore/harnesscore"
	"github.com/harnesscore/harnesscore/llm/auto"
)

const defaultTicket = "Hi, I'm maya.okafor@example.com. The brass desk lamp I ordered arrived broken. Can I get a refund?"

func main() {
	approve := flag.String("approve", "ask", "how refunds and emails are approved: ask, yes or no")
	flag.Parse()
	code := run(context.Background(), strings.Join(flag.Args(), " "), *approve, os.Stdin, os.Stdout, os.Stderr, auto.WithGetenv(os.Getenv))
	os.Exit(code)
}

func run(ctx context.Context, ticket, approve string, in io.Reader, out, errOut io.Writer, opts ...auto.Option) int {
	if ticket == "" {
		ticket = defaultTicket
	}
	approver, err := newApprover(approve, in, errOut)
	if err != nil {
		fmt.Fprintln(errOut, err)
		return 2
	}
	choice, err := auto.FromEnv(ctx, opts...)
	if err != nil {
		fmt.Fprintln(errOut, err)
		return 1
	}
	fmt.Fprintf(errOut, "support agent on %s / %s\nticket: %s\n", choice.Provider, choice.Model, ticket)

	s := newShop(time.Now())
	st, err := handleTicket(ctx, choice.Client, choice.Model, ticket, s, approver, progress(errOut))
	if err != nil {
		fmt.Fprintf(errOut, "the agent stopped: %v\n", err)
		return 1
	}
	fmt.Fprintf(out, "\n%s\n\n", st.Output)
	s.mu.Lock()
	defer s.mu.Unlock()
	fmt.Fprintf(errOut, "refunds paid: %d, emails sent: %d, turns: %d, tool calls: %d, tokens: %d\n",
		len(s.refunds), len(s.emails), st.Turns, st.ToolCalls, st.Usage.InputTokens+st.Usage.OutputTokens)
	for _, r := range s.refunds {
		fmt.Fprintf(errOut, "  refund %s for %s: %s\n", money(r.AmountCents), r.OrderID, r.Reason)
	}
	return 0
}

// newApprover returns the approver for -approve.
func newApprover(mode string, in io.Reader, out io.Writer) (harnesscore.Approver, error) {
	decide := func(v harnesscore.Verdict, by string) harnesscore.Approver {
		return harnesscore.ApproverFunc(func(context.Context, harnesscore.ApprovalRequest) (harnesscore.Decision, error) {
			return harnesscore.Decision{Verdict: v, By: by, Reason: "declined by the operator"}, nil
		})
	}
	switch mode {
	case "yes":
		return decide(harnesscore.VerdictApprove, "-approve=yes"), nil
	case "no":
		return decide(harnesscore.VerdictReject, "-approve=no"), nil
	case "ask":
		lines := bufio.NewScanner(in)
		var mu sync.Mutex
		return harnesscore.ApproverFunc(func(_ context.Context, req harnesscore.ApprovalRequest) (harnesscore.Decision, error) {
			mu.Lock()
			defer mu.Unlock()
			fmt.Fprintf(out, "\napprove %s %s? [y/N] ", req.Call.Name, req.Call.Arguments)
			if lines.Scan() && strings.EqualFold(strings.TrimSpace(lines.Text()), "y") {
				return harnesscore.Decision{Verdict: harnesscore.VerdictApprove, By: "operator"}, nil
			}
			return harnesscore.Decision{Verdict: harnesscore.VerdictReject, By: "operator", Reason: "declined by the operator"}, nil
		}), nil
	default:
		return nil, fmt.Errorf("-approve must be ask, yes or no, not %q", mode)
	}
}

// progress prints what the agent does as it happens.
func progress(out io.Writer) harnesscore.EventSink {
	var mu sync.Mutex
	return harnesscore.SinkFunc(func(e harnesscore.Event) {
		mu.Lock()
		defer mu.Unlock()
		switch e.Type {
		case harnesscore.EventToolCall:
			mark := ""
			if e.Tool.IsError {
				mark = " (refused)"
			}
			fmt.Fprintf(out, "  > %s%s\n", e.Tool.Name, mark)
		case harnesscore.EventApprovalDecided:
			fmt.Fprintf(out, "  ! %s: %s by %s\n", e.Approval.Name, e.Approval.Verdict, e.Approval.By)
		case harnesscore.EventValidated:
			if !e.Validation.OK {
				fmt.Fprintln(out, "  ! the reply broke the reply policy and was sent back")
			}
		case harnesscore.EventStageStarted:
			fmt.Fprintf(out, "  [%s]\n", e.Stage)
		}
	})
}
