package main

import (
	"context"
	"fmt"
	"regexp"
	"strings"
	"time"

	"github.com/harnesscore/harnesscore"
	"github.com/harnesscore/harnesscore/llm"
	"github.com/harnesscore/harnesscore/store/memstore"
	"github.com/harnesscore/harnesscore/tools"
)

const systemPrompt = `You are the customer support agent for Lumen Supplies, an online shop for desk and office goods.

How you work:
- Before discussing any order, find the customer with find_customer, using the email address they gave. If they gave none, ask for it.
- Only discuss the customer's own orders. Never reveal anything about other customers.
- Refunds go through refund_order. The tool enforces the refund policy: if it refuses, explain the reason to the customer. Don't retry with other numbers to get around it.
- Refunds and emails need a staff member's approval. If one is declined, tell the customer a team member will review the request; don't promise anything else.
- Only send an email if the customer asks for one.
- Never guess order details: look them up.`

const reportPrompt = `Now write your reply to the customer. Be friendly and concise (under 120 words). Say exactly what was done and what wasn't, with amounts. Don't include internal IDs such as customer IDs. Sign it "Lumen Supplies support".`

// limits caps what handling one ticket may spend.
func limits() harnesscore.Budget {
	return harnesscore.Budget{Tokens: 150_000, WallTime: 3 * time.Minute, ToolCalls: 25}
}

// replyPolicy checks the reply before the customer gets it: no internal
// customer IDs, no other customer's email address, the sign-off, and a
// sensible length. A rejected reply goes back to the model with the reason.
func (s *shop) replyPolicy(ticket string) harnesscore.Validator {
	internalID := regexp.MustCompile(`\bcus_\d+`)
	return harnesscore.ValidatorFunc(func(_ context.Context, req harnesscore.ValidationRequest) (harnesscore.Validation, error) {
		reply := req.Output
		if id := internalID.FindString(reply); id != "" {
			return harnesscore.Validation{Feedback: fmt.Sprintf("the reply contains the internal customer ID %s; leave internal IDs out", id)}, nil
		}
		s.mu.Lock()
		defer s.mu.Unlock()
		for _, c := range s.customers {
			if strings.Contains(strings.ToLower(reply), strings.ToLower(c.Email)) && !strings.Contains(strings.ToLower(ticket), strings.ToLower(c.Email)) {
				return harnesscore.Validation{Feedback: "the reply contains another customer's email address; never share other customers' details"}, nil
			}
		}
		if !strings.Contains(reply, "Lumen Supplies support") {
			return harnesscore.Validation{Feedback: `sign the reply "Lumen Supplies support"`}, nil
		}
		if len(reply) > 1500 {
			return harnesscore.Validation{Feedback: "the reply is too long; keep it under 120 words"}, nil
		}
		return harnesscore.Validation{OK: true}, nil
	})
}

// handleTicket runs the support agent on one customer message.
func handleTicket(ctx context.Context, client llm.Client, model, ticket string, s *shop, approver harnesscore.Approver, events harnesscore.EventSink, extra ...harnesscore.Option) (harnesscore.State, error) {
	src, err := s.tools()
	if err != nil {
		return harnesscore.State{}, err
	}
	opts := append([]harnesscore.Option{
		harnesscore.WithApprover(approver),
		// Refunds (destructive) and emails (write) both need a person's OK.
		harnesscore.WithApprovalFor(tools.RiskWrite, tools.RiskDestructive),
		harnesscore.WithValidator(s.replyPolicy(ticket)),
		harnesscore.WithBudget(limits()),
		harnesscore.WithMaxTurns(20),
	}, extra...)
	if events != nil {
		opts = append(opts, harnesscore.WithEvents(events))
	}
	engine, err := harnesscore.New(client, memstore.New(), opts...)
	if err != nil {
		return harnesscore.State{}, err
	}
	return engine.Run(ctx, harnesscore.RunSpec{
		Model: model, System: systemPrompt, Input: ticket, Tools: src, ReportPrompt: reportPrompt,
	})
}
