package main

import (
	"context"
	"fmt"
	"regexp"
	"strings"
	"time"

	"github.com/ardvane/ardvane"
	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/store/memstore"
	"github.com/ardvane/ardvane/tools"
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
func limits() ardvane.Budget {
	return ardvane.Budget{Tokens: 150_000, WallTime: 3 * time.Minute, ToolCalls: 25}
}

// replyPolicy checks the reply before the customer gets it: no internal
// customer IDs, no other customer's email address, the sign-off, and a
// sensible length. A rejected reply goes back to the model with the reason.
func (s *shop) replyPolicy(ticket string) ardvane.Validator {
	internalID := regexp.MustCompile(`\bcus_\d+`)
	return ardvane.ValidatorFunc(func(_ context.Context, req ardvane.ValidationRequest) (ardvane.Validation, error) {
		reply := req.Output
		if id := internalID.FindString(reply); id != "" {
			return ardvane.Validation{Feedback: fmt.Sprintf("the reply contains the internal customer ID %s; leave internal IDs out", id)}, nil
		}
		s.mu.Lock()
		defer s.mu.Unlock()
		for _, c := range s.customers {
			if strings.Contains(strings.ToLower(reply), strings.ToLower(c.Email)) && !strings.Contains(strings.ToLower(ticket), strings.ToLower(c.Email)) {
				return ardvane.Validation{Feedback: "the reply contains another customer's email address; never share other customers' details"}, nil
			}
		}
		if !strings.Contains(reply, "Lumen Supplies support") {
			return ardvane.Validation{Feedback: `sign the reply "Lumen Supplies support"`}, nil
		}
		if len(reply) > 1500 {
			return ardvane.Validation{Feedback: "the reply is too long; keep it under 120 words"}, nil
		}
		return ardvane.Validation{OK: true}, nil
	})
}

// handleTicket runs the support agent on one customer message. store keeps
// the run (nil: in memory); a file store's journal is a replayable
// recording.
func handleTicket(ctx context.Context, client llm.Client, model, ticket string, s *shop, approver ardvane.Approver, events ardvane.EventSink, store ardvane.Store, extra ...ardvane.Option) (ardvane.State, error) {
	src, err := s.tools()
	if err != nil {
		return ardvane.State{}, err
	}
	opts := append([]ardvane.Option{
		ardvane.WithApprover(approver),
		// Refunds (destructive) and emails (write) both need a person's OK.
		ardvane.WithApprovalFor(tools.RiskWrite, tools.RiskDestructive),
		ardvane.WithValidator(s.replyPolicy(ticket)),
		ardvane.WithBudget(limits()),
		ardvane.WithMaxTurns(20),
	}, extra...)
	if events != nil {
		opts = append(opts, ardvane.WithEvents(events))
	}
	if store == nil {
		store = memstore.New()
	}
	engine, err := ardvane.New(client, store, opts...)
	if err != nil {
		return ardvane.State{}, err
	}
	return engine.Run(ctx, ardvane.RunSpec{
		Model: model, System: systemPrompt, Input: ticket, Tools: src, ReportPrompt: reportPrompt,
	})
}
