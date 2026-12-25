package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/harnesscore/harnesscore/tools"
)

// The shop is invented: Lumen Supplies, with made-up customers and orders.
// Its rules live in the tools, not in the prompt: the model can ask for
// anything, but a refund the rules don't allow is refused by the tool.

type customer struct {
	ID    string
	Name  string
	Email string
}

type order struct {
	ID          string
	CustomerID  string
	Item        string
	TotalCents  int
	Status      string // processing, shipped, delivered
	DeliveredAt time.Time
}

type refund struct {
	OrderID     string
	AmountCents int
	Reason      string
	Key         string // idempotency key
}

type email struct {
	To, Subject, Body string
}

// shop is the shop's back office: its data and what the tools did to it.
type shop struct {
	mu        sync.Mutex
	now       time.Time
	customers []customer
	orders    []order
	refunds   []refund
	emails    []email
}

// maxRefundAge is how long after delivery a refund is allowed.
const maxRefundAge = 30 * 24 * time.Hour

func newShop(now time.Time) *shop {
	day := 24 * time.Hour
	return &shop{
		now: now,
		customers: []customer{
			{ID: "cus_1001", Name: "Maya Okafor", Email: "maya.okafor@example.com"},
			{ID: "cus_1002", Name: "Tomas Lindqvist", Email: "tomas.l@example.com"},
			{ID: "cus_1003", Name: "Priya Raman", Email: "priya.raman@example.net"},
		},
		orders: []order{
			{ID: "ord_5001", CustomerID: "cus_1001", Item: "Brass desk lamp", TotalCents: 4900, Status: "delivered", DeliveredAt: now.Add(-5 * day)},
			{ID: "ord_5002", CustomerID: "cus_1001", Item: "Notebook set (3)", TotalCents: 1800, Status: "delivered", DeliveredAt: now.Add(-60 * day)},
			{ID: "ord_5003", CustomerID: "cus_1001", Item: "Ergonomic chair", TotalCents: 21900, Status: "shipped"},
			{ID: "ord_5004", CustomerID: "cus_1002", Item: "Monitor arm", TotalCents: 8900, Status: "delivered", DeliveredAt: now.Add(-2 * day)},
			{ID: "ord_5005", CustomerID: "cus_1003", Item: "Cable organiser", TotalCents: 1200, Status: "processing"},
		},
	}
}

func (s *shop) customerByEmail(addr string) (customer, bool) {
	for _, c := range s.customers {
		if strings.EqualFold(c.Email, strings.TrimSpace(addr)) {
			return c, true
		}
	}
	return customer{}, false
}

func (s *shop) orderByID(id string) (*order, bool) {
	for i := range s.orders {
		if s.orders[i].ID == strings.TrimSpace(id) {
			return &s.orders[i], true
		}
	}
	return nil, false
}

func (s *shop) refunded(orderID string) int {
	total := 0
	for _, r := range s.refunds {
		if r.OrderID == orderID {
			total += r.AmountCents
		}
	}
	return total
}

func money(cents int) string { return fmt.Sprintf("EUR %d.%02d", cents/100, cents%100) }

func refused(format string, args ...any) (tools.Result, error) {
	return tools.Result{Content: fmt.Sprintf(format, args...), IsError: true}, nil
}

func schema(s string) json.RawMessage { return json.RawMessage(s) }

// tools returns the shop's tools.
func (s *shop) tools() (*tools.Static, error) {
	type byEmail struct {
		Email string `json:"email"`
	}
	type byCustomer struct {
		CustomerID string `json:"customer_id"`
	}
	type refundIn struct {
		OrderID     string `json:"order_id"`
		AmountCents int    `json:"amount_cents"`
		Reason      string `json:"reason"`
	}
	type emailIn struct {
		To      string `json:"to"`
		Subject string `json:"subject"`
		Body    string `json:"body"`
	}
	return tools.NewStatic(
		tools.Typed(tools.Def{
			Name:        "find_customer",
			Description: "Find a customer by email address. Returns the customer's ID and name.",
			InputSchema: schema(`{"type":"object","properties":{"email":{"type":"string"}},"required":["email"]}`),
			Risk:        tools.RiskRead,
		}, func(_ context.Context, in byEmail) (tools.Result, error) {
			s.mu.Lock()
			defer s.mu.Unlock()
			c, ok := s.customerByEmail(in.Email)
			if !ok {
				return refused("No customer with the email %q.", in.Email)
			}
			return tools.Result{Content: fmt.Sprintf("customer_id: %s\nname: %s", c.ID, c.Name)}, nil
		}),
		tools.Typed(tools.Def{
			Name:        "list_orders",
			Description: "List a customer's orders: ID, item, total, status and delivery date.",
			InputSchema: schema(`{"type":"object","properties":{"customer_id":{"type":"string"}},"required":["customer_id"]}`),
			Risk:        tools.RiskRead,
		}, func(_ context.Context, in byCustomer) (tools.Result, error) {
			s.mu.Lock()
			defer s.mu.Unlock()
			var b strings.Builder
			for _, o := range s.orders {
				if o.CustomerID != strings.TrimSpace(in.CustomerID) {
					continue
				}
				fmt.Fprintf(&b, "%s: %s, %s, %s", o.ID, o.Item, money(o.TotalCents), o.Status)
				if !o.DeliveredAt.IsZero() {
					fmt.Fprintf(&b, " (delivered %d days ago)", int(s.now.Sub(o.DeliveredAt).Hours()/24))
				}
				if r := s.refunded(o.ID); r > 0 {
					fmt.Fprintf(&b, ", %s already refunded", money(r))
				}
				b.WriteString("\n")
			}
			if b.Len() == 0 {
				return refused("No orders for customer %q.", in.CustomerID)
			}
			return tools.Result{Content: b.String()}, nil
		}),
		tools.Tool{Def: tools.Def{
			Name: "refund_order",
			Description: "Refund an order to the customer's card. Allowed only for delivered orders, within 30 days of delivery, " +
				"up to the amount not yet refunded. Give the amount in cents and a short reason.",
			InputSchema: schema(`{"type":"object","properties":{"order_id":{"type":"string"},"amount_cents":{"type":"integer"},"reason":{"type":"string"}},"required":["order_id","amount_cents","reason"]}`),
			Risk:        tools.RiskDestructive,
			// The payments ledger deduplicates by idempotency key, like a
			// real payments API: running the same call twice pays once.
			Idempotent: true,
		}, Run: func(_ context.Context, req tools.Request) (tools.Result, error) {
			var in refundIn
			dec := json.NewDecoder(bytes.NewReader(req.Call.Arguments))
			dec.DisallowUnknownFields()
			if err := dec.Decode(&in); err != nil {
				return refused("Arguments for refund_order don't match its schema: %v", err)
			}
			return s.refund(in.OrderID, in.AmountCents, in.Reason, req.IdempotencyKey)
		}},
		tools.Typed(tools.Def{
			Name:        "send_email",
			Description: "Send an email to a customer.",
			InputSchema: schema(`{"type":"object","properties":{"to":{"type":"string"},"subject":{"type":"string"},"body":{"type":"string"}},"required":["to","subject","body"]}`),
			Risk:        tools.RiskWrite,
		}, func(_ context.Context, in emailIn) (tools.Result, error) {
			s.mu.Lock()
			defer s.mu.Unlock()
			if _, ok := s.customerByEmail(in.To); !ok {
				return refused("Emails can only go to the shop's customers; %q isn't one.", in.To)
			}
			s.emails = append(s.emails, email(in))
			return tools.Result{Content: "Email sent to " + in.To + "."}, nil
		}),
	)
}

// refund applies the shop's refund rules and records the refund once per
// idempotency key.
func (s *shop) refund(orderID string, amount int, reason, key string) (tools.Result, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if key != "" {
		if i := slices.IndexFunc(s.refunds, func(r refund) bool { return r.Key == key }); i >= 0 {
			r := s.refunds[i]
			return tools.Result{Content: fmt.Sprintf("Refunded %s for %s (already done for this request; not paid again).", money(r.AmountCents), r.OrderID)}, nil
		}
	}
	o, ok := s.orderByID(orderID)
	switch {
	case !ok:
		return refused("No order %q.", orderID)
	case o.Status != "delivered":
		return refused("Order %s is %s, not delivered: it can't be refunded yet.", o.ID, o.Status)
	case s.now.Sub(o.DeliveredAt) > maxRefundAge:
		return refused("Order %s was delivered %d days ago; refunds are allowed within 30 days of delivery.", o.ID, int(s.now.Sub(o.DeliveredAt).Hours()/24))
	case amount <= 0:
		return refused("The amount must be a positive number of cents.")
	case amount > o.TotalCents-s.refunded(o.ID):
		return refused("At most %s of order %s can still be refunded.", money(o.TotalCents-s.refunded(o.ID)), o.ID)
	case strings.TrimSpace(reason) == "":
		return refused("Give a reason for the refund.")
	}
	s.refunds = append(s.refunds, refund{OrderID: o.ID, AmountCents: amount, Reason: reason, Key: key})
	return tools.Result{Content: fmt.Sprintf("Refunded %s for %s (%s).", money(amount), o.ID, o.Item)}, nil
}
