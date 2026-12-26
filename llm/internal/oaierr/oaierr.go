// Package oaierr decodes the error bodies of OpenAI-style APIs (Chat
// Completions and Responses, from OpenAI and the servers that copy them),
// so both adapters classify failures the same way.
package oaierr

import (
	"encoding/json"
	"net/http"
	"strings"
	"time"

	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/llm/internal/httpx"
)

// Decode turns a non-200 response into an *llm.Error.
func Decode(provider string, resp httpx.Response) *llm.Error {
	e := &llm.Error{
		Provider:   provider,
		Status:     resp.Status,
		Kind:       httpx.KindForStatus(resp.Status),
		RetryAfter: httpx.RetryAfter(resp.Header, time.Now()),
	}
	// Usual shape: {"error": {"message", "type", "code"}}; some servers send
	// {"error": "text"}; code may be a string or a number.
	var w struct {
		Error json.RawMessage `json:"error"`
	}
	if json.Unmarshal(resp.Body, &w) != nil || len(w.Error) == 0 {
		e.Message = httpx.Snippet(resp.Body, 200)
		return e
	}
	var detail struct {
		Message string          `json:"message"`
		Type    string          `json:"type"`
		Code    json.RawMessage `json:"code"`
	}
	var text string
	if json.Unmarshal(w.Error, &text) == nil {
		detail.Message = text
	} else if json.Unmarshal(w.Error, &detail) != nil {
		e.Message = httpx.Snippet(resp.Body, 200)
		return e
	}
	e.Message = detail.Message
	var code string
	_ = json.Unmarshal(detail.Code, &code)
	msg := strings.ToLower(detail.Message)
	switch {
	case isQuotaCode(code) || isQuotaCode(detail.Type):
		e.Kind = llm.ErrQuota
	case code == "context_length_exceeded" || strings.Contains(msg, "maximum context length") || strings.Contains(msg, "context length"):
		e.Kind = llm.ErrContextLength
	case code == "model_not_found" || (resp.Status == http.StatusNotFound && strings.Contains(msg, "model")):
		e.Kind = llm.ErrModelNotFound
	case code == "invalid_api_key":
		e.Kind = llm.ErrAuth
	}
	return e
}

// isQuotaCode reports errors that waiting won't fix: no credit left or a
// spend limit reached. OpenAI sends these as 429, the rate-limit status.
func isQuotaCode(code string) bool {
	switch code {
	case "insufficient_quota", "credit_balance_exhausted", "organization_spend_limit_exceeded",
		"project_spend_limit_exceeded", "organization_usage_limit_exceeded":
		return true
	}
	return false
}
