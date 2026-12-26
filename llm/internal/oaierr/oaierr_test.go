package oaierr

import (
	"net/http"
	"testing"

	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/llm/internal/httpx"
)

// The error code decides the kind where the status alone would mislead.
func TestDecode(t *testing.T) {
	tests := []struct {
		status int
		body   string
		want   llm.ErrorKind
		msg    string
	}{
		{429, `{"error":{"code":"insufficient_quota","message":"no credit"}}`, llm.ErrQuota, "no credit"},
		{429, `{"error":{"type":"credit_balance_exhausted","message":"x"}}`, llm.ErrQuota, "x"},
		{429, `{"error":{"message":"slow down"}}`, llm.ErrRateLimit, "slow down"},
		{400, `{"error":{"code":"invalid_api_key","message":"bad key"}}`, llm.ErrAuth, "bad key"},
		{400, `{"error":{"code":"context_length_exceeded","message":"too long"}}`, llm.ErrContextLength, "too long"},
		{400, `{"error":{"message":"This model's maximum context length is 8192 tokens"}}`, llm.ErrContextLength, "This model's maximum context length is 8192 tokens"},
		{404, `{"error":{"message":"The model x does not exist"}}`, llm.ErrModelNotFound, "The model x does not exist"},
		{400, `{"error":{"code":"model_not_found","message":"m"}}`, llm.ErrModelNotFound, "m"},
		{400, `{"error":"plain text"}`, llm.ErrInvalidRequest, "plain text"},
		{400, `{"error":{"code":400,"message":"numeric code"}}`, llm.ErrInvalidRequest, "numeric code"},
		{500, `<html>oops</html>`, llm.ErrServer, "<html>oops</html>"},
		{500, `{"error":[1]}`, llm.ErrServer, `{"error":[1]}`},
	}
	for _, tt := range tests {
		e := Decode("p", httpx.Response{Status: tt.status, Header: http.Header{}, Body: []byte(tt.body)})
		if e.Kind != tt.want || e.Message != tt.msg || e.Provider != "p" || e.Status != tt.status {
			t.Errorf("%d %s: got %s %q, want %s %q", tt.status, tt.body, e.Kind, e.Message, tt.want, tt.msg)
		}
	}
}
