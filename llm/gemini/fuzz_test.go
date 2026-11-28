package gemini_test

import (
	"context"
	"encoding/json"
	"net/http"
	"reflect"
	"testing"

	"github.com/harnesscore/harnesscore/llm"
	"github.com/harnesscore/harnesscore/llm/gemini"
	"github.com/harnesscore/harnesscore/llm/llmtest"
)

func FuzzChatReply(f *testing.F) {
	f.Add(200, `{"modelVersion":"g","candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"t","thought":true,"thoughtSignature":"s"},{"text":"hi","thoughtSignature":"s2"},{"functionCall":{"id":"f1","name":"get","args":{"a":1}},"thoughtSignature":"s3"}]}}],"usageMetadata":{"promptTokenCount":4,"candidatesTokenCount":2,"cachedContentTokenCount":9}}`)
	f.Add(200, `{"candidates":[{"content":{"parts":[{"functionCall":{"id":"x","name":"a"}},{"functionCall":{"id":"x","name":"a","args":[1]}},{"functionCall":{"name":""}}]}}]}`)
	f.Add(200, `{"promptFeedback":{"blockReason":"SAFETY"}}`)
	f.Add(200, `{"candidates":[]}`)
	f.Add(429, `{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"quota"}}`)
	f.Add(404, `{"error":{"status":"NOT_FOUND"}}`)
	req := llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}}
	f.Fuzz(func(t *testing.T, status int, body string) {
		c, err := gemini.New("test-key-not-real", gemini.WithBaseURL("http://fuzz.invalid"),
			gemini.WithHTTPClient(&http.Client{Transport: llmtest.CannedTransport(llmtest.FuzzStatus(status), body)}))
		if err != nil {
			t.Fatal(err)
		}
		resp, err := c.Chat(context.Background(), req)
		llmtest.CheckChatResult(t, resp, err)
	})
}

// The cleaned schema keeps only keywords Gemini accepts, at every depth,
// and cleaning it again changes nothing.
func FuzzSanitizeSchema(f *testing.F) {
	f.Add(`{"$schema":"x","type":"object","additionalProperties":false,"properties":{"a":{"type":["string","null"],"const":"v"},"b":{"type":"array","items":{"$ref":"#/x","type":"integer"}}},"required":["a","zzz"]}`)
	f.Add(`{"type":"object","properties":{}}`)
	f.Add(`{"anyOf":[{"type":"string"},{"oneOf":[1]}],"properties":"bad","required":"bad"}`)
	f.Add(`[]`)
	f.Add(`null`)
	f.Fuzz(func(t *testing.T, raw string) {
		out, err := gemini.SanitizeSchema(json.RawMessage(raw))
		if err != nil || out == nil {
			return
		}
		checkKeywords(t, out)
		b, err := json.Marshal(out)
		if err != nil {
			t.Fatalf("cleaned schema does not marshal: %v", err)
		}
		again, err := gemini.SanitizeSchema(b)
		if err != nil {
			t.Fatalf("cleaned schema is rejected when cleaned again: %v", err)
		}
		var want any
		_ = json.Unmarshal(b, &want)
		if again == nil {
			t.Fatalf("cleaning twice dropped the schema: %s", b)
		}
		got, _ := json.Marshal(again)
		var gotAny any
		_ = json.Unmarshal(got, &gotAny)
		if !reflect.DeepEqual(gotAny, want) {
			t.Fatalf("cleaning is not stable:\nonce:  %s\ntwice: %s", b, got)
		}
	})
}

var geminiKeywords = map[string]bool{
	"type": true, "format": true, "title": true, "description": true, "nullable": true,
	"enum": true, "items": true, "minItems": true, "maxItems": true,
	"properties": true, "required": true, "minProperties": true, "maxProperties": true,
	"minLength": true, "maxLength": true, "pattern": true, "example": true,
	"anyOf": true, "propertyOrdering": true, "default": true, "minimum": true, "maximum": true,
}

func checkKeywords(t *testing.T, s map[string]any) {
	t.Helper()
	for k, v := range s {
		if !geminiKeywords[k] {
			t.Fatalf("keyword %q survived cleaning", k)
		}
		switch k {
		case "properties":
			props, ok := v.(map[string]any)
			if !ok {
				t.Fatalf("properties is %T", v)
			}
			for _, p := range props {
				if pm, ok := p.(map[string]any); ok {
					checkKeywords(t, pm)
				}
			}
		case "items":
			if im, ok := v.(map[string]any); ok {
				checkKeywords(t, im)
			}
		case "anyOf":
			if list, ok := v.([]any); ok {
				for _, item := range list {
					if im, ok := item.(map[string]any); ok {
						checkKeywords(t, im)
					}
				}
			}
		}
	}
}
