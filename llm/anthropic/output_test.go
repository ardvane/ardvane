package anthropic

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/ardvane/ardvane/llm"
)

const textReply = `{"model":"m","content":[{"type":"text","text":"{\"a\":1}"}],"stop_reason":"end_turn","usage":{}}`

func outputRequest(schema string) llm.Request {
	return llm.Request{Model: "m", Messages: []llm.Message{llm.UserText("hi")}, Output: &llm.OutputFormat{Name: "x", Schema: json.RawMessage(schema)}}
}

func TestStructuredOutputIsSentAsOutputConfig(t *testing.T) {
	c, got, _ := fake(t, 200, textReply, nil)
	if !c.NativeOutput("any") {
		t.Error("NativeOutput false")
	}
	schema := `{"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object",
	 "properties":{"n":{"type":"integer","minimum":1,"maximum":9},"tags":{"type":"array","items":{"type":"string"},"minItems":2,"maxItems":5},
	  "pick":{"oneOf":[{"type":"string"},{"type":"null"}]},"nested":{"type":["object","null"],"properties":{"x":{"type":"string"}}}},
	 "required":["n"]}`
	if _, err := c.Chat(context.Background(), outputRequest(schema)); err != nil {
		t.Fatal(err)
	}
	var body struct {
		OutputConfig json.RawMessage `json:"output_config"`
	}
	json.Unmarshal(got.body, &body)
	jsonEqual(t, body.OutputConfig, `{"format":{"type":"json_schema","schema":{"type":"object","additionalProperties":false,
	 "properties":{"n":{"type":"integer"},"tags":{"type":"array","items":{"type":"string"}},
	  "pick":{"anyOf":[{"type":"string"},{"type":"null"}]},"nested":{"type":["object","null"],"properties":{"x":{"type":"string"}},"additionalProperties":false}},
	 "required":["n"]}}}`)
}

func TestSchemasThatCantBeAdaptedAreRefusedBeforeSending(t *testing.T) {
	for _, schema := range []string{
		`{"type":"object","properties":{"a":{"not":{"type":"string"}}}}`,
		`{"type":"object","additionalProperties":{"type":"string"}}`,
		`{"type":"object","additionalProperties":true}`,
		`{"type":"object","properties":{"a":{"oneOf":[{}],"anyOf":[{}]}}}`,
		`{"type":"object","$defs":{"d":{"type":"object","additionalProperties":{"type":"integer"}}}}`,
		`{"type":"array","items":{"type":"object","additionalProperties":true}}`,
		`{"anyOf":[{"type":"object","additionalProperties":true}]}`,
	} {
		c, _, calls := fake(t, 200, textReply, nil)
		_, err := c.Chat(context.Background(), outputRequest(schema))
		if llm.KindOf(err) != llm.ErrInvalidRequest || calls.Load() != 0 || !strings.Contains(err.Error(), "native structured output") {
			t.Errorf("%s: err %v, %d calls", schema, err, calls.Load())
		}
	}
	// minItems 0 or 1 is supported and kept.
	out, err := strictSchema(json.RawMessage(`{"type":"array","minItems":1,"items":{"type":"string"}}`))
	if err != nil || !strings.Contains(string(out), `"minItems":1`) {
		t.Errorf("%s %v", out, err)
	}
	if _, err := strictSchema(json.RawMessage(`{`)); err == nil {
		t.Error("bad JSON accepted")
	}
}
