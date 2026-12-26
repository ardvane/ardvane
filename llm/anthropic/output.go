package anthropic

import (
	"encoding/json"
	"fmt"
)

// NativeOutput reports that the Messages API can constrain replies to a
// JSON Schema (output_config.format). Older models refuse it with a 400,
// which llm/structured answers by falling back to its portable mode.
func (c *Client) NativeOutput(string) bool { return true }

type wireOutputConfig struct {
	Format *wireFormat `json:"format,omitempty"`
	// Effort is Request.Effort, except EffortNone (see encodeRequest).
	Effort string `json:"effort,omitempty"`
}

type wireFormat struct {
	Type   string          `json:"type"`
	Schema json.RawMessage `json:"schema"`
}

// strictSchema adapts a JSON Schema to the API's structured-output rules:
// every object closed (additionalProperties false), oneOf as anyOf, and
// unsupported constraints dropped. Schemas it can't adapt without changing
// their meaning (not, objects with arbitrary keys) are refused, so the
// caller can use its portable mode instead of a silently different schema.
func strictSchema(raw json.RawMessage) (json.RawMessage, error) {
	var root any
	if err := json.Unmarshal(raw, &root); err != nil {
		return nil, fmt.Errorf("output schema: %w", err)
	}
	if err := adapt(root, "#"); err != nil {
		return nil, err
	}
	return json.Marshal(root)
}

func adapt(node any, at string) error {
	m, ok := node.(map[string]any)
	if !ok {
		return nil // true/false schemas and keyword values
	}
	// Constraints the API refuses (400) or ignores. Dropping them loosens
	// only what the model is held to while decoding: llm/structured still
	// validates the reply against the full schema.
	for _, k := range []string{
		"$schema", "$id", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
		"maxItems", "uniqueItems", "minProperties", "maxProperties", "contains", "minContains", "maxContains",
	} {
		delete(m, k)
	}
	if n, ok := m["minItems"].(float64); ok && n > 1 {
		delete(m, "minItems")
	}
	if _, ok := m["not"]; ok {
		return fmt.Errorf("output schema at %s: \"not\" isn't supported by native structured output", at)
	}
	if one, ok := m["oneOf"]; ok {
		if _, both := m["anyOf"]; both {
			return fmt.Errorf("output schema at %s: oneOf next to anyOf isn't supported by native structured output", at)
		}
		m["anyOf"] = one
		delete(m, "oneOf")
	}
	if isObject(m) {
		switch ap := m["additionalProperties"].(type) {
		case nil:
			m["additionalProperties"] = false
		case bool:
			if ap {
				return fmt.Errorf("output schema at %s: objects with arbitrary keys aren't supported by native structured output", at)
			}
		default:
			return fmt.Errorf("output schema at %s: objects with arbitrary keys aren't supported by native structured output", at)
		}
	}
	for _, k := range []string{"properties", "$defs", "definitions"} {
		if props, ok := m[k].(map[string]any); ok {
			for name, sub := range props {
				if err := adapt(sub, at+"/"+k+"/"+name); err != nil {
					return err
				}
			}
		}
	}
	if err := adapt(m["items"], at+"/items"); err != nil {
		return err
	}
	for _, k := range []string{"anyOf", "allOf", "prefixItems"} {
		if list, ok := m[k].([]any); ok {
			for i, sub := range list {
				if err := adapt(sub, fmt.Sprintf("%s/%s/%d", at, k, i)); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

func isObject(m map[string]any) bool {
	switch t := m["type"].(type) {
	case string:
		return t == "object"
	case []any:
		for _, x := range t {
			if x == "object" {
				return true
			}
		}
	}
	_, hasProps := m["properties"]
	return hasProps
}
