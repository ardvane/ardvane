package gemini

import (
	"encoding/json"
	"fmt"
)

// allowedKeywords are the JSON Schema keywords Gemini function declarations
// accept (its OpenAPI-subset Schema). Everything else is dropped: Gemini
// rejects unknown keywords such as "$schema" and "additionalProperties" with
// HTTP 400, which MCP servers commonly include.
var allowedKeywords = map[string]bool{
	"type": true, "format": true, "title": true, "description": true, "nullable": true,
	"enum": true, "items": true, "minItems": true, "maxItems": true,
	"properties": true, "required": true, "minProperties": true, "maxProperties": true,
	"minLength": true, "maxLength": true, "pattern": true, "example": true,
	"anyOf": true, "propertyOrdering": true, "default": true, "minimum": true, "maximum": true,
}

// SanitizeSchema reduces a JSON Schema to what Gemini accepts. It returns nil
// for a schema that describes no parameters (Gemini rejects an object with an
// empty "properties").
//
// Conversions: a type list such as ["string","null"] becomes "string" with
// nullable; "const" becomes a one-value enum; "required" keeps only names
// present in "properties". "$ref" can't be resolved and is dropped, so
// referenced shapes arrive unconstrained.
func SanitizeSchema(raw json.RawMessage) (map[string]any, error) {
	if len(raw) == 0 {
		return nil, nil
	}
	var schema map[string]any
	if err := json.Unmarshal(raw, &schema); err != nil {
		return nil, fmt.Errorf("input schema is not a JSON object: %w", err)
	}
	out := sanitize(schema)
	if props, ok := out["properties"].(map[string]any); out["type"] == "object" && (!ok || len(props) == 0) {
		return nil, nil
	}
	return out, nil
}

func sanitize(s map[string]any) map[string]any {
	out := make(map[string]any, len(s))
	for k, v := range s {
		switch k {
		case "type":
			if list, ok := v.([]any); ok {
				var types []string
				for _, t := range list {
					if str, ok := t.(string); ok {
						if str == "null" {
							out["nullable"] = true
						} else {
							types = append(types, str)
						}
					}
				}
				if len(types) > 0 {
					out["type"] = types[0]
				}
				continue
			}
			out[k] = v
		case "const":
			if str, ok := v.(string); ok { // Gemini enums are string-only
				out["enum"] = []any{str}
			}
		case "properties":
			props, ok := v.(map[string]any)
			if !ok {
				continue
			}
			clean := make(map[string]any, len(props))
			for name, p := range props {
				if pm, ok := p.(map[string]any); ok {
					clean[name] = sanitize(pm)
				}
			}
			out[k] = clean
		case "items":
			if im, ok := v.(map[string]any); ok {
				out[k] = sanitize(im)
			}
		case "anyOf":
			list, ok := v.([]any)
			if !ok {
				continue
			}
			var clean []any
			for _, item := range list {
				if im, ok := item.(map[string]any); ok {
					clean = append(clean, sanitize(im))
				}
			}
			if len(clean) > 0 { // an empty anyOf would be sent as null, which Gemini rejects
				out[k] = clean
			}
		default:
			if allowedKeywords[k] {
				out[k] = v
			}
		}
	}
	// "required" may only name properties that exist.
	if req, ok := out["required"].([]any); ok {
		props, _ := out["properties"].(map[string]any)
		var kept []any
		for _, r := range req {
			if name, ok := r.(string); ok && props[name] != nil {
				kept = append(kept, name)
			}
		}
		if len(kept) == 0 {
			delete(out, "required")
		} else {
			out["required"] = kept
		}
	}
	return out
}
