// Package structured gets a typed value from any model: a reply that is one
// JSON value matching a schema, decoded into a Go type.
//
// It is portable by default and provider-native when that is available
// (principle 17, ADR-0011):
//
//   - Portable: the schema goes into the system prompt; the reply is
//     parsed, validated and, if it doesn't match, sent back with the exact
//     validation error for a corrected reply. Works on every provider.
//   - Native: the adapter also sends the schema as the provider's
//     structured-output setting (Request.Output), so decoding is
//     constrained. The reply is still validated against the full schema:
//     adapters loosen some constraints for their provider, and a provider
//     can return truncated or refused output.
//
// In Auto mode (the default) native is used when the adapter reports
// support (llm.NativeOutput); if the provider refuses the request as
// invalid, the call is retried once in portable mode.
package structured

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/google/jsonschema-go/jsonschema"

	"github.com/ardvane/ardvane/llm"
)

// Mode chooses how the schema is enforced.
type Mode string

const (
	// Auto uses native structured output when the adapter reports support,
	// and portable mode otherwise or if the provider refuses it.
	Auto Mode = "auto"
	// Portable never asks the provider to constrain decoding.
	Portable Mode = "portable"
	// Native requires provider-constrained decoding and fails if the adapter
	// doesn't report support. The reply is still validated.
	Native Mode = "native"
)

// DefaultRepairs is how many corrected replies are asked for after an
// invalid one, when WithRepairs isn't used.
const DefaultRepairs = 2

var (
	// ErrInvalidOutput means no reply matched the schema; see OutputError.
	ErrInvalidOutput = errors.New("structured: the reply did not match the schema")
	// ErrTruncated means the reply was cut off by the output token cap.
	ErrTruncated = errors.New("structured: the reply was cut off at the output token limit; raise Request.MaxTokens")
	// ErrRefused means the model declined, or a safety filter blocked it.
	ErrRefused = errors.New("structured: the model refused")
	// ErrNotNative means Native mode was asked for on an adapter that
	// doesn't report native structured output for the model.
	ErrNotNative = errors.New("structured: the adapter doesn't support native structured output for this model")
)

// OutputError is returned when the last reply still didn't match.
type OutputError struct {
	// Raw is the last reply's text.
	Raw string
	// Reason says what was wrong with it.
	Reason string
	// Attempts counts model calls made.
	Attempts int
}

func (e *OutputError) Error() string {
	return fmt.Sprintf("%v after %d attempts: %s", ErrInvalidOutput, e.Attempts, e.Reason)
}

// Is makes errors.Is(err, ErrInvalidOutput) true.
func (e *OutputError) Is(target error) bool { return target == ErrInvalidOutput }

// Result describes how the value was obtained.
type Result struct {
	// Raw is the accepted reply's text.
	Raw string
	// Native is true if the accepted reply was decoded under
	// provider-constrained output.
	Native bool
	// Attempts counts model calls that returned a reply.
	Attempts int
	// FellBack is true if the provider refused native output and the call
	// was retried in portable mode.
	FellBack bool
	// Usage sums every attempt.
	Usage llm.Usage
	// Model is the model that gave the accepted reply.
	Model string
}

type options struct {
	mode    Mode
	repairs int
	name    string
	schema  json.RawMessage
}

// Option configures Generate.
type Option func(*options)

// WithMode chooses Auto (default), Portable or Native.
func WithMode(m Mode) Option { return func(o *options) { o.mode = m } }

// WithRepairs sets how many corrected replies are asked for after an
// invalid one (default DefaultRepairs; 0 for none).
func WithRepairs(n int) Option { return func(o *options) { o.repairs = n } }

// WithName names the format for providers that want one (default "output").
func WithName(name string) Option { return func(o *options) { o.name = name } }

// WithSchema uses this JSON Schema instead of the one inferred from T. The
// reply must still decode into T.
func WithSchema(schema json.RawMessage) Option { return func(o *options) { o.schema = schema } }

// Generate asks the model for one JSON value matching T's schema and
// returns it decoded. req must not have tools; its messages are not
// modified.
func Generate[T any](ctx context.Context, c llm.Client, req llm.Request, opts ...Option) (T, Result, error) {
	var zero T
	o := options{mode: Auto, repairs: DefaultRepairs, name: "output"}
	for _, opt := range opts {
		opt(&o)
	}
	switch {
	case o.repairs < 0:
		return zero, Result{}, errors.New("structured: repairs must not be negative")
	case o.mode != Auto && o.mode != Portable && o.mode != Native:
		return zero, Result{}, fmt.Errorf("structured: unknown mode %q", o.mode)
	case len(req.Tools) > 0:
		return zero, Result{}, errors.New("structured: the request must not have tools")
	}

	schema, rawSchema, err := loadSchema[T](o.schema)
	if err != nil {
		return zero, Result{}, err
	}
	resolved, err := schema.Resolve(nil)
	if err != nil {
		return zero, Result{}, fmt.Errorf("structured: schema: %w", err)
	}

	nativeOK := false
	if n, ok := c.(llm.NativeOutput); ok {
		nativeOK = n.NativeOutput(req.Model)
	}
	native := o.mode == Native || (o.mode == Auto && nativeOK)
	if o.mode == Native && !nativeOK {
		return zero, Result{}, ErrNotNative
	}

	req.Messages = slices.Clone(req.Messages)
	req.System = strings.TrimSpace(req.System + "\n\n" + instruction(rawSchema))
	var res Result
	for repairs := 0; ; {
		req.Output = nil
		if native {
			req.Output = &llm.OutputFormat{Name: o.name, Schema: rawSchema}
		}
		resp, err := c.Chat(ctx, req)
		if err != nil {
			if native && o.mode == Auto && llm.KindOf(err) == llm.ErrInvalidRequest {
				native, res.FellBack = false, true
				continue
			}
			return zero, res, err
		}
		res.Attempts++
		res.Usage = res.Usage.Add(resp.Usage)
		switch resp.StopReason {
		case llm.StopMaxTokens:
			return zero, res, ErrTruncated
		case llm.StopRefusal:
			return zero, res, ErrRefused
		}
		text := resp.Message.Text()
		v, reason := decode[T](text, resolved)
		if reason == "" {
			res.Raw, res.Native, res.Model = text, native, resp.Model
			return v, res, nil
		}
		if repairs == o.repairs {
			return zero, res, &OutputError{Raw: text, Reason: reason, Attempts: res.Attempts}
		}
		repairs++
		req.Messages = append(req.Messages, resp.Message, llm.UserText(
			"That reply doesn't match the JSON Schema: "+reason+". Reply again with only the corrected JSON value."))
	}
}

func loadSchema[T any](given json.RawMessage) (*jsonschema.Schema, json.RawMessage, error) {
	if len(given) > 0 {
		var s jsonschema.Schema
		if err := json.Unmarshal(given, &s); err != nil {
			return nil, nil, fmt.Errorf("structured: schema: %w", err)
		}
		return &s, given, nil
	}
	s, err := jsonschema.For[T](nil)
	if err != nil {
		return nil, nil, fmt.Errorf("structured: can't describe the type as a JSON Schema: %w", err)
	}
	raw, err := json.Marshal(s)
	if err != nil {
		return nil, nil, err
	}
	return s, raw, nil
}

func instruction(schema json.RawMessage) string {
	return "Reply with only one JSON value that matches this JSON Schema: no other text, no code fences.\n\nJSON Schema:\n" + string(schema)
}

// decode parses, validates and decodes a reply, or says what is wrong
// with it in words the model can act on.
func decode[T any](text string, rs *jsonschema.Resolved) (T, string) {
	var zero T
	body := stripFences(text)
	if body == "" {
		return zero, "the reply is empty"
	}
	var v any
	dec := json.NewDecoder(strings.NewReader(body))
	if err := dec.Decode(&v); err != nil {
		return zero, "it isn't valid JSON (" + err.Error() + ")"
	}
	if dec.More() {
		return zero, "it has text after the JSON value"
	}
	if err := rs.Validate(v); err != nil {
		return zero, cleanReason(err.Error())
	}
	var out T
	if err := json.Unmarshal([]byte(body), &out); err != nil {
		return zero, "it doesn't fit the expected types (" + err.Error() + ")"
	}
	return out, ""
}

// stripFences removes a Markdown code fence around the reply, which models
// add despite being asked not to.
func stripFences(s string) string {
	s = strings.TrimSpace(s)
	if !strings.HasPrefix(s, "```") {
		return s
	}
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		s = s[i+1:]
	} else {
		return ""
	}
	s = strings.TrimSpace(s)
	s = strings.TrimSuffix(s, "```")
	return string(bytes.TrimSpace([]byte(s)))
}

// cleanReason shortens the validator's nested "validating X: validating Y:
// msg" to "at Y: msg".
func cleanReason(s string) string {
	const marker = "validating "
	path := ""
	for strings.HasPrefix(s, marker) {
		rest := s[len(marker):]
		i := strings.Index(rest, ": ")
		if i < 0 {
			break
		}
		path, s = rest[:i], rest[i+2:]
	}
	if path == "" || path == "root" {
		return s
	}
	return "at " + path + ": " + s
}
