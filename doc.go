// Package harnesscore is a provider-agnostic agent harness: the runtime that
// owns the agent loop, context, tools, limits and approval gates around any
// LLM.
//
// An Engine runs agents: it owns the loop of model and tool calls, saves a
// checkpoint after every step and journals every call, so a crashed run
// resumes without repeating side effects. See New, Engine.Run and
// Engine.Resume.
//
// It is pre-alpha: the API will change freely until v0.1.0.
package harnesscore
