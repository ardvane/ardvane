package harnesscore

import (
	"context"
	"sync"
)

// LimitKind is the resource a Limiter guards.
type LimitKind string

const (
	LimitRun      LimitKind = "run"       // held for a whole Run or Resume call
	LimitLLMCall  LimitKind = "llm_call"  // held for one model call, retries included
	LimitToolCall LimitKind = "tool_call" // held for one tool call
)

// Limiter keeps one tenant from starving the others of runs, provider quota
// or tool capacity. The tenant is the host's key (RunSpec.Tenant).
//
// Acquire blocks until the resource is free or ctx ends. The caller must
// call release exactly once.
type Limiter interface {
	Acquire(ctx context.Context, tenant string, kind LimitKind) (release func(), err error)
}

// Limits caps concurrent use per tenant. Zero means no cap.
type Limits struct {
	Runs      int
	LLMCalls  int
	ToolCalls int
}

// NewTenantLimiter returns a Limiter that gives every tenant the same
// limits, independently of the others.
func NewTenantLimiter(l Limits) Limiter {
	return &tenantLimiter{limits: l, sems: make(map[semKey]*semaphore)}
}

type semKey struct {
	tenant string
	kind   LimitKind
}

type semaphore struct {
	slots chan struct{}
	refs  int // holders and waiters; the entry is dropped at zero
}

type tenantLimiter struct {
	limits Limits
	mu     sync.Mutex
	sems   map[semKey]*semaphore
}

func (l *tenantLimiter) max(kind LimitKind) int {
	switch kind {
	case LimitRun:
		return l.limits.Runs
	case LimitLLMCall:
		return l.limits.LLMCalls
	case LimitToolCall:
		return l.limits.ToolCalls
	}
	return 0
}

func (l *tenantLimiter) Acquire(ctx context.Context, tenant string, kind LimitKind) (func(), error) {
	n := l.max(kind)
	if n <= 0 {
		return unlimited(ctx)
	}
	k := semKey{tenant, kind}
	l.mu.Lock()
	s := l.sems[k]
	if s == nil {
		s = &semaphore{slots: make(chan struct{}, n)}
		l.sems[k] = s
	}
	s.refs++
	l.mu.Unlock()

	select {
	case s.slots <- struct{}{}:
	case <-ctx.Done():
		l.drop(k, s)
		return nil, ctx.Err()
	}
	var once sync.Once
	return func() {
		once.Do(func() {
			<-s.slots
			l.drop(k, s)
		})
	}, nil
}

// drop forgets idle tenants, so memory doesn't grow with every tenant seen.
func (l *tenantLimiter) drop(k semKey, s *semaphore) {
	l.mu.Lock()
	defer l.mu.Unlock()
	s.refs--
	if s.refs == 0 {
		delete(l.sems, k)
	}
}

type noLimiter struct{}

func (noLimiter) Acquire(ctx context.Context, _ string, _ LimitKind) (func(), error) {
	return unlimited(ctx)
}

func unlimited(ctx context.Context) (func(), error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return func() {}, nil
}
