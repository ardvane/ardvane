// Minimal is the smallest useful ardvane program: pick a provider from
// the environment, run one task with a budget, print the answer.
//
//	export GEMINI_API_KEY=...        # or any provider key, or run Ollama
//	go run ./examples/minimal "Explain what an agent harness is in two sentences."
package main

import (
	"context"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"github.com/ardvane/ardvane"
	"github.com/ardvane/ardvane/llm/auto"
	"github.com/ardvane/ardvane/store/memstore"
)

func main() {
	if err := run(context.Background(), os.Args[1:], os.Stdout, auto.WithGetenv(os.Getenv)); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(ctx context.Context, args []string, out io.Writer, opts ...auto.Option) error {
	task := strings.Join(args, " ")
	if task == "" {
		task = "Say hello in one short sentence."
	}

	// 1. A provider and a model that answers, from the environment.
	choice, err := auto.FromEnv(ctx, opts...)
	if err != nil {
		return err
	}

	// 2. An engine: runs kept in memory, with limits on what a run may spend.
	engine, err := ardvane.New(choice.Client, memstore.New(),
		ardvane.WithBudget(ardvane.Budget{Tokens: 50_000, WallTime: 2 * time.Minute}))
	if err != nil {
		return err
	}

	// 3. Run the task.
	st, err := engine.Run(ctx, ardvane.RunSpec{Model: choice.Model, Input: task})
	if err != nil {
		return err
	}
	fmt.Fprintln(out, st.Output)
	return nil
}
