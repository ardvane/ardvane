// Command ardvane runs an agent on the project in the working directory
// (experimental). See "ardvane help".
package main

import (
	"context"
	"fmt"
	"os"
	"os/signal"
	"runtime/debug"
	"syscall"

	"github.com/ardvane/ardvane/internal/cli"
)

// version can be set at build time (go build -ldflags "-X main.version=v0.1.0");
// otherwise it comes from the module version go install recorded.
var version = "dev"

func buildVersion() string {
	if version != "dev" {
		return version
	}
	if info, ok := debug.ReadBuildInfo(); ok && info.Main.Version != "" && info.Main.Version != "(devel)" {
		return info.Main.Version
	}
	return version
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	dir, err := os.Getwd()
	if err != nil {
		fmt.Fprintf(os.Stderr, "ardvane: %v\n", err)
		os.Exit(1)
	}
	home, _ := os.UserHomeDir()
	st, err := os.Stdin.Stat()
	interactive := err == nil && st.Mode()&os.ModeCharDevice != 0
	code := cli.Main(ctx, os.Args[1:], cli.Env{
		Stdin: os.Stdin, Stdout: os.Stdout, Stderr: os.Stderr, Getenv: os.Getenv,
		Dir: dir, Home: home, Interactive: interactive, Version: buildVersion(),
	})
	stop()
	os.Exit(code)
}
