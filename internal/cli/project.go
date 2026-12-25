package cli

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

// dirName is the project folder the CLI keeps its sessions in.
const dirName = ".harnesscore"

// maxInstructions caps how much of AGENTS.md goes into the system prompt.
const maxInstructions = 32 << 10

// project is the folder the CLI works on: the agent's tools are confined to
// root, and sessions live in root/.harnesscore.
type project struct {
	root string
	dir  string
}

// findProject walks up from start looking for a .harnesscore folder, like
// git looks for .git. Without one, start is the project. It never walks up
// into the home folder itself (unless start is the home folder): a stray
// ~/.harnesscore must not turn every folder below it into one project whose
// tools can read the whole home folder.
func findProject(start, home string) (project, error) {
	start, err := filepath.Abs(start)
	if err != nil {
		return project{}, err
	}
	home = filepath.Clean(home)
	for dir := start; ; {
		if st, err := os.Stat(filepath.Join(dir, dirName)); err == nil && st.IsDir() {
			return project{root: dir, dir: filepath.Join(dir, dirName)}, nil
		}
		parent := filepath.Dir(dir)
		if parent == dir || (home != "" && home != "." && parent == home && start != home) {
			break
		}
		dir = parent
	}
	return project{root: start, dir: filepath.Join(start, dirName)}, nil
}

func (p project) sessionsDir() string { return filepath.Join(p.dir, "sessions") }

// ensure creates the .harnesscore folder. Its own .gitignore keeps sessions
// out of git, because transcripts can contain sensitive data; the user's
// .gitignore is never touched.
func (p project) ensure() error {
	if err := os.MkdirAll(p.sessionsDir(), 0o700); err != nil {
		return fmt.Errorf("creating %s: %w", p.dir, err)
	}
	ignore := filepath.Join(p.dir, ".gitignore")
	if _, err := os.Stat(ignore); errors.Is(err, fs.ErrNotExist) {
		body := "# Sessions hold full transcripts, which can contain sensitive data.\nsessions/\n"
		if err := os.WriteFile(ignore, []byte(body), 0o600); err != nil {
			return fmt.Errorf("writing %s: %w", ignore, err)
		}
	}
	return nil
}

// instructions returns the project's AGENTS.md (in the project folder or in
// .harnesscore), capped, or "".
func (p project) instructions() string {
	for _, path := range []string{filepath.Join(p.dir, "AGENTS.md"), filepath.Join(p.root, "AGENTS.md")} {
		f, err := os.Open(path)
		if err != nil {
			continue
		}
		data, err := io.ReadAll(io.LimitReader(f, maxInstructions+1))
		f.Close()
		if err != nil {
			continue
		}
		text := string(data)
		if len(data) > maxInstructions {
			text = string(data[:maxInstructions]) + "\n[AGENTS.md was cut off here]"
		}
		return strings.TrimSpace(text)
	}
	return ""
}
