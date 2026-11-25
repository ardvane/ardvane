// Package schema embeds harnesscore's versioned JSON Schemas, the
// language-neutral contract for everything that crosses a process or version
// boundary. See README.md in this directory for the conventions.
package schema

import (
	"embed"
	"io/fs"
)

//go:embed *.json
var files embed.FS

// FS returns the schema files, named "<name>.v<major>.json".
func FS() fs.FS { return files }

// Read returns the raw bytes of one schema file, such as "message.v1.json".
func Read(name string) ([]byte, error) { return files.ReadFile(name) }
