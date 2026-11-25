# Local checks mirror CI (.github/workflows/ci.yml). Run `make check` before pushing.

STATICCHECK_VERSION ?= 2026.2.2
GOVULNCHECK_VERSION ?= v1.8.0

.PHONY: check fmt vet staticcheck test cover vuln tools

check: fmt vet staticcheck test vuln

fmt:
	@out="$$(gofmt -l .)"; if [ -n "$$out" ]; then echo "gofmt needed:"; echo "$$out"; exit 1; fi

vet:
	go vet ./...

staticcheck:
	staticcheck ./...

test:
	go test -race -count=1 -coverprofile=coverage.out ./...

cover: test
	go tool cover -func=coverage.out | tail -1

vuln:
	govulncheck ./...

tools:
	go install honnef.co/go/tools/cmd/staticcheck@$(STATICCHECK_VERSION)
	go install golang.org/x/vuln/cmd/govulncheck@$(GOVULNCHECK_VERSION)
