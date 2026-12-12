BINARY  := mcpscope
VERSION ?= $(shell git describe --tags --always --dirty 2>/dev/null || echo dev)
LDFLAGS := -s -w
PLATFORMS := linux/amd64 linux/arm64 darwin/amd64 darwin/arm64 windows/amd64

.PHONY: all build test race lint demo assets release clean

all: test build

build:
	CGO_ENABLED=0 go build -trimpath -ldflags "$(LDFLAGS)" -o $(BINARY) .

test:
	go test ./... -count=1

race:
	go test ./... -race -count=1

lint:
	go vet ./...
	gofmt -l . | (! grep .) || (echo "run: gofmt -w ." && exit 1)

demo: build
	./$(BINARY) demo

assets: build
	python3 docs/assets/make-demo-gif.py ./$(BINARY)

release:
	@mkdir -p dist
	@for p in $(PLATFORMS); do \
		os=$${p%/*}; arch=$${p#*/}; ext=""; \
		[ "$$os" = "windows" ] && ext=".exe"; \
		echo "building $$os/$$arch"; \
		GOOS=$$os GOARCH=$$arch CGO_ENABLED=0 go build -trimpath \
			-ldflags "$(LDFLAGS) -X main.version=$(VERSION)" \
			-o dist/$(BINARY)-$$os-$$arch$$ext . || exit 1; \
	done
	@cd dist && for f in $(BINARY)-*; do \
		case "$$f" in *.exe) zip -q "$${f%.exe}.zip" "$$f";; *) \
		tar czf "$$f.tar.gz" "$$f";; esac; \
	done

clean:
	rm -rf dist $(BINARY)
