BINARY := llm-groom
BUILD_DIR := bin

.PHONY: all build test vet fmt clean install

all: test build

build:
	@mkdir -p $(BUILD_DIR)
	CGO_ENABLED=0 go build -o $(BUILD_DIR)/$(BINARY) ./cmd/llm-groom

install:
	CGO_ENABLED=0 go install ./cmd/llm-groom

test:
	go test -v -race ./...

vet:
	go vet ./...

fmt:
	gofmt -s -w .

clean:
	rm -rf $(BUILD_DIR)
