IMAGE ?= ddddocr-api:latest
PLATFORM ?= linux/amd64
PLATFORMS ?= linux/amd64,linux/arm64
ARCH := $(patsubst linux/%,%,$(PLATFORM))

.PHONY: docker-build docker-build-multiarch docker-build-slim export-binary export-binaries download-models build-all run stop clean

## Build all-in-one runtime Docker image with bundled ONNX models (default linux/amd64; also runs Rust unit tests)
docker-build:
	docker buildx build --platform $(PLATFORM) --provenance=false --sbom=false --target runtime -t $(IMAGE) --load .

## Build multi-arch (linux/amd64 + linux/arm64) runtime Docker image with bundled ONNX models
docker-build-multiarch:
	docker buildx build --platform $(PLATFORMS) --provenance=false --sbom=false --target runtime -t $(IMAGE) --load .

## Build slim runtime Docker image without ONNX models (mount external models to /app/models)
docker-build-slim:
	docker buildx build --platform $(PLATFORM) --provenance=false --sbom=false --target runtime-slim -t $(IMAGE) --load .

## Export standalone Linux ELF binary for PLATFORM to ./dist/ddddocr-api-linux-<arch>
export-binary:
	mkdir -p dist
	docker buildx build --platform $(PLATFORM) --target binary --output type=local,dest=dist .
	chmod +x dist/ddddocr-api-linux-$(ARCH)
	ls -lh dist/ddddocr-api-linux-$(ARCH)

## Export standalone Linux binaries for both amd64 and arm64
export-binaries:
	mkdir -p dist
	docker buildx build --platform linux/amd64 --target binary --output type=local,dest=dist .
	docker buildx build --platform linux/arm64 --target binary --output type=local,dest=dist .
	chmod +x dist/ddddocr-api-linux-amd64 dist/ddddocr-api-linux-arm64
	ls -lh dist/ddddocr-api-linux-amd64 dist/ddddocr-api-linux-arm64

## Download and SHA256-verify official ONNX models into ./models/ for bare-metal or slim-image usage
download-models:
	mkdir -p models
	docker buildx build --target models-export --output type=local,dest=models .
	ls -lh models/*.onnx

## Build both standalone binary and Docker image
build-all: export-binary docker-build

## Start service with Docker Compose (using pre-built or locally built image)
run:
	docker compose up -d

## Stop Docker Compose service
stop:
	docker compose down

clean:
	rm -rf dist target
