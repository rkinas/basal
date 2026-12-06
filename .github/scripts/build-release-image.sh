#!/bin/sh
# Build and verify the engine and SDK from the source of this checkout.
set -eu
context=$(mktemp -d)
trap 'rm -rf "$context"' EXIT
mkdir "$context/.candidate-source"
git archive --format=tar.gz --prefix=basal/ -o "$context/.candidate-source/basal-engine.tar.gz" HEAD -- \
  basal clients/python pyproject.toml README.md LICENSE NOTICE
git archive --format=tar.gz --prefix=basal-sdk/ -o "$context/.candidate-source/basal-sdk.tar.gz" HEAD:clients/python
mkdir "$context/docker"
git show HEAD:docker/constraints.txt > "$context/docker/constraints.txt"  # the Dockerfile installs with them
docker build -f Dockerfile "$@" \
  --build-arg 'BASAL=basal-engine[fp8,media] @ file:///run/basal-input/.candidate-source/basal-engine.tar.gz' \
  --build-arg 'BASAL_SDK=basal-sdk @ file:///run/basal-input/.candidate-source/basal-sdk.tar.gz' "$context"
