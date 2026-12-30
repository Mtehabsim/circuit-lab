#!/bin/sh
# Build the learner image from the locked dependency versions. Needs uv and docker.
set -e
cd "$(dirname "$0")/.."
context=$(mktemp -d)
trap 'rm -rf "$context"' EXIT
(cd backend && uv export --frozen --no-dev --no-emit-project --no-hashes --quiet --prune fastapi --prune uvicorn --prune authlib --prune itsdangerous) > "$context/requirements.txt"
mkdir -p "$context/backend/circuit_api" "$context/worker" "$context/deploy"
cp backend/circuit_api/*.py "$context/backend/circuit_api/"
cp worker/*.py "$context/worker/"
cp deploy/sandbox-start.sh "$context/deploy/"
docker build --file deploy/sandbox.Dockerfile --tag "${CIRCUIT_SANDBOX_IMAGE:-circuit-learner}" "$context"
