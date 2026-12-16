#!/usr/bin/env bash
set -euo pipefail

PRAXIS_VERSION="${PRAXIS_VERSION:-v0.15.1}"
PRAXIS_SRC_DIR="${PRAXIS_SRC_DIR:-$HOME/src/praxis-ai}"
PRAXIS_FEATURES="${PRAXIS_FEATURES:-full,openai-all,store-sqlite,model-catalog-filter,inflight-tracker-filter,token-rate-limit-filter,token-quota-filter,token-ceiling-filter,gcp-adc-filter,basic-auth-filter}"

mkdir -p "$(dirname "$PRAXIS_SRC_DIR")"
if [[ ! -d "$PRAXIS_SRC_DIR/.git" ]]; then
  git clone --branch "$PRAXIS_VERSION" --depth 1 https://github.com/praxis-proxy/ai.git "$PRAXIS_SRC_DIR"
else
  git -C "$PRAXIS_SRC_DIR" fetch --tags --depth 1 origin "$PRAXIS_VERSION"
  git -C "$PRAXIS_SRC_DIR" checkout "$PRAXIS_VERSION"
fi

# Ensure unqualified Docker Hub base images resolve under strict Podman registries.conf
for base_img in $(awk '/^FROM[[:space:]]+/{print $2}' "$PRAXIS_SRC_DIR/Containerfile" | sort -u); do
  if [[ "$base_img" != */* ]]; then
    if ! podman image exists "$base_img"; then
      podman pull "docker.io/library/${base_img}"
      podman tag "docker.io/library/${base_img}" "$base_img"
    fi
  fi
done

podman build \
  --build-arg PRAXIS_AI_FEATURES="$PRAXIS_FEATURES" \
  -t "localhost/praxis-ai:${PRAXIS_VERSION}" \
  -t "localhost/praxis-ai:local" \
  "$PRAXIS_SRC_DIR"

podman run --rm localhost/praxis-ai:local --help >/dev/null
echo "Built and verified localhost/praxis-ai:${PRAXIS_VERSION} (localhost/praxis-ai:local)"
