#!/usr/bin/env bash
# Build on the robot using the AIMDK base image already present in Podman.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
test "$(id -un)" = agi

taskset -c 0,1 podman build \
    --pull=never \
    --memory=2g --memory-swap=2g \
    -f container/Containerfile \
    -t "${IMAGE:-localhost/agi/open-perception:640x288}" .
