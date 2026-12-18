#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"
launch -m physevent.wan.infer --config "${CONFIG:-configs/wan.toml}" "$@"
