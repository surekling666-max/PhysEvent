#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"
launch -m physevent.cosmos.train --config "${CONFIG:-configs/cosmos.toml}" "$@"
