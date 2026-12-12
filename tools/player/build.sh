#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
dir="$PWD/../../target/player"
cargo build --locked --release --target wasm32-unknown-unknown --target-dir "$dir"
wasm-bindgen --target web --no-typescript --out-dir "$dir/pkg" \
    "$dir/wasm32-unknown-unknown/release/oracle_player.wasm"
