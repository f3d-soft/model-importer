#!/bin/sh
# Builds dist/model-importer-<version>.zip: the release wasm made a component and zipped with its
# manifest. Local paths are remapped so the module carries no user name or folder.
set -e
cd "$(dirname "$0")"
VERSION=$(python -c "import json;print(json.load(open('plugin.json'))['version'])")
CARGO_DIR="${CARGO_HOME:-$HOME/.cargo}"
CARGO_DIR=$(cygpath -w "$CARGO_DIR" 2>/dev/null || echo "$CARGO_DIR")
export RUSTFLAGS="--cfg getrandom_backend=\"custom\" --remap-path-prefix=$CARGO_DIR=cargo --remap-path-prefix=$(pwd -W 2>/dev/null || pwd)=model-importer"
cargo build --release --target wasm32-unknown-unknown
rm -rf dist && mkdir -p dist/model-importer
wasm-tools component new target/wasm32-unknown-unknown/release/model_importer.wasm -o dist/model-importer/model-importer.wasm
wasm-tools validate --features all dist/model-importer/model-importer.wasm
cp plugin.json dist/model-importer/
python - "$VERSION" <<'PY'
import os, sys, zipfile
v = sys.argv[1]
d = os.path.join(os.getcwd(), "dist")
with zipfile.ZipFile(os.path.join(d, f"model-importer-{v}.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for f in ["plugin.json", "model-importer.wasm"]:
        z.write(os.path.join(d, "model-importer", f), "model-importer/" + f)
print(f"dist/model-importer-{v}.zip")
PY
