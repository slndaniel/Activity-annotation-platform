#!/usr/bin/env bash
# Downloads the raw HARTH and HAR70+ datasets (UCI, CC BY 4.0) into data/raw/.
# Safe to run again: datasets that are already present are skipped.
set -euo pipefail

RAW_DIR="data/raw"
mkdir -p "$RAW_DIR"

download() {
    local name="$1" url="$2"
    if [ -d "$RAW_DIR/$name" ]; then
        echo "$name already present, skipping."
        return
    fi
    echo "Downloading $name..."
    wget -q --show-progress -O "$RAW_DIR/$name.zip" "$url"
    unzip -q "$RAW_DIR/$name.zip" -d "$RAW_DIR/$name"
    rm "$RAW_DIR/$name.zip"
}

download harth https://archive.ics.uci.edu/static/public/779/harth.zip
download har70plus https://archive.ics.uci.edu/static/public/780/har70.zip

echo "Done. Data is in $RAW_DIR/"
