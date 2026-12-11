#!/usr/bin/env bash
# Download the DES supernova files this analysis uses, pinned to exact commits of
# https://github.com/des-science/DES-SN5YR. Each release goes into its own folder
# under data/; a release folder that already exists is left alone.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
base_url="https://raw.githubusercontent.com/des-science/DES-SN5YR"

fetch_release() {  # usage: fetch_release <commit> <folder> <path>...
    local commit="$1" dest="$repo_root/data/$2"
    shift 2
    if [[ -e "$dest" ]]; then
        echo "skip: $dest already exists"
        return
    fi
    local partial="$dest.partial"
    rm -rf "$partial"
    for path in "$@"; do
        mkdir -p "$partial/$(dirname "$path")"
        curl -fsSL --retry 2 -o "$partial/$path" "$base_url/$commit/${path//+/%2B}"
    done
    mv "$partial" "$dest"
    echo "fetched $dest"
}

# Original 2024 release (DES-SN5YR).
fetch_release e3493cb3b9505fc1f3f392d887364b50dae21439 des-sn5yr-e3493cb3 \
    4_DISTANCES_COVMAT/README.md \
    4_DISTANCES_COVMAT/DES-SN5YR_HD.csv \
    "4_DISTANCES_COVMAT/STAT+SYS.txt.gz" \
    5_COSMOLOGY/chains/flcdm/flcdm_SN.txt

# Recalibrated release (DES-Dovekie, Popovic et al. 2025).
fetch_release c9a4fcafc4cbd19bd750dee47fc76194a45c181f des-dovekie-c9a4fcaf \
    4_DISTANCES_COVMAT/README.md \
    4_DISTANCES_COVMAT/DES-Dovekie_HD.csv \
    4_DISTANCES_COVMAT/DES-Dovekie_Metadata.csv \
    "4_DISTANCES_COVMAT/STAT+SYS.npz" \
    5_COSMOLOGY/chains/flcdm/dovekie_lcdm_nautilus.txt
