#!/usr/bin/env bash
# Download the supernova files this analysis uses, pinned to exact commits of
# https://github.com/des-science/DES-SN5YR and https://github.com/RyanCamo/Unite.
# Each release goes into its own folder under data/; a release folder that
# already exists is left alone.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

fetch_release() {  # usage: fetch_release <owner/repo> <commit> <folder> <path>...
    local base_url="https://raw.githubusercontent.com/$1/$2" dest="$repo_root/data/$3"
    shift 3
    if [[ -e "$dest" ]]; then
        echo "skip: $dest already exists"
        return
    fi
    local partial="$dest.partial"
    rm -rf "$partial"
    for path in "$@"; do
        mkdir -p "$partial/$(dirname "$path")"
        curl -fsSL --retry 2 -o "$partial/$path" "$base_url/${path//+/%2B}"
    done
    mv "$partial" "$dest"
    echo "fetched $dest"
}

# Original 2024 release (DES-SN5YR).
fetch_release des-science/DES-SN5YR e3493cb3b9505fc1f3f392d887364b50dae21439 des-sn5yr-e3493cb3 \
    4_DISTANCES_COVMAT/README.md \
    4_DISTANCES_COVMAT/DES-SN5YR_HD.csv \
    "4_DISTANCES_COVMAT/STAT+SYS.txt.gz" \
    5_COSMOLOGY/chains/flcdm/flcdm_SN.txt

# Recalibrated release (DES-Dovekie, Popovic et al. 2025).
fetch_release des-science/DES-SN5YR c9a4fcafc4cbd19bd750dee47fc76194a45c181f des-dovekie-c9a4fcaf \
    4_DISTANCES_COVMAT/README.md \
    4_DISTANCES_COVMAT/DES-Dovekie_HD.csv \
    4_DISTANCES_COVMAT/DES-Dovekie_Metadata.csv \
    "4_DISTANCES_COVMAT/STAT+SYS.npz" \
    5_COSMOLOGY/chains/flcdm/dovekie_lcdm_nautilus.txt

# Combined Pantheon+ and DES-SN5YR sample (Unite, Camilleri et al. 2026). About 34 MB.
fetch_release RyanCamo/Unite 432f1dfd0338c714440b4dd3ee2d799de1e35988 unite-432f1dfd \
    3_DATA_AND_LIKELIHOOD/unite_data/README.md \
    3_DATA_AND_LIKELIHOOD/unite_data/Unite_COSMO_HD.txt \
    3_DATA_AND_LIKELIHOOD/unite_data/Unite_COSMO_covtot_inv_000.npz \
    4_COSMOLOGY/COSMO_chains/flcdm/flcdm_sn_naut.txt
