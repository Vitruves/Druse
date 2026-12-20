#!/usr/bin/env bash
# Sync version references everywhere from the VERSION file.
# Updates: README.md (badge, download button, .dmg URL) and project.yml
# MARKETING_VERSION. With --version, also writes the new version to VERSION
# before syncing — without it, the script does NOT auto-bump.
#
# Usage:
#   ./update_readme_version.sh                          # sync from current VERSION
#   ./update_readme_version.sh --version 0.1.29-beta    # bump VERSION then sync

set -euo pipefail
cd "$(dirname "$0")"

new_version=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --version)
            if [[ $# -lt 2 ]]; then
                echo "error: --version requires an argument (e.g. 0.1.29-beta)" >&2
                exit 1
            fi
            new_version="$2"
            shift 2
            ;;
        -h|--help)
            sed -n '2,10p' "$0"
            exit 0
            ;;
        *)
            echo "error: unknown argument '$1'" >&2
            exit 1
            ;;
    esac
done

if [[ -n "$new_version" ]]; then
    if ! [[ "$new_version" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[a-zA-Z0-9]+)?$ ]]; then
        echo "error: '${new_version}' must look like 0.1.29 or 0.1.29-beta" >&2
        exit 1
    fi
    printf '%s\n' "$new_version" > VERSION
fi

if [[ ! -f VERSION ]]; then
    echo "error: VERSION file not found in $(pwd)" >&2
    exit 1
fi

VERSION=$(tr -d '[:space:]' < VERSION)
if [[ -z "$VERSION" ]]; then
    echo "error: VERSION file is empty" >&2
    exit 1
fi

# shields.io escapes hyphens as -- in the badge label path
BADGE_VERSION=${VERSION//-/--}

# CFBundleShortVersionString only accepts dotted integers — strip any -suffix
MARKETING_VERSION=${VERSION%%-*}

# -i.bak works on both BSD (macOS) and GNU sed; we remove the backup after
sed -i.bak -E \
    -e "s|Version-[0-9]+\.[0-9]+\.[0-9]+(--[a-zA-Z]+)?-blue|Version-${BADGE_VERSION}-blue|g" \
    -e "s|/releases/download/[^/\"]+/Druse-[^\"\)]+\.dmg|/releases/download/${VERSION}/Druse-${VERSION}.dmg|g" \
    -e "s|Download%20Druse%20[0-9]+\.[0-9]+\.[0-9]+(--[a-zA-Z]+)?|Download%20Druse%20${BADGE_VERSION}|g" \
    -e "s|alt=\"Download Druse [0-9]+\.[0-9]+\.[0-9]+(-[a-zA-Z]+)?\"|alt=\"Download Druse ${VERSION}\"|g" \
    README.md
rm -f README.md.bak

sed -i.bak -E \
    -e "s|^([[:space:]]*MARKETING_VERSION:[[:space:]]*\")[^\"]+(\".*)$|\1${MARKETING_VERSION}\2|" \
    project.yml
rm -f project.yml.bak

echo "VERSION      = ${VERSION}"
echo "README.md    synced"
echo "project.yml  MARKETING_VERSION → ${MARKETING_VERSION}"
