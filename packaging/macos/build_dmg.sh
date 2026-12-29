#!/usr/bin/env bash
# Build `ArpoGrid.app` via PyInstaller, run smoke tests, package a `.dmg` image,
# and optionally code-sign + notarize when Apple Developer credentials are set.
#
# Usage (from repository root on macOS):
#   bash packaging/macos/build_dmg.sh
#
# Optional environment variables:
#   ARPOGRID_MACOS_ARCH   Target arch label (defaults to `uname -m`, e.g. arm64)
#   APPLE_DEVELOPER_ID      Developer ID Application identity for `codesign`
#   APPLE_ID                Apple ID email for `xcrun notarytool`
#   APPLE_APP_PASSWORD      App-specific password for `xcrun notarytool`
#   APPLE_TEAM_ID           10-character Apple Developer Team ID

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

if command -v uv >/dev/null 2>&1; then
    PYTHON_RUN=(uv run --extra dev python)
    PYINSTALLER_RUN=(uv run --extra dev pyinstaller)
else
    PYTHON_RUN=(python3)
    PYINSTALLER_RUN=(pyinstaller)
fi

PYPROJECT_VERSION="$("${PYTHON_RUN[@]}" -c "import tomllib, pathlib; print(tomllib.loads(pathlib.Path('pyproject.toml').read_text(encoding='utf-8'))['project']['version'])")"
APP_VERSION="${ARPOGRID_RELEASE_VERSION:-${PYPROJECT_VERSION}}"
ARCH="${ARPOGRID_MACOS_ARCH:-$(uname -m)}"
if [[ ! "${APP_VERSION}" =~ ^[0-9A-Za-z._-]+$ ]]; then
    echo "ERROR: Invalid ARPOGRID_RELEASE_VERSION '${APP_VERSION}' (allowed: ^[0-9A-Za-z._-]+$)" >&2
    exit 1
fi
case "${ARCH}" in
    arm64|x86_64|universal2) ;;
    *)
        echo "ERROR: Unsupported ARPOGRID_MACOS_ARCH '${ARCH}' (allowed: arm64, x86_64, universal2)" >&2
        exit 1
        ;;
esac
DIST_DIR="${REPO_ROOT}/dist"
APP_BUNDLE="${DIST_DIR}/ArpoGrid.app"
APP_BIN="${APP_BUNDLE}/Contents/MacOS/ArpoGrid"
DMG_NAME="ArpoGrid-${APP_VERSION}-macos-${ARCH}.dmg"
DMG_PATH="${DIST_DIR}/${DMG_NAME}"

echo "==> Building ArpoGrid ${APP_VERSION} for macOS (${ARCH})"

# 1. Ensure .icns icon exists
if [[ ! -f "${SCRIPT_DIR}/ArpoGrid.icns" ]]; then
    echo "==> Generating macOS icon..."
    "${PYTHON_RUN[@]}" "${SCRIPT_DIR}/generate_icon.py" "${SCRIPT_DIR}/ArpoGrid.icns"
fi

# 2. Build ArpoGrid.app with PyInstaller
rm -rf "${DIST_DIR}/ArpoGrid" "${APP_BUNDLE}" "${DMG_PATH}" "${DMG_PATH}.sha256"
ARPOGRID_RELEASE_VERSION="${APP_VERSION}" "${PYINSTALLER_RUN[@]}" --noconfirm --clean "${SCRIPT_DIR}/ArpoGrid.spec"

if [[ ! -d "${APP_BUNDLE}" ]]; then
    echo "ERROR: Expected app bundle not found at ${APP_BUNDLE}" >&2
    exit 1
fi

# 3. Validate Info.plist and bundled locales
echo "==> Validating bundle structure..."
plutil -lint "${APP_BUNDLE}/Contents/Info.plist"

LOCALES_FOUND="$(find "${APP_BUNDLE}" -path "*/csv_editor/locales/de.json" -print -quit)"
if [[ -z "${LOCALES_FOUND}" ]]; then
    echo "ERROR: Bundled locales/de.json not found inside ${APP_BUNDLE}" >&2
    exit 1
fi
LOCALES_EN_FOUND="$(find "${APP_BUNDLE}" -path "*/csv_editor/locales/en.json" -print -quit)"
if [[ -z "${LOCALES_EN_FOUND}" ]]; then
    echo "ERROR: Bundled locales/en.json not found inside ${APP_BUNDLE}" >&2
    exit 1
fi
echo "    Found bundled locales at: $(dirname "${LOCALES_FOUND}")"

# 4. Smoke tests (CLI --version, CLI run --help, and offscreen GUI launch check)
echo "==> Running bundle smoke tests..."
"${APP_BIN}" --version
"${APP_BIN}" run --help >/dev/null

# Verify headless recipe execution inside the frozen app (validates polars + pyarrow + locales)
SMOKE_TMP="$(mktemp -d)"
NOTARY_PROFILE=""
cleanup() {
    if [[ -n "${NOTARY_PROFILE}" ]]; then
        security delete-generic-password -s "${NOTARY_PROFILE}" >/dev/null 2>&1 || true
    fi
    rm -rf "${SMOKE_TMP}"
}
trap cleanup EXIT
cat > "${SMOKE_TMP}/in.csv" <<'EOF'
id;name
1;alice
2;bob
EOF
cat > "${SMOKE_TMP}/recipe.csvrecipe.json" <<'EOF'
{
  "version": 1,
  "name": "smoke",
  "import_config": {"delimiter": ";", "encoding": "utf-8", "has_header": true},
  "export_config": {"delimiter": ";", "encoding": "utf-8", "include_header": true},
  "steps": [
    {"kind": "trim", "params": {"cols": ["name"], "mode": "upper"}, "label": "Uppercase name", "enabled": true}
  ]
}
EOF
"${APP_BIN}" run "${SMOKE_TMP}/recipe.csvrecipe.json" --input "${SMOKE_TMP}/in.csv" --output "${SMOKE_TMP}/out.csv"
grep -q "ALICE" "${SMOKE_TMP}/out.csv"
echo "    Headless recipe smoke test passed."

# Offscreen GUI startup smoke test (launches Qt window offscreen briefly and verifies no immediate crash)
QT_QPA_PLATFORM=offscreen "${APP_BIN}" >/dev/null 2>&1 &
GUI_PID=$!
sleep 3
if kill -0 "${GUI_PID}" 2>/dev/null; then
    kill "${GUI_PID}" 2>/dev/null || true
    wait "${GUI_PID}" 2>/dev/null || true
    echo "    Offscreen GUI startup smoke test passed."
else
    wait "${GUI_PID}" || {
        echo "ERROR: Offscreen GUI smoke test exited prematurely." >&2
        exit 1
    }
fi

# 5. Optional Code Signing
ENTITLEMENTS_PLIST="${SCRIPT_DIR}/entitlements.plist"
if [[ -n "${APPLE_DEVELOPER_ID:-}" ]]; then
    echo "==> Code-signing ${APP_BUNDLE} with identity: ${APPLE_DEVELOPER_ID}"
    CODESIGN_ARGS=(--force --deep --options runtime --timestamp)
    if [[ -f "${ENTITLEMENTS_PLIST}" ]]; then
        CODESIGN_ARGS+=(--entitlements "${ENTITLEMENTS_PLIST}")
    fi
    codesign "${CODESIGN_ARGS[@]}" \
        --sign "${APPLE_DEVELOPER_ID}" \
        "${APP_BUNDLE}"
    codesign --verify --deep --strict --verbose=2 "${APP_BUNDLE}"
    echo "    Code signature verified."
else
    echo "==> Skipping code signing (APPLE_DEVELOPER_ID not set; producing unsigned community build)."
fi

# 6. Create compressed DMG with /Applications symlink
echo "==> Creating DMG image: ${DMG_PATH}"
DMG_STAGING="${SMOKE_TMP}/dmg_root"
mkdir -p "${DMG_STAGING}"
cp -R "${APP_BUNDLE}" "${DMG_STAGING}/ArpoGrid.app"
ln -s /Applications "${DMG_STAGING}/Applications"

hdiutil create \
    -volname "ArpoGrid" \
    -srcfolder "${DMG_STAGING}" \
    -ov \
    -format UDZO \
    "${DMG_PATH}"

# 7. Optional DMG Signing & Apple Notarization
if [[ -n "${APPLE_DEVELOPER_ID:-}" ]]; then
    codesign --force --timestamp --sign "${APPLE_DEVELOPER_ID}" "${DMG_PATH}"
fi

if [[ -n "${APPLE_DEVELOPER_ID:-}" && -n "${APPLE_ID:-}" && -n "${APPLE_APP_PASSWORD:-}" && -n "${APPLE_TEAM_ID:-}" ]]; then
    NOTARY_PROFILE="arpogrid-notary-$$"
    echo "==> Storing temporary notarytool keychain profile..."
    printf '%s\n' "${APPLE_APP_PASSWORD}" | xcrun notarytool store-credentials "${NOTARY_PROFILE}" \
        --apple-id "${APPLE_ID}" \
        --team-id "${APPLE_TEAM_ID}" \
        --password -
    echo "==> Submitting ${DMG_NAME} for Apple notarization..."
    xcrun notarytool submit "${DMG_PATH}" \
        --keychain-profile "${NOTARY_PROFILE}" \
        --wait
    echo "==> Stapling notarization ticket..."
    xcrun stapler staple "${DMG_PATH}"
    xcrun stapler validate "${DMG_PATH}"
else
    echo "==> Skipping Apple notarization (Apple Developer secrets not fully configured)."
fi

# 8. Emit SHA-256 checksum
(cd "${DIST_DIR}" && shasum -a 256 "${DMG_NAME}" > "${DMG_NAME}.sha256")
echo "==> Done: ${DMG_PATH}"
cat "${DMG_PATH}.sha256"
