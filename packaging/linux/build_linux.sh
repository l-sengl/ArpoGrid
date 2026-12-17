#!/usr/bin/env bash
# Build portable Linux `PolarsGrid` bundle via PyInstaller, run smoke tests,
# and package a `.tar.gz` archive with SHA-256 checksum.
#
# Usage (from repository root on Linux):
#   bash packaging/linux/build_linux.sh
#
# Optional environment variables:
#   POLARSGRID_RELEASE_VERSION  Override version label in output filename
#   POLARSGRID_LINUX_ARCH       Target arch label (defaults to `uname -m`, e.g. x86_64)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

if command -v uv >/dev/null 2>&1; then
    PYTHON_RUN=(uv run python)
    PYINSTALLER_RUN=(uv run pyinstaller)
else
    PYTHON_RUN=(python3)
    PYINSTALLER_RUN=(pyinstaller)
fi

PYPROJECT_VERSION="$("${PYTHON_RUN[@]}" -c "import tomllib, pathlib; print(tomllib.loads(pathlib.Path('pyproject.toml').read_text(encoding='utf-8'))['project']['version'])")"
APP_VERSION="${POLARSGRID_RELEASE_VERSION:-${PYPROJECT_VERSION}}"
ARCH="${POLARSGRID_LINUX_ARCH:-$(uname -m)}"
DIST_DIR="${REPO_ROOT}/dist"
BUNDLE_DIR="${DIST_DIR}/PolarsGrid"
APP_BIN="${BUNDLE_DIR}/PolarsGrid"
TAR_NAME="PolarsGrid-${APP_VERSION}-linux-${ARCH}.tar.gz"
TAR_PATH="${DIST_DIR}/${TAR_NAME}"

echo "==> Building PolarsGrid ${APP_VERSION} for Linux (${ARCH})"

# 1. Ensure PNG icon exists
if [[ ! -f "${SCRIPT_DIR}/PolarsGrid.png" ]]; then
    echo "==> Generating Linux PNG icon..."
    "${PYTHON_RUN[@]}" "${REPO_ROOT}/packaging/macos/generate_icon.py" --png "${SCRIPT_DIR}/PolarsGrid.png"
fi

# 2. Build PolarsGrid bundle with PyInstaller
rm -rf "${BUNDLE_DIR}" "${TAR_PATH}" "${TAR_PATH}.sha256"
"${PYINSTALLER_RUN[@]}" --noconfirm --clean "${SCRIPT_DIR}/PolarsGrid.spec"

if [[ ! -x "${APP_BIN}" ]]; then
    echo "ERROR: Expected executable not found at ${APP_BIN}" >&2
    exit 1
fi

# Include desktop launcher metadata and icon inside the portable directory
cp "${SCRIPT_DIR}/PolarsGrid.png" "${BUNDLE_DIR}/PolarsGrid.png"
cp "${SCRIPT_DIR}/polarsgrid.desktop" "${BUNDLE_DIR}/polarsgrid.desktop"

# 3. Validate bundled locales
echo "==> Validating bundle structure..."
LOCALES_DE="$(find "${BUNDLE_DIR}" -path "*/csv_editor/locales/de.json" -print -quit)"
LOCALES_EN="$(find "${BUNDLE_DIR}" -path "*/csv_editor/locales/en.json" -print -quit)"
if [[ -z "${LOCALES_DE}" || -z "${LOCALES_EN}" ]]; then
    echo "ERROR: Bundled locales (de.json / en.json) not found inside ${BUNDLE_DIR}" >&2
    exit 1
fi
echo "    Found bundled locales at: $(dirname "${LOCALES_DE}")"

# 4. Smoke tests (CLI --version, CLI run --help, headless recipe, and offscreen GUI)
echo "==> Running bundle smoke tests..."
"${APP_BIN}" --version
"${APP_BIN}" run --help >/dev/null

SMOKE_TMP="$(mktemp -d)"
trap 'rm -rf "${SMOKE_TMP}"' EXIT
cat > "${SMOKE_TMP}/in.csv" <<'EOF'
id;name
1;alice
2;bob
EOF
cat > "${SMOKE_TMP}/recipe.csvrecipe.json" <<'EOF'
{
  "version": 1,
  "name": "smoke",
  "source_name": "in.csv",
  "import_config": {"delimiter": ";", "encoding": "utf-8", "has_header": true},
  "export_config": {"delimiter": ";", "encoding": "utf-8", "include_header": true},
  "steps": [
    {"op": "transform_text", "params": {"col_names": ["name"], "mode": "upper"}}
  ]
}
EOF
"${APP_BIN}" run "${SMOKE_TMP}/recipe.csvrecipe.json" --input "${SMOKE_TMP}/in.csv" --output "${SMOKE_TMP}/out.csv"
grep -q "ALICE" "${SMOKE_TMP}/out.csv"
echo "    Headless recipe smoke test passed."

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

# 5. Package .tar.gz archive and SHA-256 checksum
echo "==> Creating archive: ${TAR_PATH}"
tar -czf "${TAR_PATH}" -C "${DIST_DIR}" PolarsGrid
(cd "${DIST_DIR}" && sha256sum "${TAR_NAME}" > "${TAR_NAME}.sha256")
echo "==> Done: ${TAR_PATH}"
cat "${TAR_PATH}.sha256"
