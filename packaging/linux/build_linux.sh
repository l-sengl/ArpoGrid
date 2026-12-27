#!/usr/bin/env bash
# Build portable Linux `ArpoGrid` bundle via PyInstaller, run smoke tests,
# and package a `.tar.gz` archive with SHA-256 checksum.
#
# Usage (from repository root on Linux):
#   bash packaging/linux/build_linux.sh
#
# Optional environment variables:
#   ARPOGRID_RELEASE_VERSION  Override version label in output filename
#   ARPOGRID_LINUX_ARCH       Target arch label (defaults to `uname -m`, e.g. x86_64)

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
ARCH="${ARPOGRID_LINUX_ARCH:-$(uname -m)}"
if [[ ! "${APP_VERSION}" =~ ^[0-9A-Za-z._-]+$ ]]; then
    echo "ERROR: Invalid ARPOGRID_RELEASE_VERSION '${APP_VERSION}' (allowed: ^[0-9A-Za-z._-]+$)" >&2
    exit 1
fi
case "${ARCH}" in
    x86_64|aarch64|arm64) ;;
    *)
        echo "ERROR: Unsupported ARPOGRID_LINUX_ARCH '${ARCH}' (allowed: x86_64, aarch64, arm64)" >&2
        exit 1
        ;;
esac
DIST_DIR="${REPO_ROOT}/dist"
BUNDLE_DIR="${DIST_DIR}/ArpoGrid"
APP_BIN="${BUNDLE_DIR}/ArpoGrid"
TAR_NAME="ArpoGrid-${APP_VERSION}-linux-${ARCH}.tar.gz"
TAR_PATH="${DIST_DIR}/${TAR_NAME}"

echo "==> Building ArpoGrid ${APP_VERSION} for Linux (${ARCH})"

INIT_PY="${REPO_ROOT}/src/csv_editor/__init__.py"
INIT_PY_BACKUP=""
SMOKE_TMP=""
_cleanup() {
    if [[ -n "${INIT_PY_BACKUP}" && -f "${INIT_PY_BACKUP}" ]]; then
        cp "${INIT_PY_BACKUP}" "${INIT_PY}"
        rm -f "${INIT_PY_BACKUP}"
        INIT_PY_BACKUP=""
    fi
    if [[ -n "${SMOKE_TMP}" && -d "${SMOKE_TMP}" ]]; then
        rm -rf "${SMOKE_TMP}"
        SMOKE_TMP=""
    fi
}
trap _cleanup EXIT

# 1. Ensure PNG icon exists
if [[ ! -f "${SCRIPT_DIR}/ArpoGrid.png" ]]; then
    echo "==> Generating Linux PNG icon..."
    "${PYTHON_RUN[@]}" "${REPO_ROOT}/packaging/macos/generate_icon.py" --png "${SCRIPT_DIR}/ArpoGrid.png"
fi

# 2. Build ArpoGrid bundle with PyInstaller (stamping release version if overridden)
rm -rf "${BUNDLE_DIR}" "${TAR_PATH}" "${TAR_PATH}.sha256"
INIT_PY_BACKUP="$(mktemp)"
cp "${INIT_PY}" "${INIT_PY_BACKUP}"
"${PYTHON_RUN[@]}" - "${INIT_PY}" "${APP_VERSION}" <<'PY'
import pathlib, re, sys
p = pathlib.Path(sys.argv[1])
ver = sys.argv[2]
text = p.read_text(encoding="utf-8")
updated = re.sub(r'(?m)^__version__\s*=\s*"[^"]*"', f'__version__ = "{ver}"', text)
if updated != text:
    p.write_text(updated, encoding="utf-8", newline="\n")
PY
"${PYINSTALLER_RUN[@]}" --noconfirm --clean "${SCRIPT_DIR}/ArpoGrid.spec"
cp "${INIT_PY_BACKUP}" "${INIT_PY}"
rm -f "${INIT_PY_BACKUP}"
INIT_PY_BACKUP=""

if [[ ! -x "${APP_BIN}" ]]; then
    echo "ERROR: Expected executable not found at ${APP_BIN}" >&2
    exit 1
fi

# Include desktop launcher metadata and icon inside the portable directory
cp "${SCRIPT_DIR}/ArpoGrid.png" "${BUNDLE_DIR}/ArpoGrid.png"
cp "${SCRIPT_DIR}/arpogrid.desktop" "${BUNDLE_DIR}/arpogrid.desktop"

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
VERSION_OUT="$("${APP_BIN}" --version)"
if [[ "${VERSION_OUT}" != "ArpoGrid ${APP_VERSION}" ]]; then
    echo "ERROR: CLI --version mismatch (expected 'ArpoGrid ${APP_VERSION}', got '${VERSION_OUT}')" >&2
    exit 1
fi
echo "    CLI --version smoke test passed: ${VERSION_OUT}"
"${APP_BIN}" run --help >/dev/null

SMOKE_TMP="$(mktemp -d)"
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
tar -czf "${TAR_PATH}" -C "${DIST_DIR}" ArpoGrid
(cd "${DIST_DIR}" && sha256sum "${TAR_NAME}" > "${TAR_NAME}.sha256")
echo "==> Done: ${TAR_PATH}"
cat "${TAR_PATH}.sha256"
