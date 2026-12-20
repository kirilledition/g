#!/usr/bin/env bash
# Build from the source distribution and exercise only the prepared wheel.
set -euo pipefail
umask 077
checkout="$(cd "$(dirname "$0")/../.." && pwd -P)"
directory="$(realpath -m "${1:?Supply a new directory outside the checkout}")"
if [[ "$directory" == "$checkout" || "$directory" == "$checkout/"* ]]; then
    echo "Use a new package directory outside the checkout" >&2
    exit 1
fi
mkdir "$directory"
mkdir "$directory"/{artifacts,raw,tmp}
cd "$checkout"
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE VIRTUAL_ENV UV_PROJECT_ENVIRONMENT
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$directory/tmp"
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-$(git log -1 --format=%ct)}"
uv venv --python "${PYTHON_VERSION:-3.14}" "$directory/env"
python="$directory/env/bin/python"
uv export --frozen --only-group workbench-build --no-emit-project --output-file "$directory/build.txt" >/dev/null
uv export --frozen --no-dev --no-emit-project --output-file "$directory/runtime.txt" >/dev/null
build=(uv build --python "$python" --build-constraints "$directory/build.txt" --require-hashes)
"${build[@]}" --sdist --out-dir "$directory/artifacts" .
source_archive=("$directory"/artifacts/g-*.tar.gz)
test "${#source_archive[@]}" = 1
contents="$directory/sdist-files"
tar -tzf "${source_archive[0]}" | cut -d/ -f2- > "$contents"
for path in build.rs Cargo.lock uv.lock src/g/_core.pyi; do
    grep -Fx "$path" "$contents"
done
if grep -Eq '(^|/)(\.cargo|\.git|\.venv|data|reference|results)(/|$)|\.(so|pyc|bgen|parquet)$' "$contents"; then
    echo "Unexpected files in source distribution" >&2
    exit 1
fi

# The sdist excludes the checkout's Cargo overrides. Keep runner paths out of diagnostics.
(
    cd "$directory"
    # C/C++ objects can retain their source directories in debug sections even after Rust remapping.
    export CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_PROFILE_RELEASE_STRIP=symbols
    export RUSTFLAGS="${RUSTFLAGS:-} -Ctarget-cpu=x86-64 -Clink-arg=-fuse-ld=mold \
--remap-path-prefix=$HOME=/home/build --remap-path-prefix=$directory=/build \
--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/target/cargo"
    "${build[@]}" --wheel --out-dir "$directory/raw" "${source_archive[0]}"
)
"$python" -B -m tooling.release.prepare -- "$directory"/raw/g-*.whl "$directory/artifacts"
cd "$directory/artifacts"
sha256sum g-*.tar.gz g-*.whl > SHA256SUMS
uv pip install --python "$python" --require-hashes --no-deps -r "$directory/runtime.txt"
uv pip install --python "$python" --no-deps g-*.whl
uv pip check --python "$python"
"$python" -IB - "$directory" "$HOME" "${CARGO_HOME:-$HOME/.cargo}" <<'PY'
import importlib.resources
import os
import sys

package = importlib.resources.files("g")
assert package.joinpath("_core.pyi").is_file()
(extension,) = (item for item in package.iterdir() if item.name.startswith("_core.") and item.name.endswith(".so"))
payload = extension.read_bytes()
if any(os.fsencode(os.path.realpath(path)) + b"/" in payload for path in sys.argv[1:]):
    raise SystemExit("Installed native extension contains a local build path")
PY
version=$("$python" -IB -c 'import importlib.metadata; print(importlib.metadata.version("g"))')
console="$directory/env/bin/g"
"$console" --version | tee g-version.txt
test "$(cat g-version.txt)" = "g $version"
"$console" --help | tee g-help.txt
"$console" regenie --help | tee g-regenie-help.txt
cd "$checkout"
"$python" -B -m tooling.release.materials -- "${source_archive[0]}" \
    "$directory"/raw/g-*.whl "$directory"/artifacts/g-*.whl | tee "$directory/artifacts/materials.txt"
"$python" -B -m tooling.release.smoke "$directory/smoke" | tee "$directory/artifacts/smoke.txt"
(cd "$directory/artifacts" && sha256sum --check SHA256SUMS)
