#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
toolchain_root="${COLMAP_MIGRAPHX_ROOT:-$repo_root/agents_files/toolchains/colmap_migraphx}"
source_dir="$toolchain_root/source"
build_dir="$toolchain_root/build"
install_dir="$toolchain_root/install"
provider_dir="$toolchain_root/runtime/ort_provider"
patch_file="$script_dir/patches/colmap_migraphx.patch"
colmap_commit="d3ccaf358e00936db2bd290f2623a652b00e80bb"
onnxruntime_version="1.27.1"
onnxruntime_lib="/usr/local/lib/libonnxruntime.so.$onnxruntime_version"
build_jobs="${BUILD_JOBS:-$(nproc)}"

if [[ ! -d "$source_dir/.git" ]]; then
    mkdir -p "$toolchain_root"
    git clone --filter=blob:none https://github.com/colmap/colmap.git "$source_dir"
    git -C "$source_dir" fetch --depth 1 origin "$colmap_commit"
    git -C "$source_dir" checkout --detach "$colmap_commit"
elif [[ "$(git -C "$source_dir" rev-parse HEAD)" != "$colmap_commit" ]]; then
    echo "Refusing to change existing source checkout at $source_dir (expected $colmap_commit)." >&2
    exit 1
fi

if ! git -C "$source_dir" apply --reverse --check "$patch_file" >/dev/null 2>&1; then
    if ! git -C "$source_dir" diff --quiet; then
        echo "Refusing to apply the MIGraphX patch to a modified checkout: $source_dir" >&2
        exit 1
    fi
    git -C "$source_dir" apply "$patch_file"
fi

mkdir -p "$build_dir" "$install_dir" "$provider_dir"
if [[ ! -f "$onnxruntime_lib" ]]; then
    echo "Expected matching ONNX Runtime library at $onnxruntime_lib" >&2
    exit 1
fi
cmake -S "$source_dir" -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$install_dir" \
    -DCMAKE_PREFIX_PATH=/usr/local \
    -DCUDA_ENABLED=OFF \
    -DHIP_ENABLED=ON \
    -DROCM_PATH=/opt/rocm-7.1.1 \
    -DONNX_ENABLED=ON \
    -DFETCH_ONNX=OFF \
    -DMIGRAPHX_ENABLED=ON \
    -DGUI_ENABLED=OFF \
    -DMVS_ENABLED=OFF \
    -DOPENGL_ENABLED=OFF \
    -DTESTS_ENABLED=OFF \
    -DDOWNLOAD_ENABLED=ON
cmake --build "$build_dir" --parallel "$build_jobs"
cmake --install "$build_dir" --prefix "$install_dir"

download_dir="$toolchain_root/downloads"
mkdir -p "$download_dir"
python3 -m pip download --disable-pip-version-check --no-deps --only-binary=:all: \
    --dest "$download_dir" "onnxruntime-migraphx==$onnxruntime_version"
wheel_files=("$download_dir"/onnxruntime_migraphx-"$onnxruntime_version"-*.whl)
if [[ ! -f "${wheel_files[0]}" ]]; then
    echo "Could not find the downloaded ONNX Runtime MIGraphX wheel." >&2
    exit 1
fi

python3 - "${wheel_files[0]}" "$provider_dir" <<'PY'
from pathlib import Path
import sys
import zipfile

wheel = Path(sys.argv[1])
output = Path(sys.argv[2])
with zipfile.ZipFile(wheel) as archive:
    names = archive.namelist()
    for library in ("libonnxruntime_providers_shared.so",
                    "libonnxruntime_providers_migraphx.so"):
        matches = [name for name in names if name.endswith("/" + library)]
        if len(matches) != 1:
            raise SystemExit(f"Expected one {library} in {wheel}, found {matches}")
        target = output / library
        target.write_bytes(archive.read(matches[0]))
        print(f"Staged {target}")
PY

cp -L "$onnxruntime_lib" "$provider_dir/$(basename "$onnxruntime_lib")"
ln -sfn "$(basename "$onnxruntime_lib")" "$provider_dir/libonnxruntime.so.1"
ln -sfn libonnxruntime.so.1 "$provider_dir/libonnxruntime.so"

echo "Built COLMAP with the ONNX Runtime MIGraphX provider at $install_dir/bin/colmap"
echo "Activate it with: source $script_dir/enable_colmap_migraphx.sh"
