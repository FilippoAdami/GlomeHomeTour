#!/usr/bin/env bash
# Source this file to use the project-local COLMAP binary and MIGraphX provider.

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "Source this file in bash: source $0" >&2
    exit 2
fi

_colmap_migraphx_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
_colmap_migraphx_repo_root="$(cd -- "$_colmap_migraphx_script_dir/../.." && pwd)"
_colmap_migraphx_root="${COLMAP_MIGRAPHX_ROOT:-$_colmap_migraphx_repo_root/agents_files/toolchains/colmap_migraphx}"
_colmap_migraphx_binary="$_colmap_migraphx_root/install/bin/colmap"
_colmap_migraphx_provider="$_colmap_migraphx_root/runtime/ort_provider"
_colmap_migraphx_ort_lib="$_colmap_migraphx_provider/libonnxruntime.so.1.27.1"

if [[ ! -x "$_colmap_migraphx_binary" || \
      ! -f "$_colmap_migraphx_provider/libonnxruntime_providers_migraphx.so" || \
      ! -f "$_colmap_migraphx_provider/libonnxruntime_providers_shared.so" || \
      ! -f "$_colmap_migraphx_ort_lib" ]]; then
    echo "COLMAP MIGraphX toolchain is incomplete. Run $_colmap_migraphx_script_dir/build_colmap_migraphx.sh first." >&2
    return 1
fi

export PATH="$_colmap_migraphx_root/install/bin:$PATH"
export COLMAP_FEATURE_EXTRACTION_USE_GPU=0
export COLMAP_FEATURE_MATCHING_TYPE="${COLMAP_FEATURE_MATCHING_TYPE:-SIFT_LIGHTGLUE}"
# MIGraphX compiles LightGlue for concrete keypoint counts. The provider cache
# used here does not distinguish the dynamic keypoint dimensions, so a cached
# graph can be reused for a different pair and abort with an output-shape
# mismatch. Keep matching on CPU by default and do not enable disk caching.
export COLMAP_FEATURE_MATCHING_USE_GPU="${COLMAP_FEATURE_MATCHING_USE_GPU:-0}"
if [[ -n "${COLMAP_MIGRAPHX_MODEL_CACHE_PATH:-}" ]]; then
    mkdir -p "$COLMAP_MIGRAPHX_MODEL_CACHE_PATH"
    export ORT_MIGRAPHX_MODEL_CACHE_PATH="$COLMAP_MIGRAPHX_MODEL_CACHE_PATH"
else
    unset ORT_MIGRAPHX_MODEL_CACHE_PATH
fi
_colmap_migraphx_ld_path="$_colmap_migraphx_provider"
_colmap_migraphx_existing_ld="${LD_LIBRARY_PATH:-}"
_colmap_migraphx_ld_dirs=(
    /usr/local/lib
    /opt/rocm-7.1.1/lib/migraphx/lib
    /opt/rocm-7.1.1/lib
    /opt/rocm/lib/migraphx/lib
    /opt/rocm/lib
)
for _colmap_migraphx_dir in "${_colmap_migraphx_ld_dirs[@]}"; do
    if [[ -d "$_colmap_migraphx_dir" && ":$_colmap_migraphx_ld_path:" != *":$_colmap_migraphx_dir:"* ]]; then
        _colmap_migraphx_ld_path="$_colmap_migraphx_ld_path:$_colmap_migraphx_dir"
    fi
done
export LD_LIBRARY_PATH="$_colmap_migraphx_ld_path${_colmap_migraphx_existing_ld:+:$_colmap_migraphx_existing_ld}"

unset _colmap_migraphx_script_dir _colmap_migraphx_repo_root _colmap_migraphx_binary
unset _colmap_migraphx_provider _colmap_migraphx_root _colmap_migraphx_ld_dirs _colmap_migraphx_dir
unset _colmap_migraphx_ort_lib
unset _colmap_migraphx_ld_path _colmap_migraphx_existing_ld
