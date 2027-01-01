#!/bin/bash
# Build the CPU engine prototype (x14_cpu.cpp) for the host: core/cpu_engine/build.sh [mm|e0|<body tag>] OUT_DIR [--no-varinit] [--header-root DIR] [extra flags]
# (diffneusim.engine.cpu_lib.build runs it into the user's build cache)
# (a body tag, e.g. 3e0cfe8916ca_mmfloor: core/soft/gpu/generated/body_<tag>.cuh, as engine14's load_ext(body=...) builds it)
# k_mus_host_tables.inc is k_mus_host.cuh's host part VERBATIM (every line before its first launcher, which uses <<<>>>), closed by the
# namespace's brace: the muscle tables are built by the header's own code, never by a copy. Prints the library's path.
set -euo pipefail
V=${1:-mm}; O=${2:?OUT_DIR}; shift 2 || true
NOVI=0; HROOT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --no-varinit) NOVI=1; shift ;;
    --header-root) HROOT=${2:?--header-root DIR}; shift 2 ;;
    *) break ;;
  esac
done
R=$(cd "$(dirname "$0")/../.." && pwd)   # the package directory (this script is <package>/core/cpu_engine/build.sh)
H=$R/core/soft/gpu/k_mus_host.cuh
mkdir -p "$O"
cut=$(grep -n '^// one substep k of the 14x reverse' "$H" | head -1 | cut -d: -f1)
[ -n "$cut" ] || { echo "build.sh: k_mus_host.cuh's first launcher comment not found"; exit 1; }
{ head -n $((cut - 1)) "$H"; echo "}  // namespace js::soft::gpu (closed by build.sh)"; } > "$O/k_mus_host_tables.inc"
# adj14_tl14.inc: adj14.cuh's tape layout (its namespace line through the #endif that closes TL14's #if), verbatim: the shared kernel block
# static_asserts the binding's layout against it, and the rest of adj14.cuh (the adjoint and its <<<>>> launcher) is not the CPU engine's
A=$R/core/soft/gpu/adj14.cuh
s=$(grep -n '^namespace d16::adj14 {' "$A" | head -1 | cut -d: -f1)
e=$(awk -v s="$s" 'NR > s && /^#endif/ { print NR; exit }' "$A")
[ -n "$s" ] && [ -n "$e" ] || { echo "build.sh: adj14.cuh's TL14 block not found"; exit 1; }
{ sed -n "${s},${e}p" "$A"; echo "}  // namespace d16::adj14 (closed by build.sh)"; } > "$O/adj14_tl14.inc"
F=(); [ "$V" = mm ] && F+=(-DD16_X14_MMFLOOR)
HINC=(); [ -n "$HROOT" ] && HINC=(-I "$HROOT")
if [ "$V" != mm ] && [ "$V" != e0 ]; then
  if [ -n "$HROOT" ]; then
    BH=$HROOT/soft/gpu/generated/body_$V.cuh
  else
    BH=$R/core/soft/gpu/generated/body_$V.cuh
  fi
  [ -f "$BH" ] || { echo "build.sh: no body header $BH"; exit 1; }
  F+=("-DD16_BODY_HEADER=\"soft/gpu/generated/body_$V.cuh\"")
  grep -q '^#define D16_BODY_NV \(6[5-9]\|[7-9][0-9]\|[1-9][0-9][0-9]\)' "$BH" && F+=(-DD16_NV_GT64)
fi
# -ftrivial-auto-var-init=pattern, always: every local the kernels leave uninitialized is filled with a pattern, so the
# CPU engine shows a read of one instead of the fiber stacks' lucky zeros (the first k_act14_vjp's accumulators: NaN on the GPU, a pass here).
# A compiler without it (GCC < 12) is refused unless the caller passes --no-varinit (the option DN_CPU_NO_VARINIT=1 for the viewer;
# diffneusim-experiments's walking reads pass it, as the paper's reads were built); the opt-out is printed with the build.
VI=(-ftrivial-auto-var-init=pattern)
if [ $NOVI = 1 ]; then
  echo "build.sh: WITHOUT -ftrivial-auto-var-init=pattern (--no-varinit)" >&2
  VI=()
elif ! echo 'int main() { return 0; }' | ${CXX:-c++} -x c++ -ftrivial-auto-var-init=pattern -fsyntax-only - 2> /dev/null; then
  echo "build.sh: ${CXX:-c++} lacks -ftrivial-auto-var-init=pattern (GCC >= 12 or clang): set CXX to such a compiler, or build without it (the option DN_CPU_NO_VARINIT=1, or the viewer's --cpu-no-varinit)" >&2
  exit 1
fi
# -ffp-contract=off: diffneusim/_cache.py's HOST_FLAGS (the numbers do not depend on whether the compiler fuses multiplies and adds), so
# neither -O3 nor an extra flag such as -march=native changes them
${CXX:-c++} -std=c++17 -O3 -ffp-contract=off -fPIC -shared -pthread ${VI[@]+"${VI[@]}"} ${F[@]+"${F[@]}"} "$@" -I "$R/core/cpu_engine/fiber" -I "$O" ${HINC[@]+"${HINC[@]}"} -I "$R/core" -I "$R/core/include" \
  -I "$R/core/soft/gpu" "$R/core/cpu_engine/x14_cpu.cpp" -o "$O/libx14cpu_$V.so"
echo "$O/libx14cpu_$V.so"
