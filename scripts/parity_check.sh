#!/usr/bin/env bash
# Compare a parity_lab scene across Bevy wgpu, flo Vulkan and flo OpenGL by RMSE.
#
#   scripts/parity_check.sh <scene> [threshold]
#
# Renders the scene in three modes, screenshots each window, crops the title
# bar, and reports PASS/FAIL for the three pairs (flo-vk vs bevy, flo-gl vs
# bevy, flo-vk vs flo-gl). Requires: cargo build already done, X/XWayland,
# ImageMagick (import/convert/compare/identify), xwininfo.
#
# Env overrides:
#   FLO_EXAMPLE_BIN  path to the built example (default target/release/examples/parity_lab)
#   SETTLE           seconds to wait before capture (default 8)
#   CROP_TOP         pixels of window title bar to drop (default 90)
#
# To add a scene: add a `SCENE=<name>` branch in examples/parity_lab.rs with a
# STATIC camera (no per-frame animation), then run this with that name.
set -u

SCENE="${1:-basic}"
# Shadow/AA scenes differ more between rasterizers; caller can loosen.
THRESH="${2:-0.08}"
FLO_THRESH="0.03"   # flo-vk vs flo-gl should be tighter

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${FLO_EXAMPLE_BIN:-$ROOT/target/release/examples/parity_lab}"
SETTLE="${SETTLE:-8}"
CROP_TOP="${CROP_TOP:-90}"
OUT="$(mktemp -d)"

if [[ ! -x "$BIN" ]]; then
  echo "error: example binary not found: $BIN"
  echo "build it first: cargo build --release --example parity_lab"
  exit 2
fi

# render <label> <env-assignments...> — run, screenshot, crop → $OUT/<label>.png
render() {
  local label="$1"; shift
  env -u WAYLAND_DISPLAY SCENE="$SCENE" "$@" "$BIN" >"$OUT/$label.log" 2>&1 &
  local pid=$!
  sleep "$SETTLE"
  local wid
  wid=$(xwininfo -root -tree 2>/dev/null | grep '"parity_lab"' | head -1 | awk '{print $1}')
  if [[ -z "$wid" ]]; then
    echo "  ! $label: window not found (see $OUT/$label.log)"
    kill "$pid" 2>/dev/null
    return 1
  fi
  import -window "$wid" "$OUT/$label.raw.png" 2>/dev/null
  kill "$pid" 2>/dev/null
  wait "$pid" 2>/dev/null
  # Drop the title bar so the comparison is content-only.
  local h
  h=$(identify -format '%h' "$OUT/$label.raw.png")
  convert "$OUT/$label.raw.png" -crop "x$((h - CROP_TOP))+0+$CROP_TOP" +repage "$OUT/$label.png"
}

# rmse a b → normalized [0,1] RMSE (empty on error)
rmse() {
  compare -metric RMSE "$OUT/$1.png" "$OUT/$2.png" null: 2>&1 |
    sed -n 's/.*(\([0-9.]*\)).*/\1/p'
}

verdict() {
  local name="$1" val="$2" lim="$3"
  if [[ -z "$val" ]]; then
    echo "  FAIL $name — could not compare"
    return 1
  fi
  if awk "BEGIN{exit !($val <= $lim)}"; then
    printf "  PASS %-22s RMSE %.4f (<= %.2f)\n" "$name" "$val" "$lim"
    return 0
  else
    printf "  FAIL %-22s RMSE %.4f (>  %.2f)\n" "$name" "$val" "$lim"
    return 1
  fi
}

echo "scene: $SCENE  (threshold $THRESH, flo×flo $FLO_THRESH)"
render bevy   BACKEND=bevy                     || exit 1
render flo_vk BACKEND=flo FLO_BACKEND=vulkan    || exit 1
render flo_gl BACKEND=flo FLO_BACKEND=opengl    || exit 1

fails=0
verdict "flo-vulkan vs bevy" "$(rmse flo_vk bevy)"   "$THRESH"     || fails=$((fails+1))
verdict "flo-opengl vs bevy" "$(rmse flo_gl bevy)"   "$THRESH"     || fails=$((fails+1))
verdict "flo-vk vs flo-gl"   "$(rmse flo_vk flo_gl)" "$FLO_THRESH" || fails=$((fails+1))

# Side-by-side for eyeballing when something fails.
montage "$OUT/bevy.png" "$OUT/flo_vk.png" "$OUT/flo_gl.png" \
  -tile 3x1 -geometry +4+4 -title "$SCENE: bevy | flo-vk | flo-gl" \
  "$OUT/compare_$SCENE.png" 2>/dev/null
echo "  montage: $OUT/compare_$SCENE.png"

if [[ $fails -eq 0 ]]; then
  echo "RESULT: PASS"
  exit 0
else
  echo "RESULT: FAIL ($fails pair(s))"
  exit 1
fi
