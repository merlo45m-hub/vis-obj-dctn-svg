#!/data/data/com.termux/files/usr/bin/bash
# Smoke test for vis-obj-dctn-svg.
# Asserts the stages that must work and that a requested 3D stage fails loudly
# instead of the pipeline reporting success.
set -u

export KMP_DUPLICATE_LIB_OK="${KMP_DUPLICATE_LIB_OK:-TRUE}"
PY="${PYTHON:-python3}"
cd "$(dirname "$0")/.." || exit 2

TMP="${TMPDIR:-$HOME}/.smoke"
mkdir -p "$TMP"
fail=0
pass() { echo "PASS: $1"; }
bad() { echo "FAIL: $1"; fail=1; }

# 1. Detection
out="$("$PY" main.py detect test_image.jpg --confidence 0.3 2>&1)"
if echo "$out" | grep -q "Detected 1 objects" && echo "$out" | grep -q "cat"; then
    pass "detect finds the cat"
else
    bad "detect output unexpected"
    echo "$out" | sed -n '1,10p'
fi

# 2. SVG generation
"$PY" main.py svg "a simple red chair" --style auto > "$TMP/svg.svg" 2>"$TMP/svg.err"
rc=$?
if [ $rc -eq 0 ] && grep -q "<svg" "$TMP/svg.svg" && grep -q "</svg>" "$TMP/svg.svg" \
   && grep -Eq "<(path|circle|rect|ellipse|line|polygon|polyline)" "$TMP/svg.svg" \
   && [ "$(wc -c < "$TMP/svg.svg")" -gt 100 ]; then
    pass "svg produces a real SVG"
else
    bad "svg output unexpected"
    sed -n '1,5p' "$TMP/svg.err"
fi

# 3. Pipeline without 3D
if "$PY" main.py pipeline test_image.jpg --no-3d > "$TMP/pipe3d.log" 2>&1; then
    if grep -q "completed successfully" "$TMP/pipe3d.log"; then
        pass "pipeline without 3D succeeds"
    else
        bad "pipeline without 3D did not report success"
    fi
else
    bad "pipeline without 3D failed"
    sed -n '1,10p' "$TMP/pipe3d.log"
fi

# 4. Pipeline with 3D must fail loudly, not claim success
if "$PY" main.py pipeline test_image.jpg > "$TMP/pipe3don.log" 2>&1; then
    bad "pipeline with 3D reported success but 3D is a stub"
else
    if grep -qi "3D" "$TMP/pipe3don.log"; then
        pass "pipeline with 3D fails loudly"
    else
        bad "pipeline with 3D failed without a 3D error"
    fi
fi

# 5. Direct 3D must not silently produce a file
if "$PY" main.py to3d test_image.jpg --format glb > "$TMP/to3d.log" 2>&1; then
    if ls output/3d/*_3d.glb >/dev/null 2>&1; then
        bad "to3d claimed success without output"
    else
        bad "to3d exited 0 without a mesh"
    fi
else
    pass "to3d reports failure (stub not faking success)"
fi

if [ $fail -eq 0 ]; then
    echo "SMOKE TEST: PASS"
else
    echo "SMOKE TEST: FAIL"
fi
exit $fail