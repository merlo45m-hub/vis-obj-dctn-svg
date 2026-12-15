# Algorithms, modules, and engines

This layer gives the studio a proper place for the three things that are currently scattered: reusable algorithms, capability modules, and runtime engines. The goal is systematic improvement of model tools and reasoning, with an explicit fallback procedure — not a pile of special cases inside `to3d/`, `svg_gen/`, or the CLI.

## Placement

```text
engines/
  algorithms/       pure, deterministic logic (planning, selection/fallback policy)
  modules/           capability contracts (detection, reasoning)
  base.py            Engine / Module / FallbackPolicy / ExecutionResult
  registry.py        module registration and deterministic engine ordering
  fallback.py        ordered execution, attempt records, fallback, actionable failure

detection/           implementations: YOLOv10n ONNX + OpenCV contour fallback
orchestrator/tools.py tool registry/schemas/output contracts
```

Existing capability packages stay where they are. Modules reference them through tool names or callables. The engine layer owns selection/fallback; the capability packages own their actual computation. The orchestrator/CLI calls modules, not scattered model code.

## Contracts

- **Algorithm** — pure, deterministic, no model/IO. Current examples: `plan_from_detections` and the selection/fallback policy in `engines/algorithms/`.
- **Module** — a capability with an input schema, output contract, required capabilities, primary engine, and optional fallback engines. Example: `detection` (YOLOv10n primary, contour fallback) and `reasoning` (deterministic plan).
- **Engine** — one executable way to satisfy a module: `tool` (tool-registry name) or `invoke` (callable). It has priority, cost, local flag, fidelity (`primary`/`fallback`), capabilities, and notes. Non-local engines are skipped when `no_cloud` is set; fake tools are skipped in production modules.
- **FallbackPolicy** — max attempts, allow lower fidelity, no cloud, preserve artifacts.
- **ExecutionResult** — success, chosen engine, `fallback_used`, fallback reason, every attempt (status/duration/error/skip), data, error, warnings, elapsed time.

Selection is deterministic: priority, then cost, then name. The first engine that produces a valid output contract wins. If the primary fails or is skipped, the next engine is tried. If all fail, the result is explicitly unsuccessful and the error includes the reasons. There is no silent substitution and no cloud fallback.

## Fallback procedure

1. Validate module parameters against the input schema. Invalid parameters run no engines.
2. Order engines by policy; skip non-local engines under `no_cloud`; skip fake tools in production modules.
3. Execute an engine. For tool engines, the existing tool registry validates arguments and output contracts. For callable engines, the engine layer validates the module output contract.
4. On a valid result, record the attempt and return. If it is not the primary, record `fallback_used` and the earlier failure reason.
5. On failure/skip, record the attempt and continue.
6. If all attempts fail, return `success: false` with every attempt and a combined actionable error. Keep artifacts/records; do not invent a result.

Current detection fallback is real but deliberately limited: OpenCV contours produce generic `object` boxes, not COCO classes. It can return zero or include false positives. The execution record must show that the generic fallback was used. A future general-object fallback should be a real local detector/model with its own evaluation, not a relabel of the contour path.

## Current wiring and verified runs (2026-12-09)

- Primary: `python main.py engines detect test.jpg --out output/engine-primary --json` selects `yolov10n_onnx`, succeeds with 3 detections (person, sports ball, person), `fallback_used: false`.
- Forced fallback: temporarily move `models/yolov10n.onnx`, rerun. The primary fails with `NO_SUCHFILE`; `contour_objects` succeeds with 1 generic `object`; `fallback_used: true`; the reason and both attempts are in `engine-execution.json`. The model is restored afterward. This proves the fallback procedure, not that contours are semantically equivalent to COCO detection.
- Reasoning: `python main.py engines plan --request "build a 3D player with a score screen" --detections output/engine-primary/detections.json` uses `deterministic_plan`, includes a detect step from 3 detections, and produces a 6-step plan. This is deterministic planning; model-backed reasoning is not claimed.
- Tests: 24 passing (16 prior contract/studio wiring + 8 engine tests). The real detection test skips when `test.jpg` is absent; the engine fallback/fake separation tests do not need the model.

## Improvement loop

Any new model/tool/reasoning engine should pass the tool-evaluation gate before adoption:

1. Inventory what exists: version, host/arch, input/output handling, memory/headroom.
2. Separate vendor claims from independent measurements; note build/conditions.
3. Check the capability boundary (format, classes/local-only, latency, cost) — a fast wrong format is not an upgrade.
4. Set the threshold before a pilot: correctness on representative inputs, output contract, fallback behavior, rollback.
5. Pilot additively: register alongside the current path, pin the version, keep the old path; replace only when the threshold is met on real targets.
6. Record the chosen engine, fallback reason, and quality; keep the old path for rollback.

The evaluation harness and manifest module steps are implemented below.

- Tests: 32 passing (16 prior contract/studio wiring + 8 engine tests + 6 manifest-engine tests + 2 evaluation-harness tests). The real detection test skips when `test.jpg` is absent; the evaluation fallback gate is tested with fake engines, and the real suite is run separately.

## Evaluation harness and manifest module steps (2026-12-09)

- `engines/evaluation.py` runs cases through modules/engines and records engine, fallback, attempts, latency, and capability. A semantic case with `require_primary=True` fails if a fallback produced the result; an availability case with `require_primary=False` may pass on a fallback.
- Real run: normal `engines evaluate` is 3/3 (YOLO semantic, detection availability, reasoning plan). With the model temporarily unavailable it is 2/3: `detection_primary_semantic` FAILs on `contour_objects` fallback, `detection_fallback_availability` PASSes, and reasoning still passes. This is the gate working: the fallback is not accepted as a semantic equivalent.
- Manifest module steps: `build_module_manifest`, `validate_manifest(..., engine_registry=...)`, and `execute_manifest(..., engine_registry=...)` support `{"module": "detection"}` steps. Step records include the chosen engine, `fallback_used`, fallback reason, and every attempt. `python main.py detect-engine-manifest test.jpg` executes detection as a module step.
- Real manifest run: primary selects `yolov10n_onnx`; with the model temporarily unavailable it succeeds on `contour_objects` with `fallback_used: true` and both attempts recorded; the model is restored.
- Tests: 32 (24 prior + 6 manifest-engine + 2 evaluation-gate).

Limits: the default evaluation suite uses `test.jpg`; custom cases/CI are next. Reasoning is deterministic planning, not model-backed. The contour fallback is generic and may be empty/noisy.

## Next increment

Custom evaluation suites/CI and the manifest evaluation gate are in; the real detect-to-3D manifest slice is in (3 detections → GLB, 108 vertices / 204 faces; forced model-unavailable run stops at detect with no mesh). Next: more modules and model-backed reasoning, then the phone UI and full studio flows. See `docs/real-3d-slice.md`.

## Limits

- The contour fallback is generic and may be empty or noisy; it is an availability fallback, not a quality upgrade.
- Reasoning is deterministic planning. A model-backed reasoning engine is an extension point, not implemented.
- The detector model SHA256 is still not recorded; the primary run proves the path, not model provenance.
- The broad `studio` loop remains a prototype; this engine layer is a separate, tested path.
- The real detection test requires `test.jpg`; the suite skips it when absent.

## Reproduce

```bash
cd /root/vis-obj-dctn-svg
venv/bin/python main.py engines detect test.jpg --out output/engine-primary --json
venv/bin/python main.py engines plan --request "build a 3D player with a score screen" --detections output/engine-primary/detections.json
venv/bin/python main.py engines evaluate --image test.jpg --out output/evaluation
venv/bin/python main.py detect-engine-manifest test.jpg --out output/engine-manifest
venv/bin/python -m pytest -q
```

Forced fallback: move `models/yolov10n.onnx` aside, rerun `engines evaluate` and `detect-engine-manifest`, restore it. The evaluation should drop to 2/3 with the semantic case failing on the fallback; the manifest should still succeed on `contour_objects` with `fallback_used: true`. Check those records before restoring the model.
