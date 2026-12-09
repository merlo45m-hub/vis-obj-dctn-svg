# Changelog

## 2026-12-09 — Custom evaluation suites, CI entrypoint, and manifest evaluation gate

- Added declarative suite loading (`engines/evaluation.py` `load_cases`): case types `detection_semantic`, `detection_availability`, and `reasoning_plan`; JSON file, dict, or list; unknown types fail loudly instead of passing.
- Added `build_evaluation_manifest` and an `evaluate` step to the manifest contract. The executor runs the suite, writes `evaluation.json`, and the step succeeds only when zero cases fail; failures keep the report and stop later steps.
- Added `main.py evaluate-manifest` and `main.py engines evaluate --suite`; added `evaluation_cases.example.json` (3 default cases).
- Added `requirements-test.txt`, `scripts/ci.sh`, and `.gitea/workflows/ci.yml`; `scripts/ci.sh` runs the unit suite and the real evaluation/manifest gate only when `test.jpg` and the model exist.
- Real evidence: default suite 3/3; with the model temporarily unavailable 2/3 — semantic detection fails on the contour fallback, availability passes, reasoning passes — and the manifest step fails with `1 evaluation case(s) failed`. Model restored. `scripts/ci.sh` normal: 38 tests pass, 3/3 evaluation, manifest gate 3/3.
- Added `docs/evaluation-suites.md`; README and plan updated.
- Limits: the Gitea Actions workflow has not run on a hosted runner; the sample image/model are local, so hosted CI skips the real slice; three case types cover the current engines; reasoning remains deterministic; detector SHA256 still missing; broad studio remains a prototype.

## 2026-12-09 — Algorithms/modules/engines foundation

- Added `engines/` placement: pure algorithms, module contracts, engine registry, ordered fallback/execution.
- Detection module: YOLOv10n ONNX primary + OpenCV contour fallback (generic boxes, no semantic classes). Forced fallback verified with the model temporarily unavailable: primary fails, contour succeeds, `fallback_used` and attempts recorded.
- Reasoning module: deterministic planning algorithm (model-backed reasoning is an extension point, not claimed).
- Added `main.py engines detect|plan` CLI and `tests/test_engines.py` (8 tests: ordered fallback, all-fail actionable, non-local skip, fake rejection, invalid params, real reasoning with/without detections, real detection output).
- 24 tests pass. The real detection test skips when `test.jpg` is absent.
- Added `docs/engines-modules.md`; updated README/plan/checkpoint.
- Limits: contour fallback is generic and may be empty/noisy; reasoning is deterministic; detector SHA256 still missing; broad studio remains a prototype.

## 2026-12-09 — Evaluation harness and manifest module steps

- Added `engines/evaluation.py`: semantic/availability cases, primary requirement gate, engine/fallback/attempt/latency records, report writer.
- Real evaluation: 3/3 normal; with the model temporarily unavailable 2/3 — semantic detection fails on contour fallback, availability passes, reasoning passes. The fallback is not accepted as a semantic equivalent.
- Manifest module steps: `build_module_manifest`, `validate_manifest(..., engine_registry=...)`, `execute_manifest(..., engine_registry=...)`, and `main.py detect-engine-manifest`. Module step records include engine/fallback/attempts.
- Real manifest: primary YOLO; forced fallback contour with `fallback_used: true`; model restored.
- Added `tests/test_manifest_engines.py` (6) and `tests/test_evaluation.py` (2); 32 tests pass.
- Limits: default evaluation suite uses `test.jpg`; custom cases/CI and evaluation-report wiring next; reasoning deterministic; contour fallback generic; detector SHA256 still missing; broad studio prototype.
