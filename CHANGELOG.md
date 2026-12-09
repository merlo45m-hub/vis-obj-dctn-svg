# Changelog

## 2026-12-09 — Manifest contract + real detection slice

- Added `orchestrator/contract.py`: manifest build/validation/execution, dependency cycles, fake-tool rejection, parameter validation, artifact verification, stop-on-failure with partial artifacts.
- Extended `Tool` with `output_contract`, `adapter`, and `fake_allowed`; the registry now validates arguments and outputs and never reports a failure as success.
- Added `main.py detect-manifest` — the real detection slice through the manifest/execution contract.
- Added `scripts/real_detection_smoke.py` — real YOLO -> detections.json product smoke.
- Added `docs/studio-contract.md` — schema, tool contract, execution rules, failure matrix, fake/test rules, real-slice evidence, next slice.
- Added `tests/test_contract.py` — 8 contract tests.
- Expanded `tests/test_studio.py` fake tools with schemas/output contracts/fake metadata.
- 16 tests pass (8 contract + 8 studio wiring).
- Real run: YOLOv10n on `test.jpg` -> 3 detections (person 0.947, sports ball 0.922, person 0.351); manifest/execution/step records written.
- Known gap: detector model SHA256 not recorded; broad studio remains a prototype; 3D manifest slice and phone UI are next.

## 2026-12-09 — Algorithms/modules/engines foundation

- Added `engines/` placement: pure algorithms, module contracts, engine registry, ordered fallback/execution.
- Detection module: YOLOv10n ONNX primary + OpenCV contour fallback (generic boxes, no semantic classes). Forced fallback verified with the model temporarily unavailable: primary fails, contour succeeds, `fallback_used` and attempts recorded.
- Reasoning module: deterministic planning algorithm (model-backed reasoning is an extension point, not claimed).
- Added `main.py engines detect|plan` CLI and `tests/test_engines.py` (8 tests: ordered fallback, all-fail actionable, non-local skip, fake rejection, invalid params, real reasoning with/without detections, real detection output).
- 24 tests pass. The real detection test skips when `test.jpg` is absent.
- Added `docs/engines-modules.md`; updated README/plan/checkpoint.
- Limits: contour fallback is generic and may be empty/noisy; reasoning is deterministic; detector SHA256 still missing; broad studio remains a prototype.
