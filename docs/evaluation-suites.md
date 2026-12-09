# Evaluation suites and manifest gates

An evaluation suite is a JSON list of declarative cases. The harness runs each case through the engine registry and tool registry, records the engine/fallback/attempts, and writes a report. A manifest can contain the suite as an `evaluate` step, so the report becomes a build gate rather than a side output.

## Suite format

```json
{
  "cases": [
    {
      "id": "detection_primary_semantic",
      "module": "detection",
      "case_type": "detection_semantic",
      "params": {"image_path": "test.jpg", "confidence": 0.25, "max_detections": 10},
      "require_primary": true,
      "description": "Primary YOLO must find person and sports ball"
    }
  ]
}
```

A suite file may also be a bare list or an object with a `cases` key. The same loader accepts a dict/list directly from Python.

## Case types

| `case_type` | Capability | Check | `require_primary` default |
|---|---|---|---|
| `detection_semantic` | semantic | The output contains both `person` and `sports ball`, with `count` 2–5 and a matching list length | true |
| `detection_availability` | availability | The output has a `detections` list and `count == len(detections)` | false |
| `reasoning_plan` | semantic | The returned plan has a step with `id == "detect"` | true |

Detection cases default `image_path` to `test.jpg` when `params.image_path` is omitted; pass `confidence`/`max_detections` in `params`. Reasoning cases need `request`, `detections`, and `task` in `params`. The harness does not execute a model-backed reasoning model; the reasoning case checks the deterministic planner's output.

Unknown `case_type` or a suite without a `cases` list fails loudly instead of silently passing.

## Running a suite

```bash
venv/bin/python main.py engines evaluate \
  --suite evaluation_cases.example.json \
  --image test.jpg \
  --out output/evaluation-custom
```

This writes `output/evaluation-custom/evaluation.json` and exits non-zero when a required case fails.

## Gate as a manifest step

`orchestrator/contract.py` provides `build_evaluation_manifest` and an `evaluate` step kind. The step runs the suite and writes the report; the step succeeds only when the report has zero failures. On failure it writes the report, records the step failure, and stops before later steps.

```json
{
  "id": "evaluate",
  "evaluate": {
    "suite": "evaluation_cases.example.json",
    "image": "test.jpg",
    "report_path": "evaluation.json"
  },
  "depends_on": [],
  "expected_artifact": {
    "kind": "json",
    "path": "evaluation.json",
    "validate": "report passed==total"
  }
}
```

The report is the artifact. A manifest with an evaluate step is the report gate; a later build step does not run when the report has failures.

```bash
venv/bin/python main.py evaluate-manifest \
  --suite evaluation_cases.example.json \
  --image test.jpg \
  --out output/evaluation-manifest
```

Evidence: the default suite passes 3/3; with `models/yolov10n.onnx` temporarily absent it is 2/3 — `detection_primary_semantic` fails on the contour fallback (`fallback_used: true`), `detection_fallback_availability` passes, and reasoning passes — and the manifest step fails with `1 evaluation case(s) failed`. The model is restored.

## CI

`scripts/ci.sh` is the portable runner: it runs the unit suite, then the real evaluation and the manifest gate only when `test.jpg` and `models/yolov10n.onnx` exist; otherwise it prints that the real evaluation is skipped. `.gitea/workflows/ci.yml` is a Gitea Actions job that installs `requirements-test.txt` and runs `scripts/ci.sh`. The hosted runner may not have the sample image/model, so the real slice is skipped there and the unit suite plus fake-gate tests run.

```bash
PYTHON=venv/bin/python bash scripts/ci.sh
```

Current evidence: 38 tests pass; the normal suite is 3/3; the manifest gate is 3/3; the forced-fallback run is 2/3 and the manifest step fails.

## Limits

- The sample image and model are local assets, not committed; CI without them skips the real evaluation.
- The hosted runner has not executed the Gitea workflow yet; `scripts/ci.sh` is proven locally.
- Three case types cover the current engines; adding a new engine means adding a checker and a case type.
- Reasoning remains deterministic; the reasoning case verifies planner structure, not model-backed semantics.
- The default suite uses `test.jpg`; custom suites are the intended path for new models/tasks.
