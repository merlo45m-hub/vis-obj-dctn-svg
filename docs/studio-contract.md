# Studio manifest contract

This is the contract for the first real slice: **one input, one tool, one artifact, one plan**. The manifest is written before execution; the registry validates it; execution stops on the first failure and keeps partial artifacts. Fake tools are test doubles only.

## Manifest schema

A manifest is a JSON object:

```json
{
  "request_id": "req-...",
  "request": "Detect objects in test.jpg",
  "intent": "detect",
  "workspace": "output/real-test",
  "test_mode": false,
  "steps": [
    {
      "id": "detect",
      "tool": "detect_objects",
      "params": {
        "image_path": "test.jpg",
        "confidence": 0.25,
        "max_detections": 10
      },
      "depends_on": [],
      "expected_artifact": {
        "kind": "json",
        "path": "detections.json",
        "validate": "detections list and count"
      }
    }
  ],
  "approval": {
    "required": false,
    "reason": "local artifact generation"
  }
}
```

Rules:

- `steps` are explicit and ordered by `depends_on`; a manifest is immutable after creation. A change is a new manifest.
- Every step has an id, a registered tool, parameters, dependencies, and an expected artifact kind/path/validation.
- `test_mode: true` allows fake adapters. A real manifest (`test_mode: false`) rejects them.
- `approval.required: true` must be resolved before execution. The current local slice is non-destructive and does not require approval.

## Tool contract

Each tool has:

- `parameters`: JSON Schema (required, properties, types, unknown keys rejected).
- `output_contract`: `{kind: json|svg|mesh, validate: ...}`. A successful result that violates the contract is a failed step.
- `adapter`: `production` or `fake`.
- `fake_allowed`: false for production tools; true only in test doubles.

The registry validates arguments before execution and validates the output after success. It returns `success: false` with a specific error for missing/unknown/mistyped parameters, unknown tools, and contract violations. It never reports a failure as success.

## Execution

`execute_manifest(manifest, registry, workdir)`:

1. Validates the manifest against the registry. Any error means no steps run.
2. Runs steps in dependency order.
3. Writes `steps/<id>.json` after every attempted step.
4. Persists the artifact the step requires (`detections.json`, `output.svg`, a mesh path, or `memory.json`).
5. Verifies the expected artifact exists and is non-empty.
6. On the first tool failure or invalid artifact, stops. Later steps are absent. Partial artifacts and the step/error records remain.
7. Writes `execution.json` with success, step statuses, durations, artifacts, errors, warnings, and the manifest.

The manifest is not rewritten; `execution.json` is the execution record.

## Fake and test rules

- Fake/stub tools are test doubles. They must be marked `adapter: fake`, `fake_allowed: true`, and used only with `test_mode: true`.
- A real manifest containing a fake tool fails validation. Fake results are never returned as real artifacts.
- Fake-tool tests are wiring checks, not product tests. The product claim for a slice requires a real input and a real artifact.
- Current tests: 16 passing. Eight studio tests exercise the prototype loop with fake tools (wiring). Eight contract tests exercise valid/unknown/missing-dependency/invalid-parameter/cycle/fake-rejection/stop-on-failure behavior.

## Failure matrix

| Failure | Result |
|---|---|
| Unknown tool | No steps run; error `Unknown tool: ...` |
| Missing dependency | No steps run; error `Step ... missing dependency: ...` |
| Invalid/missing/unknown parameter | No steps run; schema error |
| Fake tool in real manifest | No steps run; error `Fake tool in real manifest: ...` |
| Dependency cycle | No steps run; error `Dependency cycle: ...` |
| Tool raises or returns success=false | Stops at that step; keeps earlier artifacts; later steps absent |
| Expected artifact missing/empty | Marks that step failed; stops; earlier artifacts kept |

## Current implementation

- `orchestrator/contract.py` — `build_manifest`, `build_detect_manifest`, `validate_manifest`, `execute_manifest`.
- `orchestrator/tools.py` — `Tool` now carries `output_contract`, `adapter`, `fake_allowed`; the registry validates arguments/outputs.
- `main.py detect-manifest` — builds and executes a one-step detection manifest with the real YOLOv10n tool.
- `tests/test_contract.py` — contract behavior; `tests/test_studio.py` — prototype wiring.

Real slice evidence (2026-12-09):

- Model: `models/yolov10n.onnx` (9,386,466 bytes, downloaded from the URL in `config/models.yaml`).
- Input: `test.jpg` (OpenCV sample, 72,937 bytes).
- Command: `venv/bin/python main.py detect-manifest test.jpg --out output/real-test --json`.
- Result: `success: true`, `request_id: req-fc8c42ef`, 3 detections: person 0.947, sports ball 0.922, person 0.351.
- Artifacts: `output/real-test/detections.json`, `output/real-test/execution.json`, `output/real-test/steps/detect.json`.

Caveat: the detector model URL is pinned in `config/models.yaml`, but a verifiable SHA256 is not yet recorded. The run proves the tool path, not model provenance. Add the hash before treating the download as reproducible.

## Next slice

The 3D adapter (`to3d/code_adapter.py`) is a real code-based path for primitives, but it has not been exercised with the real detection output through the manifest. The next slice is: real detections → 3D manifest step (`convert_2d_to_3d_code`) → mesh artifact, with the same validation/stop/partial rules. After that, the SVG/LLM/memory slices and the phone UI.

## Reproduce

```bash
cd /root/vis-obj-dctn-svg
venv/bin/python -m pip install -q onnxruntime opencv-python-headless pytest
curl -L -o models/yolov10n.onnx https://github.com/THU-MIG/yolov10/releases/download/v1.1/yolov10n.onnx
venv/bin/python main.py detect-manifest test.jpg --out output/real-test --json
venv/bin/python -m pytest -q
```
