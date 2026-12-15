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
- Current tests: 48 passing. Eight studio tests exercise the prototype loop with fake tools (wiring); one local-model routing test covers the phone-model plan path with a fake tool; three template/fallback tests cover the deterministic SVG generator and the real `generate_svg` fallback; three cloud-failover/resume tests cover cloud-to-local fallback and checkpoint/resume skipping; eight contract tests exercise valid/unknown/missing-dependency/invalid-parameter/cycle/fake-rejection/stop-on-failure behavior.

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
- `orchestrator/studio.py` — real studio loop: detect → SVG → 3D → `log_project` → manifest → `preview.html`; the SVG generator falls back to `svg_gen/template.py` and records `generator`/`fallback`.
- `orchestrator/studio.py` `local_model` — real phone-model routing tool: posts to the phone `llama-server` `/v1/chat/completions`, parses a JSON plan, and feeds `svg_prompt`/`output_format` into the SVG/3D steps; unsupported routes fail hard.
- `main.py studio --local-model` — enables the phone model routing; `--local-model-url` overrides the endpoint (default `http://10.9.0.2:8080/v1/chat/completions`).
- `orchestrator/studio.py` `cloud_model` — optional OpenAI-compatible cloud planner; on failure the studio records a warning and runs `local_model` with the same prompt/detections/output format, writing `artifacts.model_provider`, `artifacts.failover`, and both step records. `--no-fallback-local` stops on the cloud error.
- `session.json` + `main.py studio --session-id/--resume` — checkpoint/resume; completed steps are skipped, a completed session returns the existing manifest with `resumed: true`, and a failed session resumes from the first incomplete step.
- `main.py studio --provider/--cloud-model-url/--session-id/--resume/--no-fallback-local` — provider, cloud endpoint, and session CLI flags; the cloud key comes from `CLOUD_MODEL_API_KEY`.
- `svg_gen/template.py` — deterministic SVG from a prompt and detections; not a neural SVG generator.
- `main.py detect-manifest` — builds and executes a one-step detection manifest with the real YOLOv10n tool.
- `main.py studio` — builds and executes the real studio manifest and writes `manifest.json`, `preview.html`, `project.jsonl`, the SVG, and the 3D model.
- `tests/test_contract.py` — contract behavior; `tests/test_studio.py` — studio wiring and local-model routing; `tests/test_svg_template.py` — template validity and the fallback path.

Real slice evidence (2026-12-09):

- Model: `models/yolov10n.onnx` (9,386,466 bytes, downloaded from the URL in `config/models.yaml`).
- Input: `test.jpg` (OpenCV sample, 72,937 bytes).
- Command: `venv/bin/python main.py detect-manifest test.jpg --out output/real-test --json`.
- Result: `success: true`, `request_id: req-fc8c42ef`, 3 detections: person 0.947, sports ball 0.922, person 0.351.
- Artifacts: `output/real-test/detections.json`, `output/real-test/execution.json`, `output/real-test/steps/detect.json`.

Caveat: the detector model URL is pinned in `config/models.yaml`, but a verifiable SHA256 is not yet recorded. The run proves the tool path, not model provenance. Add the hash before treating the download as reproducible.

Real studio loop evidence (2026-12-10):

- Command: `venv/bin/python main.py studio test.jpg --prompt "a simple still life with a bottle and a person" --output-dir /tmp/vis-studio-check --format glb --backend trimesh --json`.
- Result: `success: true`, 3 detections, `svg_generator: template`, `svg_fallback: true` (llama-cpp-python is not installed), a 2,816-byte valid SVG, a 4,668-byte GLB, `preview.html`, `project.jsonl`, and no errors/warnings.
- The preview renders the SVG, steps, artifacts, and links to the manifest/model/log; the project log is a real JSONL append, not a memory mock.
- The neural SVG path (llama.cpp + GGUF) and vector memory remain unverified; the template is a deterministic fallback and is not claimed as model-backed SVG quality.

Real local-model routing evidence (2026-12-10):

- Phone server: `llama-server` built on the phone with KleidiAI/SME, Google `gemma-4-E2B-it-qat-q4_0-gguf` (`gemma-4-E2B_q4_0-it.gguf`, 3,349,516,256 bytes), listening on `0.0.0.0:8080`.
- Studio command: `venv/bin/python main.py studio test.jpg --prompt "make a 3D model of the bottle and person" --format glb --backend trimesh --output-dir output/real-local-model --local-model --json`.
- Result: `success: true`; steps `detect_objects`, `local_model`, `generate_svg`, `convert_2d_to_3d_code`, `log_project`; model plan `route: detect_3d`, tailored SVG prompt, `output_format: glb`; 3 detections; 2,837-byte template SVG; 4,668-byte GLB; `preview.html`; one-line `project.jsonl`; no errors/warnings. The model-plan step took 27.0s; the full run 28.2s.
- The model plan is persisted in `artifacts.model_plan`/`model_route`; the preview shows the route. The fake `local_model` test covers the routing logic; the real phone/VPS path is the evidence above.
- Cloud failover smoke: `--provider cloud --cloud-model-url http://127.0.0.1:9/v1/chat/completions` got connection refused, fell back to the phone model, and returned success; steps were `cloud_model` failed then `local_model` succeeded, with `model_provider: local`, a `failover` record, a 3,044-byte SVG, and a GLB, no errors.
- Resume: a first run that failed at `generate_svg` saved `session.json` with detection/plan completed; resuming skipped those steps, ran SVG/log once more, and succeeded. The test counts the calls to prove the skip.

## 3D slice and next work

The 3D adapter (`to3d/code_adapter.py`) is a real code-based path for primitives; the real detector → manifest → mesh slice is implemented and verified (`main.py 3d test.jpg`, 108 vertices / 204 faces). See `docs/real-3d-slice.md`. The studio loop is also real end to end for detection, template SVG, code-based 3D, preview, and the project log; the phone model routing is real for `detect_3d` planning. The neural SVG path (llama.cpp + GGUF), vector memory, phone UI, and any fine-tune remain unverified, followed by the phone UI and full app-level AI Studio surface.

## Reproduce

```bash
cd /root/vis-obj-dctn-svg
venv/bin/python -m pip install -q onnxruntime opencv-python-headless pytest
curl -L -o models/yolov10n.onnx https://github.com/THU-MIG/yolov10/releases/download/v1.1/yolov10n.onnx
venv/bin/python main.py detect-manifest test.jpg --out output/real-test --json
venv/bin/python main.py 3d test.jpg --out output/real-3d --format glb --backend trimesh
venv/bin/python main.py studio test.jpg --prompt "a bottle and a person" --output-dir output/real-studio --format glb --backend trimesh --json
venv/bin/python main.py studio test.jpg --prompt "make a 3D model of the bottle and person" --output-dir output/real-local-model --format glb --backend trimesh --local-model --json
venv/bin/python main.py studio test.jpg --prompt "make a 3D model of the bottle and person" --output-dir output/real-failover --format glb --backend trimesh --provider cloud --cloud-model-url http://127.0.0.1:9/v1/chat/completions --json
venv/bin/python main.py studio test.jpg --prompt "make a 3D model of the bottle and person" --output-dir output/real-session --session-id demo --format glb --backend trimesh --local-model --json
venv/bin/python main.py studio test.jpg --prompt "make a 3D model of the bottle and person" --output-dir output/real-session --session-id demo --resume --format glb --backend trimesh --local-model --json
venv/bin/python -m pytest -q
```
