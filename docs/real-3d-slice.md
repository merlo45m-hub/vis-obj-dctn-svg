# Real detect-to-3D slice

This is the product slice that was still a prototype: one image -> detection -> manifest -> code-based 3D mesh. The manifest names two steps, `detect` and `model`; the model step receives the detections through an output reference, not by re-running detection or by hand-copying JSON.

## Manifest shape

```json
{
  "request_id": "req-...",
  "request": "Detect and build code-based 3D from test.jpg",
  "intent": "3d",
  "workspace": "output/real-3d",
  "test_mode": false,
  "steps": [
    {
      "id": "detect",
      "tool": "detect_objects",
      "params": {"image_path": "test.jpg", "confidence": 0.25, "max_detections": 10},
      "depends_on": [],
      "expected_artifact": {"kind": "json", "path": "detections.json", "validate": "detections list and count"}
    },
    {
      "id": "model",
      "tool": "convert_2d_to_3d_code",
      "params": {
        "input_path": "test.jpg",
        "detections": "${steps.detect.data.detections}",
        "output_format": "glb",
        "backend": "trimesh",
        "width": 512,
        "height": 512,
        "output_dir": "output/real-3d"
      },
      "depends_on": ["detect"],
      "expected_artifact": {"kind": "mesh", "path": "test_code.glb", "validate": "non-empty mesh file"}
    }
  ]
}
```

`build_detect_3d_manifest` in `orchestrator/contract.py` builds this. The image dimensions are read with Pillow; the 3D adapter writes `<stem>_code.<format>` and `<stem>_code.scad` into the workspace.

## References, validation, execution

- A parameter may be exactly `${steps.<id>.data.<path>}`. The executor resolves it against the prior step's output data and records the resolved parameters in the step record.
- A reference must be declared in the step's `depends_on`; `validate_manifest` rejects an undeclared reference before execution.
- Validation replaces each reference with a schema-typed placeholder (for example `[]` for an array parameter) before checking types, then checks the reference and dependency separately. Execution uses the real value, so the manifest is validated without guessing the prior output.
- Execution stops at the first failure and keeps prior artifacts. If the model step fails, `detections.json` remains and the mesh is absent.

## Run

```bash
venv/bin/python main.py 3d test.jpg \
  --out output/real-3d \
  --format glb \
  --backend trimesh
```

The CLI writes `manifest.json`, executes the two steps, loads the GLB with trimesh, and prints the vertex/face counts and bounds. It exits non-zero if the manifest fails or the mesh is empty/invalid.

## Real evidence

On `test.jpg` with the real YOLOv10n model and trimesh:

- Detect step: 3 detections; `output/real-3d/detections.json` (795 bytes).
- Model step: succeeded with 3 detections passed through the reference.
- `output/real-3d/test_code.glb`: 4,668 bytes; `test_code.scad`: 405 bytes.
- Loaded mesh: 108 vertices, 204 faces; bounds from `[3.249, 22.795, 0.0]` to `[70.801, 56.608, 47.571]`.
- `main.py 3d` exits 0; `execution.json` has `success: true`; the model step record shows the resolved detections and the two artifacts.
- 41 tests pass, including 3 detect-to-3D wiring tests: the reference is passed to the model step, an undeclared dependency is rejected, and a model failure stops the run while keeping `detections.json`.
- Forced model-unavailable run: `main.py 3d test.jpg` failed at the detect step with `NO_SUCHFILE`, stopped before the model step, and wrote no GLB; the model was restored.

The fake-tool tests are wiring checks. The real run above is the product-path evidence; a fake run never stands in for it.

## Limits

- The mesh is code-based primitives from the detection boxes: elongated `person` boxes become cylinders, other boxes become cubes. It is not photogrammetry, mesh diffusion, or a reconstructed object; fidelity is low by design for the local phone slice.
- No UVs, materials, collision, or scene assembly beyond primitives. The GLB is a real local mesh, not a production asset.
- The broad `studio` loop is still a prototype; the manifest path is the real contract for detect + 3D. Phone UI, model-backed reasoning, and the full game/app flows remain.
- The detector SHA256 is still unrecorded; the Gitea Actions workflow has not run on a hosted runner. Run the 3D slice locally with `test.jpg`/the model, or in CI when those assets are present.
- `--backend openscad` with `--format stl` is available when OpenSCAD is installed; trimesh is the default here and the path used in the evidence.
