# vis-obj-dctn-svg — Local AI Studio on Your Phone

A fully local pipeline and AI studio for visual understanding and generation, running on-device with no required cloud dependencies. Designed for **Android/Termux + MagicDesk + Shroot** dual-environment deployment.

Google AI Studio is remote. This is the local version: small, cutting-edge models running on the phone, one orchestration layer, and a workspace where ideas become files, previews, and playable artifacts.

## The idea

- **One prompt, one workspace.** "What are we building today?" starts a project. The text box is the front door; the workspace is the studio.
- **Local by default.** Models, memory, workspace, and outputs stay on the phone. No cloud inference, no uploads, no account required for the local path.
- **Small models, real work.** The repo starts with vision→SVG→3D and the surrounding orchestration; the model set is deliberately small enough for a phone (YOLO11n ONNX, Qwen3/Sico-GUI GGUF, `scutta` CSG 3D, local vector memory).
- **Build anything.** 3D models, games, apps, SVG/vector art, diagrams, icons, and multi-step projects. The app is a studio, not a single-model demo.
- **Iterate on the artifact.** Describe the change, the orchestrator re-plans, re-runs the cheap steps, and returns a preview/diff. You stay in the loop.

## What you can make

- 3D models from images, sketches, or prompts — mesh/GLB/OBJ/STL and previewable output.
- Games: playable prototypes, rules, assets, and wiring into the workspace.
- Apps: screen/flow/code scaffolding, local logic, and export.
- Visual work: object detection, SVG/vector art, icons, diagrams.
- Audio: speech/text/audio understanding and generation (partial/stubbed in the current build).
- Multi-step projects: "build a little game with a 3D player and a score screen" → plan → artifacts → check → refine.

## Architecture: Dual-Environment Design

- **Chat/orchestration surface** — the "What are we building today?" prompt, project state, progress, previews, and the artifact inspector.
- **Orchestrator** — the brain that turns the request into a plan, selects models/tools, runs the loop, and synthesizes the result. `orchestrator/` holds the loop, studio loop (`studio.py`), manifest/execution contract (`contract.py`), and tool definitions.
- **Model router/registry** — picks the right local model by task (vision, code, 3D, text, audio). `config/models.yaml` and `config/settings.yaml` hold the model/settings surface.
- **Tool/agent layer** — callable capabilities: detection, SVG generation, 3D conversion (`scutta` CSG + `code_adapter` + Tripo stubs), memory/retrieval, audio, workspace/file tools. Each tool has an input schema, output contract, and adapter metadata.
- **Engine layer** — `engines/` holds pure algorithms, capability modules, and the runtime registry/fallback. Modules reference detection/SVG/3D tools; selection and fallback are explicit.
- **Workspace/artifact engine** — one workspace per project; files, assets, outputs, previews; the edit/check/diff loop.
- **Local runtime** — Android/Termux + MagicDesk/Shroot (`vis-obj2` venv for `chromadb`/`torch`/`transformers`/`trimesh`) for the heavier local stack; on-device inference; local vector memory; no required cloud egress. `scripts/install_shroot_heavy.sh`, `scripts/install_scutta.sh`, and `scripts/download_models.py` are the intake/setup path.
- **Pipeline** — image → detection → SVG/2D → 3D (the current core path), plus the text/tool orchestration layer.

### Active Local Model Set (Termux + Shroot)

| Component | Model / Backend | Framework | Environment |
|---|---|---|---|
| **Detection** | `yolo11n.onnx` (10 MB) | ONNX | Termux |
| **SVG Gen** | `svg-code-generator.Q4_K_M.gguf` (378 MB, + template fallback) | GGUF (`llama.cpp`) | Termux |
| **2D→3D** | `scutta` CSG (`sculta-3d` CLI) + `to3d/code_adapter.py` | Procedural CSG / Trimesh | Termux |
| **Orchestrator** | `sico-gui-2b.Q4_K_M.gguf` (1.17 GB) | GGUF (`llama.cpp`) | Termux |
| **Embeddings** | `qwen3-embedding-0.6b.onnx` (872 MB) | ONNX | Shroot (`vis-obj2`) |
| **Parser** | `nemotron-parse-f16.gguf` (1.25 GB) | GGUF (`llama.cpp`) | Shroot (`vis-obj2`) |

*(Note: `nemotron-3.5-rerank-1b.onnx` needs full external `model.onnx_data` weights + tokenizer wiring; `audio/` TTS/ASR/audio-understanding and `TripoSplat`/`TripoSR` remain optional/stubbed.)*

## Current build — verified vs prototype (2026-12-11)

### Real slice: detection through the manifest contract

`main.py detect-manifest` builds a one-step manifest, validates it against the tool registry, executes the real YOLO detector, and writes `detections.json`, `execution.json`, and `steps/detect.json`.

Verified on 2026-12-09 with the real model and a real image:

- Model: `models/yolov10n.onnx` (or `models/yolo11n.onnx` via `config/models.yaml`).
- Input: `test.jpg` (72,937 bytes).
- Command: `venv/bin/python main.py detect-manifest test.jpg --out output/real-test --json`.
- Result: `success: true`, 3 detections — person 0.947, sports ball 0.922, person 0.351.
- Artifacts: `output/real-test/detections.json`, `output/real-test/execution.json`, `output/real-test/steps/detect.json`.
- Smoke path: `venv/bin/python scripts/real_detection_smoke.py test.jpg --out output/real-smoke.json` prints the same detections and writes the JSON.

### Manifest/execution contract

`orchestrator/contract.py` builds manifests and validates them before execution. The registry validates parameters and output contracts; fake adapters are rejected in real manifests; execution stops at the first failure and keeps partial artifacts. `tests/test_contract.py` covers valid execution, unknown tool, missing dependency, invalid parameter, cycle, fake rejection, and stop-on-failure. See `docs/studio-contract.md` for the schema, failure matrix, and rules.

### Algorithms, modules, and engines

`engines/` holds reusable algorithms, capability modules, and runtime engines. `engines/algorithms/` has pure planning/policy; `engines/modules/` has detection/reasoning contracts; `engines/registry.py` + `fallback.py` do deterministic selection and ordered fallback. The detection module uses YOLO ONNX as primary and OpenCV contours as a real but generic fallback (boxes labeled `object`, no semantic classes). The reasoning module uses a deterministic planner; model-backed reasoning is an extension point, not claimed.

See `docs/engines-modules.md` for contracts, the fallback procedure, the improvement loop, and limits.

### Real 3D slice (detect → manifest → mesh)

`main.py 3d test.jpg` runs the manifest contract: `detect` → `model`, with the detections passed by `${steps.detect.data.detections}`. The 3D adapter makes primitives from the boxes via trimesh (or OpenSCAD when selected), and the CLI loads the GLB and reports vertices/faces/bounds; `main.py to3d --backend scutta` and `VisualOrchestrator.run_pipeline` also support code-based CSG via `to3d/scutta.py` (`sculta-3d`) with strict watertight checks. See `docs/real-3d-slice.md` for the manifest, reference rules, and evidence.

### Real studio loop (detect → SVG → 3D → preview/log)

`main.py studio` runs the same contract end to end: detect → generate SVG → convert to 3D → log the project → write a manifest and a preview. When `llama-cpp-python` or GGUF SVG models are absent, `generate_svg` records `generator: template`, `fallback: true`; when present, `svg-code-generator.Q4_K_M.gguf` generates text-to-SVG via `config/models.yaml`. `preview.html` renders the SVG, the step table, the artifacts, and links to the manifest/model/log.

### Local model routing & cloud failover

`main.py studio --local-model` sends the request and detections to a phone-hosted `llama-server` (`/v1/chat/completions`), asks for a JSON plan (`route`, `svg_prompt`, `output_format`), and feeds that into SVG generation and 3D export. `--provider cloud` calls `cloud_model` first and falls back to `local_model` on failure unless `--no-fallback-local` is set. Every run writes `session.json`, resumable via `--session-id <id> --resume`.

### Keeping models current

`scripts/model_watch.py` checks pinned HF/GitHub sources and lists public HF candidates without downloading. See `docs/model-watch.md` and `config/model_watch.json`.

### Partial / still owed

- TripoSR/TripoSplat ONNX reconstruction, RAG tokenizer/reranker weights, and audio models remain partial/stubbed.
- The phone UI and the full app-level AI Studio surface are not built.
- Model provenance: the downloader refuses models without a verifiable SHA256 unless `--allow-unverified`.

## How the loop works

1. You describe the build in the prompt box.
2. The orchestrator parses intent and chooses a plan, model set, and tool set.
3. It runs the local tools: understand the input, generate/convert, write to the workspace, run a cheap check.
4. You see the result, preview, and diff; ask for a change; it loops.
5. Everything stays local: model files, workspace, memory, and outputs.

## Usage

```bash
cd /data/data/com.termux/files/home/claude-projects/vis-obj-dctn-svg

# Real detection slice: manifest -> validate -> execute -> artifacts
python3 main.py detect-manifest test.jpg --out output/real-test --json

# Real detector smoke test (no manifest)
python3 scripts/real_detection_smoke.py test.jpg --out output/real-smoke.json

# Engine/module execution: primary, forced fallback, reasoning plan
python3 main.py engines detect test.jpg --out output/engine --json
python3 main.py engines plan --request "build a 3D player with a score screen" --detections output/engine/detections.json
python3 main.py engines evaluate --image test.jpg --out output/evaluation
python3 main.py engines evaluate --suite evaluation_cases.example.json --image test.jpg --out output/evaluation-custom
python3 main.py evaluate-manifest --suite evaluation_cases.example.json --image test.jpg --out output/evaluation-manifest
python3 main.py detect-engine-manifest test.jpg --out output/engine-manifest
python3 main.py 3d test.jpg --out output/real-3d --format glb --backend trimesh
python3 main.py to3d test_image.jpg --backend scutta --format glb

# Termux demo pipeline (detection + text-to-SVG + scutta 3D)
./scripts/run_pipeline.sh test_image.jpg --no-memory

# CI (portable runner; real evaluation/3D/studio only when test.jpg/model exist)
PYTHON=python3 bash scripts/ci.sh

# Real studio loop: detect -> SVG (template fallback when LLM SVG is absent) -> 3D -> preview/log
python3 main.py studio test.jpg --prompt "make a still life" --format glb --backend trimesh --output-dir output/real-studio --json

# Shroot (vis-obj2) ChromaDB wrapper
shroot run vis-obj2 --bind "$PWD" /mnt/android -- /usr/local/bin/vis-obj-dctn-svg-env python -c "import memory.vector_store"

# Tests
python3 -m pytest -q
```

## Manifest contract (short)

A manifest is immutable and explicit: request id, intent, workspace, `test_mode`, steps with `id`, `tool`, `params`, `depends_on`, and `expected_artifact` (kind/path/validate). Tools have JSON Schema inputs and output contracts (`json`, `svg`, `mesh`); the registry rejects missing/unknown/mistyped parameters and contract violations. Execution validates the manifest first, runs in dependency order, writes per-step records, persists and checks artifacts, stops at the first failure, and writes `execution.json` without rewriting the manifest. Fake tools require `test_mode: true` and are rejected in real manifests. Details: `docs/studio-contract.md`.

## Local assets and models

- Detection: YOLO11n ONNX (`models/yolo11n.onnx`) via `config/models.yaml`.
- SVG: `svg-code-generator.Q4_K_M.gguf` (text-to-SVG) + deterministic `svg_gen/template.py` fallback.
- 3D: `to3d/scutta.py` (`sculta-3d` CSG) + `to3d/code_adapter.py` (`trimesh`/`openscad`); TripoSplat/TripoSR remain stubbed.
- Orchestrator: `sico-gui-2b.Q4_K_M.gguf` + `StudioOrchestrator` local/cloud routing.
- Memory: local vector store (Termux mock / ChromaDB in Shroot `vis-obj2`, `qwen3-embedding-0.6b.onnx`, `nemotron-parse-f16.gguf`).
- Audio: TTS/ASR/audio understanding (stubbed/partial).
- The model downloader refuses models without a verifiable SHA256 unless `--allow-unverified`.

## Repository layout

- `main.py` — pipeline, studio, engines, `to3d`, and `detect-manifest` CLI entry point.
- `orchestrator/` — orchestrator loop, studio loop, manifest/execution contract, and tool definitions.
- `orchestrator/contract.py` — manifest build/validation/execution.
- `orchestrator/tools.py` — tool registry, schemas, output contracts, fake metadata.
- `engines/` — algorithms, modules, registry/fallback for model/tool/reasoning execution.
- `engines/algorithms/` — pure planning and selection/fallback policy.
- `engines/modules/` — detection and reasoning module contracts.
- `engines/evaluation.py` — evaluation cases, capability/primary gate, reports.
- `detection/` — YOLO ONNX object detection, including the contour fallback.
- `detection/contours.py` — OpenCV generic contour fallback.
- `svg_gen/` — SVG/vector generation (`generator.py` + `template.py`).
- `to3d/` — 2D→3D conversion (`scutta.py`, `code_adapter.py`, `converter.py`).
- `orchestrator/studio.py` — studio loop, preview/project log, and artifact manifest.
- `memory/` — vector memory/retrieval.
- `audio/` — audio processing.
- `config/` — model/settings and `model_watch.json`.
- `scripts/` — model download, Shroot/scutta install, MCP pipeline server, model watch, smoke/CI runners.
- `docs/` — studio contract, engines/modules, evaluation suites, model watch, real 3D slice docs.
- `tests/` — unit and wiring test suite (`pytest`).
- `requirements.txt` — Python dependencies.

## Local-first and privacy

Everything runs on the phone. No cloud inference required, no mandatory uploads, no account required for the local path. Model files are local; workspace, memory, and outputs stay local. That constraint is the point: this is a studio that works in a plane, on a train, or offline.
