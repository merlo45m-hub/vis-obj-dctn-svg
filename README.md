# vis-obj-dctn-svg — Local AI Studio on Your Phone

A fully local, no-cloud Android AI orchestration app. Open it and it asks the only question that matters: **What are we building today?** Describe a 3D model, a game, an app, a scene, or a multi-step project; the app plans it, picks the right small local model or agent, builds the artifact in a workspace, and shows you the result to inspect and refine — all on the phone, with no cloud round trip.

Google AI Studio is remote. This is the local version: small, cutting-edge models running on the phone, one orchestration layer, and a workspace where ideas become files, previews, and playable artifacts.

## The idea

- **One prompt, one workspace.** "What are we building today?" starts a project. The text box is the front door; the workspace is the studio.
- **Local by default.** Models, memory, workspace, and outputs stay on the phone. No cloud inference, no uploads, no account required for the local path.
- **Small models, real work.** The repo starts with vision→SVG→3D and the surrounding orchestration; the model set is deliberately small enough for a phone (YOLO ONNX, ERNIE/Sico-GUI GGUF, TripoSplat/TripoSR, local vector memory, audio).
- **Build anything.** 3D models, games, apps, SVG/vector art, diagrams, icons, and multi-step projects. The app is a studio, not a single-model demo.
- **Iterate on the artifact.** Describe the change, the orchestrator re-plans, re-runs the cheap steps, and returns a preview/diff. You stay in the loop.

## What you can make

- 3D models from images, sketches, or prompts — mesh/GLB/OBJ and previewable output.
- Games: playable prototypes, rules, assets, and wiring into the workspace.
- Apps: screen/flow/code scaffolding, local logic, and export.
- Visual work: object detection, SVG/vector art, icons, diagrams.
- Audio: speech/text/audio understanding and generation (partial in the current build).
- Multi-step projects: "build a little game with a 3D player and a score screen" → plan → artifacts → check → refine.

## Architecture

- **Chat/orchestration surface** — the "What are we building today?" prompt, project state, progress, previews, and the artifact inspector.
- **Orchestrator** — the brain that turns the request into a plan, selects models/tools, runs the loop, and synthesizes the result. `orchestrator/` holds the loop, manifest/execution contract, and tool definitions.
- **Model router/registry** — picks the right local model by task (vision, code, 3D, text, audio). `config/models.yaml` and `config/settings.yaml` hold the model/settings surface.
- **Tool/agent layer** — callable capabilities: detection, SVG generation, 3D conversion, memory/retrieval, audio, workspace/file tools. Each tool has an input schema, output contract, and adapter metadata.
- **Engine layer** — `engines/` holds pure algorithms, capability modules, and the runtime registry/fallback. Modules reference detection/SVG/3D tools; selection and fallback are explicit.
- **Workspace/artifact engine** — one workspace per project; files, assets, outputs, previews; the edit/check/diff loop.
- **Local runtime** — Android/Termux + MagicDesk/Shroot for the heavier local stack; on-device inference; local vector memory; no cloud egress. `scripts/install_shroot_heavy.sh` and `scripts/download_models.py` are the intake/setup path.
- **Pipeline** — image → detection → SVG/2D → 3D (the current core path), plus the text/tool orchestration layer.

## Current build — verified vs prototype (2026-12-10)

### Real slice: detection through the manifest contract

`main.py detect-manifest` builds a one-step manifest, validates it against the tool registry, executes the real YOLOv10n detector, and writes `detections.json`, `execution.json`, and `steps/detect.json`.

Verified on 2026-12-09 with the real model and a real image:

- Model: `models/yolov10n.onnx` (9,386,466 bytes, URL in `config/models.yaml`).
- Input: `test.jpg` (72,937 bytes).
- Command: `venv/bin/python main.py detect-manifest test.jpg --out output/real-test --json`.
- Result: `success: true`, 3 detections — person 0.947, sports ball 0.922, person 0.351.
- Artifacts: `output/real-test/detections.json`, `output/real-test/execution.json`, `output/real-test/steps/detect.json`.
- Smoke path: `venv/bin/python scripts/real_detection_smoke.py test.jpg --out output/real-smoke.json` prints the same detections and writes the JSON.

This is a real tool slice end to end: real input → real model → real artifact → real execution record.

### Manifest/execution contract

`orchestrator/contract.py` builds manifests and validates them before execution. The registry validates parameters and output contracts; fake adapters are rejected in real manifests; execution stops at the first failure and keeps partial artifacts. `tests/test_contract.py` covers valid execution, unknown tool, missing dependency, invalid parameter, cycle, fake rejection, and stop-on-failure. See `docs/studio-contract.md` for the schema, failure matrix, and rules.

48 tests pass: 8 contract tests, 8 studio-loop wiring tests, 8 engine tests, 6 manifest-engine tests, 2 evaluation-gate tests, 6 custom-suite/manifest-gate tests, 3 detect-to-3D manifest tests, 3 template/fallback tests, 1 local-model routing test, and 3 cloud-failover/resume tests. The studio-loop wiring tests are not product tests; the real studio loop and real local-model routing are verified separately below.

### Algorithms, modules, and engines

`engines/` is the proper place for reusable algorithms, capability modules, and runtime engines. `engines/algorithms/` has pure planning/policy; `engines/modules/` has detection/reasoning contracts; `engines/registry.py` + `fallback.py` do deterministic selection and ordered fallback. The detection module uses YOLOv10n ONNX as primary and OpenCV contours as a real but generic fallback (boxes labeled `object`, no semantic classes). The reasoning module uses a deterministic planner; model-backed reasoning is an extension point, not claimed.

Verified:

- Primary: `engines detect test.jpg` selects `yolov10n_onnx`, 3 detections, no fallback.
- Forced fallback: with the model temporarily unavailable, primary fails and `contour_objects` succeeds; the record shows `fallback_used: true` and both attempts. The model is restored.
- Plan: with 3 detections, `engines plan` produces a 6-step deterministic plan including a detect step.
- Limits: the contour fallback is generic and may be empty/noisy; it is an availability fallback, not a quality upgrade. Reasoning is deterministic, not model-backed.
- Evaluation: normal `engines evaluate` is 3/3. With the model temporarily unavailable it is 2/3: the semantic detection case fails on the contour fallback, the availability case passes, and reasoning still passes. That is the gate working.
- Manifest module step: `detect-engine-manifest` executes detection as a module step; the step record includes the chosen engine, `fallback_used`, fallback reason, and every attempt. Primary selects YOLO; forced fallback selects contours and succeeds.
- Manifest evaluation gate: `evaluate-manifest` runs the suite as an `evaluate` step; normal 3/3 and the step succeeds. With the model temporarily unavailable it is 2/3 and the step fails with `1 evaluation case(s) failed`, keeping `evaluation.json`; the semantic case fails on the contour fallback, availability passes, reasoning passes. Custom suites are JSON; see `docs/evaluation-suites.md` for the schema, case types, manifest step, and CI.

See `docs/engines-modules.md` for contracts, the fallback procedure, the improvement loop, and limits.

### Real 3D slice (detect → manifest → mesh)

`main.py 3d test.jpg` runs the manifest contract: `detect` → `model`, with the detections passed by `${steps.detect.data.detections}`. The 3D adapter makes primitives from the boxes via trimesh (or OpenSCAD when selected), and the CLI loads the GLB and reports vertices/faces/bounds. Real run on `test.jpg`: 3 detections, 108 vertices / 204 faces, `test_code.glb`; see `docs/real-3d-slice.md` for the manifest, reference rules, and evidence. This is code-based primitives, not photogrammetry or mesh diffusion.

### Real studio loop (detect → SVG → 3D → preview/log)

`main.py studio` runs the same contract end to end: detect → generate SVG → convert to 3D → log the project → write a manifest and a preview. Verified on 2026-12-10 with the real YOLO model and the real template SVG generator: 3 detections, a 2,816-byte valid SVG, a 4,668-byte GLB, `preview.html`, `project.jsonl`, and a manifest with no errors/warnings. `llama-cpp-python` is not installed on the VPS, so `generate_svg` recorded `generator: template`, `fallback: true`; the template is deterministic and is not claimed to be a neural SVG generator. `preview.html` renders the SVG, the step table, the artifacts, and links to the manifest/model/log. The 8 fake-tool studio tests remain wiring checks; this run is the product-path evidence for the loop.

The SVG model path is still an extension point: `llama-cpp-python` plus the GGUF SVG models must be present for the neural generator, and the current environment has neither. Vector memory (`store_memory`) is not part of the studio loop; the real log is `project.jsonl`. The phone UI and full app-level AI Studio surface remain.

### Local model routing (phone model → studio plan)

`main.py studio --local-model` sends the request and detections to a phone-hosted `llama-server` (`/v1/chat/completions`), asks it for a JSON plan, and uses that plan to choose the SVG prompt and 3D output format. The phone server is `llama-server` built with the same KleidiAI/SME settings and the QAT Q4_0 model; the studio calls it at `http://10.9.0.2:8080/v1/chat/completions`. The model must return a `route` of `detect_3d` or `describe`; this slice only supports `detect_3d`, and an invalid/unsupported plan is a hard failure, not a silent fallback. A fake `local_model` tool covers the routing logic in the 48-test suite; the real phone/VPS path is separate.

Real run on 2026-12-10: `main.py studio test.jpg --prompt "make a 3D model of the bottle and person" --format glb --backend trimesh --output-dir output/real-local-model --local-model --json`. The phone model returned `route: detect_3d`, a tailored SVG prompt, and `output_format: glb`; the run then produced 3 detections, a 2,837-byte template SVG, a 4,668-byte GLB, `preview.html`, and a one-line `project.jsonl`, with no errors/warnings. The model-planning step took 27.0s; the full studio run took 28.2s. The SVG still used the deterministic template because the neural SVG model is not installed; the local model is routing/planning, not SVG generation.

### Cloud failover and resume

`--provider cloud` calls `cloud_model` first. If that planning call fails (connection refused, auth/quota error, invalid JSON), the studio records the failure as a warning and runs `local_model` with the same prompt, detections, and output format. The manifest contains the failed `cloud_model` step, the successful `local_model` step, `artifacts.model_provider: local`, and `artifacts.failover` with `from`/`to`/`reason`; `--no-fallback-local` disables the fallback and stops on the cloud error. The real smoke used `--cloud-model-url http://127.0.0.1:9/v1/chat/completions`, got connection refused, fell back to the phone model, and returned `route: detect_3d` with a 3,044-byte SVG and GLB, no errors.

Every run writes `session.json`. `--session-id <id> --resume` loads it and skips completed steps; a completed session returns the existing manifest with `resumed: true`, and a failed session resumes from the first incomplete step. The checkpoint stores detections, the plan, the SVG prompt, the output format, artifacts, steps, and errors/warnings. This proves the provider switch and checkpoint/resume mechanics; it is not yet a multi-turn chat or a cloud-to-local switch for every possible model/tool.

### Keeping models current

`scripts/model_watch.py` checks pinned HF/GitHub sources and lists public HF candidates; it does not download. `python3 scripts/model_watch.py --mode pinned|discover|all`; `--quiet` prints only changes/new candidates for cron. Reports/state are in `reports/` (gitignored). Phone cron jobs run pinned every 6h and the radar daily at 08:00, deliver to Telegram, and stay silent when healthy; a smoke run delivered the first pinned report. See `docs/model-watch.md`. The config has 20 queries (10 broad, 10 new-release by createdAt) and caps candidates at 1.0B parameters or 1.5GB repository size; safetensors gives exact params, while GGUF/unknown-size repos use the 1.5GB repo-size proxy. The first run with the supplied token: 12 candidates, 6 new (five rerankers and one mobile face embedding). The report includes excluded candidates with reason and size basis, plus any discover errors; quiet mode prints new only when there are no query errors. The radar also caps `createdAt` to the last 7 days; older candidates are excluded with reason/date. An empty-state test found 3 recent new, 31 excluded, and 13 older than 7 days. Public metadata needs no token; the supplied token is at `/root/secrets/hf_token` mode 0600. The three blocked entries were replaced with fresh public alternatives (`fastforks/triposr-fp16`, `JLCorchero/bge-reranker-v2-m3-onnx-int8`, `hereandnowai/hn-voice-indian-english`), so there is no 404 for them; `ultimate-svg` still has no source. Store any new token in the VPS secret path, never in chat. The radar is a candidate list, not a recommendation.

### Partial / still owed

- TripoSR/LLM/memory/audio integrations are partial; memory is a mock/default and audio is partial.
- The phone UI and the full app-level AI Studio surface are not built.
- Model provenance: the detector URL is pinned, but a verifiable SHA256 is not recorded; add it before treating the download as reproducible.
- The studio loop is real for detection, template SVG, code-based 3D, preview, and the project log; the neural SVG generator (llama.cpp + GGUF), vector memory, and the phone UI remain unverified. The template SVG is a deterministic fallback, not a model-backed SVG result.

## How the loop works

1. You describe the build in the prompt box.
2. The orchestrator parses intent and chooses a plan, model set, and tool set.
3. It runs the local tools: understand the input, generate/convert, write to the workspace, run a cheap check.
4. You see the result, preview, and diff; ask for a change; it loops.
5. Everything stays local: model files, workspace, memory, and outputs.

## Usage

```bash
cd /root/vis-obj-dctn-svg

# Real detection slice: manifest -> validate -> execute -> artifacts
venv/bin/python main.py detect-manifest test.jpg --out output/real-test --json

# Real detector smoke test (no manifest)
venv/bin/python scripts/real_detection_smoke.py test.jpg --out output/real-smoke.json

# Engine/module execution: primary, forced fallback, reasoning plan
venv/bin/python main.py engines detect test.jpg --out output/engine --json
venv/bin/python main.py engines plan --request "build a 3D player with a score screen" --detections output/engine/detections.json
venv/bin/python main.py engines evaluate --image test.jpg --out output/evaluation
venv/bin/python main.py engines evaluate --suite evaluation_cases.example.json --image test.jpg --out output/evaluation-custom
venv/bin/python main.py evaluate-manifest --suite evaluation_cases.example.json --image test.jpg --out output/evaluation-manifest
venv/bin/python main.py detect-engine-manifest test.jpg --out output/engine-manifest
venv/bin/python main.py 3d test.jpg --out output/real-3d --format glb --backend trimesh

# CI (portable runner; real evaluation/3D/studio only when test.jpg/model exist)
PYTHON=venv/bin/python bash scripts/ci.sh

# Real studio loop: detect -> SVG (template fallback when the LLM SVG is absent) -> 3D -> preview/log
venv/bin/python main.py studio test.jpg --prompt "make a still life" --format glb --backend trimesh --output-dir output/real-studio --json

# Tests
venv/bin/python -m pytest -q
```

The broad `studio` loop is not the same as `detect-manifest` or `engines`; use those for the verified paths.

## Manifest contract (short)

A manifest is immutable and explicit: request id, intent, workspace, `test_mode`, steps with `id`, `tool`, `params`, `depends_on`, and `expected_artifact` (kind/path/validate). Tools have JSON Schema inputs and output contracts (`json`, `svg`, `mesh`); the registry rejects missing/unknown/mistyped parameters and contract violations. Execution validates the manifest first, runs in dependency order, writes per-step records, persists and checks artifacts, stops at the first failure, and writes `execution.json` without rewriting the manifest. Fake tools require `test_mode: true` and are rejected in real manifests. Details and the reproduce commands: `docs/studio-contract.md`.

## Local assets and models

- Detection: YOLOv10n ONNX (COCO); the real slice uses `models/yolov10n.onnx`.
- SVG: ERNIE Unlimited SVG, Sico-GUI-2B (GGUF).
- 3D: TripoSplat ONNX / TripoSR (stub in the current pipeline); the code-based adapter uses OpenSCAD/trimesh primitives.
- Memory: local vector store (Termux mock / ChromaDB on Shroot).
- Audio: TTS/ASR/audio understanding (partial).
- The model downloader is the intake point; verify URLs/hashes before relying on a model. Several entries are commented out/placeholder, and the downloader refuses models without a verifiable SHA256 unless `--allow-unverified`.

## Repository layout

- `main.py` — pipeline, studio, and `detect-manifest` CLI entry point.
- `orchestrator/` — orchestrator loop, studio loop, manifest/execution contract, and tool definitions.
- `orchestrator/contract.py` — manifest build/validation/execution.
- `orchestrator/tools.py` — tool registry, schemas, output contracts, fake metadata.
- `engines/` — algorithms, modules, registry/fallback for model/tool/reasoning execution.
- `engines/algorithms/` — pure planning and selection/fallback policy.
- `engines/modules/` — detection and reasoning module contracts.
- `engines/evaluation.py` — evaluation cases, capability/primary gate, reports.
- `detection/` — object detection, including the contour fallback.
- `detection/contours.py` — OpenCV generic contour fallback.
- `svg_gen/` — SVG/vector generation.
- `svg_gen/template.py` — deterministic SVG fallback from the prompt and detections, with a recorded generator/fallback flag.
- `to3d/` — 2D→3D conversion (TripoSR stub and code-based adapter).
- `to3d/code_adapter.py` — OpenSCAD/trimesh code-based 3D fallback.
- `orchestrator/studio.py` — studio loop, preview/project log, and artifact manifest.
- `memory/` — vector memory/retrieval.
- `audio/` — audio processing.
- `config/` — model/settings.
- `scripts/` — model download, Shroot install, MCP pipeline server, real detector smoke.
- `docs/studio-contract.md` — manifest/tool/execution contract.
- `docs/engines-modules.md` — algorithms/modules/engines architecture, fallback procedure, improvement loop.
- `tests/test_contract.py` — manifest/execution contract tests.
- `tests/test_engines.py` — engine ordering/fallback/reasoning/detection tests.
- `tests/test_manifest_engines.py` — manifest module-step validation/execution/fallback tests.
- `tests/test_evaluation.py` — semantic vs availability fallback gate tests.
- `tests/test_evaluation_cases.py` — custom suite loading and manifest evaluate-step success/failure/valuation tests.
- `tests/test_detect_3d.py` — detect-to-3D manifest reference wiring, undeclared-dependency rejection, and stop-on-failure tests.
- `tests/test_studio.py` — studio loop wiring tests (fake tools).
- `tests/test_svg_template.py` — template SVG validity, no-detection output, and the real `generate_svg` fallback path.
- `requirements.txt` — Python dependencies.

## Status and roadmap

- Status: real detection slice verified through the manifest/execution contract (3 detections on a real image); engine layer verified with primary YOLO, forced contour fallback, deterministic planning, evaluation harness (3/3 normal, 2/3 with model unavailable and the semantic fallback gate firing), manifest module steps (primary/fallback recorded), custom evaluation suites (JSON case types), a manifest evaluation gate (3/3 normal; 2/3 and step failure with the model unavailable), a real detect-to-3D manifest slice (3 detections → GLB, 108 vertices / 204 faces, model restored after forced runs), a real local-model routing slice (phone llama-server → JSON plan → detect/3D → GLB, 27.0s model plan and 28.2s full run), a cloud-to-local planner failover (cloud unreachable → local model with the same plan route), session checkpoint/resume (completed steps are skipped), and the portable CI runner (48 tests pass). The 3D output is code-based primitives, not a reconstructed object; the phone UI and a fine-tune target remain.

- Model watch: 14 pinned entries (10 unchanged, 3 fresh baselines, 1 no_source); 20 radar queries, 12 candidates, 6 new; daily 08:00 with Telegram; token at /root/secrets/hf_token; no auto-download; 48 pytest tests pass.
- Roadmap: real studio loop and local model routing (done) → phone UI → fine-tune only against a measured gap and specific dataset.
- Known issues: pinned model hashes not recorded; contour fallback is generic and may be empty/noisy; 3D is code-based primitives (boxes/cylinders), not photogrammetry or mesh diffusion; the neural SVG (llama.cpp/GGUF), vector memory, and phone UI remain unverified, while the template SVG, project log, and local model routing are real; the local model plan takes about 27s on the phone and the server must be running; reasoning is deterministic, not model-backed; the default suite uses `test.jpg` and the sample image/model are local assets, so hosted CI skips the real slice; the Gitea Actions workflow has not run on a hosted runner yet; TripoSR/LLM/memory/audio partial; the contract/fake/stop/engine/evaluation/suite/3D/studio/local-model behavior is tested, while the full app-level AI Studio claim is not yet met.

- Model watch limits: the three blocked entries were replaced; ultimate-svg still has no source; no 404; the fresh TTS is Indian English; the fresh 3D/reranker are candidates, not downloaded; GGUF parameter counts are not exposed, so 1.5GB is a repository-size proxy; no auto-download; the token must be stored in the VPS secret path; detector SHA256 still missing.

## Local-first and privacy

Everything runs on the phone. No cloud inference, no uploads, no account required for the local path. Model files are local; workspace, memory, and outputs stay local. That constraint is the point: this is a studio that works in a plane, on a train, or offline.
