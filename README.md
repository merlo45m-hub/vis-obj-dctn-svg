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
- **Orchestrator** — the brain that turns the request into a plan, selects models/tools, runs the loop, and synthesizes the result. `orchestrator/` holds the loop and tool definitions.
- **Model router/registry** — picks the right local model by task (vision, code, 3D, text, audio). `config/models.yaml` and `config/settings.yaml` hold the model/settings surface.
- **Tool/agent layer** — callable capabilities: detection, SVG generation, 3D conversion, memory/retrieval, audio, workspace/file tools. Each tool is a step the orchestrator can select.
- **Workspace/artifact engine** — one workspace per project; files, assets, outputs, previews; the edit/check/diff loop.
- **Local runtime** — Android/Termux + MagicDesk/Shroot for the heavier local stack; on-device inference; local vector memory; no cloud egress. `scripts/install_shroot_heavy.sh` and `scripts/download_models.py` are the intake/setup path.
- **Pipeline** — image → detection → SVG/2D → 3D (the current core path), plus the text/tool orchestration layer.


## Current build

- **Working:** object detection (YOLO11n/YOLOv10n ONNX, COCO), SVG generation (ERNIE Unlimited SVG / Sico-GUI-2B GGUF), `pipeline --no-3d` detect→SVG→memory, the `studio` CLI with manifest output, the code-based 3D adapter (OpenSCAD or trimesh fallback), the tool registry, and the smoke/studio tests. The orchestrator package and tool definitions are in place.
- **Partial:** 2D→3D conversion is a stub/fails loudly when a mesh is requested; memory is a Termux mock by default (ChromaDB on Shroot); audio is partial/placeholder. The MCP client syntax error is fixed; the model downloader now refuses models without a verifiable SHA256 unless `--allow-unverified` is passed; a smoke test covers the tool registry and MCP compile. Pinned model hashes/URLs and the full app/3D paths are still owed.
- **Next:** The studio slice is in: CLI, manifest, code-based 3D adapter, and 8 passing tests. The next checkpoint is the real model-dependent end-to-end run (YOLO/SVG/memory) and the phone UI; after that, the full AI Studio UI — the "what are we building today?" chat, the app/game/3D generation flows, preview/diff/iterate, and the model-router/agent registry — follows. This repo is the foundation for that surface.


## How the loop works

1. You describe the build in the prompt box.
2. The orchestrator parses intent and chooses a plan, model set, and tool set.
3. It runs the local tools: understand the input, generate/convert, write to the workspace, run a cheap check.
4. You see the result, preview, and diff; ask for a change; it loops.
5. Everything stays local: model files, workspace, memory, and outputs.

## Local assets and models

- Detection: YOLO11n/YOLOv10n ONNX (COCO).
- SVG: ERNIE Unlimited SVG, Sico-GUI-2B (GGUF).
- 3D: TripoSplat ONNX / TripoSR (stub in the current pipeline).
- Memory: local vector store (Termux mock / ChromaDB on Shroot).
- Audio: TTS/ASR/audio understanding (partial).
- The model downloader is the intake point; verify URLs/hashes before relying on a model. Several entries are commented out/placeholder.


## Repository layout

- `main.py` — pipeline and studio CLI entry point.
- `orchestrator/` — orchestrator loop, studio loop/manifest, and tool definitions.
- `detection/` — object detection.
- `svg_gen/` — SVG/vector generation.
- `to3d/` — 2D→3D conversion (TripoSR stub and code-based adapter).
- `to3d/code_adapter.py` — OpenSCAD/trimesh code-based 3D fallback.
- `orchestrator/studio.py` — studio loop and artifact manifest.
- `memory/` — vector memory/retrieval.
- `audio/` — audio processing.
- `config/` — model/settings.
- `scripts/` — model download, Shroot install, MCP pipeline server.
- `requirements.txt` — Python dependencies.

## Status and roadmap

- Status: local vision pipeline + orchestration scaffold; the Phase 1 studio slice is in (CLI, manifest, code-based 3D adapter, 8 tests). The next checkpoint is the real model-dependent end-to-end run and the phone UI; the full app-level AI Studio UI follows.
- Roadmap: chat UI ("what are we building today?") → model router/agent registry → 3D/game/app generation → preview/diff/iterate → memory/audio integration → polish.
- Known issues: pinned model URLs/hashes, the real YOLO/SVG/memory model stack, 3D/memory/audio stubs, the chat/orchestrator LLM stub, and no CI yet; the MCP syntax error, unverified downloads, studio orchestration, and the code-based 3D adapter are fixed.


## Local-first and privacy

Everything runs on the phone. No cloud inference, no uploads, no account required for the local path. Model files are local; workspace, memory, and outputs stay local. That constraint is the point: this is a studio that works in a plane, on a train, or offline.