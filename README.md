# vis-obj-dctn-svg

Vision→SVG (with optional 3D/memory/audio) for the local Android AI development & coding app. This repo is the first bundled tool in that app — not the whole app. The app provides the workspace, terminal, model router, and the task→plan→edit→check→diff loop; vis-obj supplies the detect→model→artifact step.

## What it does
- Object detection: YOLO11n/YOLOv10n ONNX (COCO).
- SVG generation: ERNIE Unlimited SVG / Sico-GUI-2B (GGUF), with a completion prompt for the text path.
- Optional 2D→3D: TripoSplat ONNX / TripoSR (stub in the current pipeline; fails loudly when requested).
- Optional memory: Termux mock by default; ChromaDB on Shroot.
- Optional audio: TTS/ASR/audio understanding (partial; placeholders remain).

## Status
Working: detection (~0.7s, correct boxes), SVG generation (real SVG with paths), `pipeline --no-3d` detect→svg→memory, smoke test. Stub/partial: 3D (no mesh; the old ONNX path returns empty), memory mock on Termux, audio placeholders. The model downloader has placeholder hashes and several models commented out; verify URLs/checksums before relying on a model.

## Use
See the repo's docs/commands for the Termux/MagicDesk setup. v1 demo: image→SVG (`--no-3d --no-memory`). The app calls the pipeline as a tool; the app owns the workspace/terminal/router loop.