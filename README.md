# vis-obj-dctn-svg

**Local-only Object Detection, SVG Generation, 2D→3D Conversion with Orchestration**

A fully local pipeline for visual understanding and generation, running entirely on-device (CPU/GPU) with no cloud dependencies.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Orchestrator (Inkling-2-Mini)            │
│  • Routes tasks • Chains tools • Manages context/memory     │
└──────────────┬──────────────┬──────────────┬────────────────┘
               │              │              │
      ┌────────▼─────┐ ┌──────▼──────┐ ┌────▼────────┐
      │  Detection   │ │  SVG Gen    │ │  2D→3D      │
      │  (YOLOv10n)  │ │  (Ensemble) │ │  (TripoSR)  │
      └──────┬───────┘ └──────┬──────┘ └──────┬──────┘
             │                │               │
      ┌──────▼────────────────▼───────────────▼──────┐
      │           Memory / RAG Layer                  │
      │  Qwen3-Embedding-0.6B + Nemotron Rerank 1B   │
      │  + Nemotron-3.5-Parse (structured output)    │
      └───────────────────────────────────────────────┘
               │
      ┌────────▼────────┐
      │   Audio Layer   │
      │  TTS • ASR • AU │
      └─────────────────┘
```

## Models

| Component | Model | Size | Framework |
|-----------|-------|------|-----------|
| **Detection** | YOLOv10n | 6 MB | ONNX |
| **SVG Generation** | Ultimate SVG Metal .5b | ~500 MB | GGUF |
| **SVG Generation** | ERNIE Unlimited SVG .5b | ~500 MB | GGUF |
| **2D→3D** | TripoSR | ~500 MB | PyTorch |
| **Orchestrator** | Inkling-2-Mini-pi-adapted | ~500 MB | GGUF |
| **Embeddings** | Qwen3-Embedding-0.6B | ~600 MB | ONNX |
| **Reranker** | Nemotron-3.5-Rerank 1B | ~1 GB | ONNX |
| **Parser** | Nemotron-3.5-Parse | ~500 MB | GGUF |
| **TTS** | MOSS-TTS-Nano-100M | ~100 MB | ONNX |
| **ASR** | GigaAM-v4 | ~500 MB | ONNX |
| **Audio Understanding** | Qwen-Audio-3.1-Tiny | ~500 MB | GGUF |

**Total: ~2-3 GB** (fits on phone/edge devices)

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Models

```bash
# Critical models only (detection, 3D, orchestrator, embeddings)
python scripts/download_models.py --category critical

# All models
python scripts/download_models.py --category all
```

### 3. Run Pipeline

```bash
# Full pipeline: detect → SVG → 3D
python main.py pipeline image.jpg --prompt "metal style illustration"

# Detection only
python main.py detect image.jpg --confidence 0.3

# SVG generation only
python main.py svg "a futuristic robot" --style metal

# 2D to 3D
python main.py to3d image.jpg --format glb

# Memory query
python main.py memory --query "robot illustrations"

# Audio TTS
python main.py audio --tts "Hello world"

# Interactive chat
python main.py chat
```

## Configuration

Edit `config/settings.yaml` and `config/models.yaml` to customize:
- Model paths and parameters
- Pipeline behavior
- Memory settings
- Audio enable/disable

## Project Structure

```
vis-obj-dctn-svg/
├── main.py                    # CLI entry point
├── requirements.txt
├── config/
│   ├── settings.yaml          # General settings
│   └── models.yaml            # Model configurations
├── orchestrator/              # Main orchestrator + tool registry
├── detection/                 # YOLOv10n object detection
├── svg_gen/                   # SVG generation ensemble
├── to3d/                      # TripoSR 2D→3D conversion
├── memory/                    # Vector memory (RAG)
├── audio/                     # TTS, ASR, Audio Understanding
├── scripts/
│   └── download_models.py     # Model downloader
├── models/                    # Model files (gitignored)
├── data/                      # Vector DB, cache (gitignored)
├── output/                    # Generated outputs (gitignored)
└── tests/
```

## API Usage

```python
import asyncio
from orchestrator import VisualOrchestrator

async def main():
    orchestrator = VisualOrchestrator()

    # Full pipeline
    result = await orchestrator.run_pipeline("image.jpg", prompt="metal style")
    print(result.data["svg"])

    # Individual tools
    det = await orchestrator.tool_registry.execute("detect_objects", {"image_path": "img.jpg"})
    svg = await orchestrator.tool_registry.execute("generate_svg", {"prompt": "a cat"})

asyncio.run(main())
```

## License

MIT License - See LICENSE file for details.

## Acknowledgments

- YOLOv10 by THU-MIG
- TripoSR by VA3C
- Inkling-2-Mini by harness-hub
- Qwen3-Embedding by Qwen Team
- Nemotron models by NVIDIA
- MOSS-TTS by ayeeyokoris
- GigaAM by ai-sage
- Qwen-Audio by FunAudioLLM