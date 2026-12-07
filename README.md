# vis-obj-dctn-svg

**Local-only Object Detection, SVG Generation, 2D→3D Conversion with Orchestration**

A fully local pipeline for visual understanding and generation, running entirely on-device with no cloud dependencies. Designed for **Android/Termux + MagicDesk + Shroot** dual-environment deployment.

## Architecture: Dual-Environment Design

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         MagicDesk (Android 14+)                         │
│  ┌─────────────────────────────┐    ┌─────────────────────────────────┐  │
│  │         Termux (ARM64)      │    │      Shroot Ubuntu (ARM64)      │  │
│  │  Python + ONNX + llama.cpp  │    │  PyTorch + TripoSR + ChromaDB   │  │
│  │                             │    │                                 │  │
│  │  ✓ YOLOv10n Detection       │    │  ✓ TripoSR 3D Reconstruction  │  │
│  │  ✓ SVG Generation (GGUF)    │    │  ✓ ChromaDB Vector Memory     │  │
│  │  ✓ Inkling-2-Mini Orchestr. │    │  ✓ Audio Models (ONNX/safet.) │  │
│  │  ✓ Fast, lightweight        │    │  ✓ Heavy PyTorch deps         │  │
│  └──────────────┬───────────────┘    └──────────────┬────────────────┘  │
│                 │                                   │                    │
│                 └──────────────┬────────────────────┘                    │
│                                ▼                                         │
│                    ┌───────────────────────┐                            │
│                    │   Shared /mnt/android │                            │
│                    │   Models, Code, Data  │                            │
│                    └───────────────────────┘                            │
└─────────────────────────────────────────────────────────────────────────┘
```

### Why Dual Environment?

| Component | Termux | Shroot | Reason |
|-----------|--------|--------|--------|
| **YOLOv10n Detection** | ✅ | | ONNX Runtime works, 6MB model, fast |
| **SVG Generation** | ✅ | | llama.cpp GGUF works natively |
| **Orchestrator** | ✅ | | Tool registry, Inkling-2-Mini GGUF |
| **TripoSR 3D** | | ✅ | Needs PyTorch, CUDA/Turnip GPU, complex deps |
| **ChromaDB** | | ✅ | Requires Rust compilation (fails in Termux) |
| **Audio Models** | | ✅ | ONNX/safetensors, heavy Python deps |

## Models

| Component | Model | Size | Framework | Environment |
|-----------|-------|------|-----------|-------------|
| **Detection** | YOLOv10n | 6 MB | ONNX | Termux |
| **SVG Gen (1)** | ERNIE Unlimited SVG .5b | ~500 MB | GGUF | Termux |
| **SVG Gen (2)** | Ultimate SVG Metal .5b | ~500 MB | GGUF | Termux (not found on HF) |
| **2D→3D** | TripoSR | ~1.6 GB | PyTorch | Shroot |
| **Orchestrator** | Inkling-2-Mini-pi-adapted | ~500 MB | GGUF | Termux |
| **Embeddings** | Qwen3-Embedding-0.6B | ~600 MB | ONNX | Shroot |
| **Reranker** | Nemotron-3.5-Rerank 1B | ~1 GB | ONNX | Shroot |
| **Parser** | Nemotron-3.5-Parse | ~500 MB | GGUF | Shroot |
| **TTS** | MOSS-TTS-Nano-100M | ~100 MB | ONNX | Shroot |
| **ASR** | GigaAM-v4 | ~500 MB | ONNX | Shroot |
| **Audio Understanding** | Qwen-Audio-3.1-Tiny | ~500 MB | GGUF | Shroot |

**Total model storage: ~6-7 GB** (fits on modern phones)

## Quick Start

### Prerequisites

1. **Android 14+ (ARM64)** with root/Shizuku
2. **MagicDesk** installed ([GitHub](https://github.com/mekhontsev/magicdesk))
3. **Termux** (F-Droid build recommended)
4. **Shroot** via MagicDesk (User console → Install Linux → Ubuntu)

### 1. Termux Setup (Lightweight Components)

```bash
# In Termux
pkg update && pkg install -y python python-numpy git cmake clang make

# Clone project
git clone https://github.com/merlo45m-hub/vis-obj-dctn-svg.git
cd vis-obj-dctn-svg

# Install Python deps (use system numpy)
pip install --only-binary :all: -r requirements.txt

# Build llama.cpp for Android ARM64
pip install --no-binary llama-cpp-python llama-cpp-python

# Download critical models
python scripts/download_models.py --category critical
```

### 2. Shroot Setup (Heavy Components)

In MagicDesk: **User Console → New Session → User** → run:

```bash
# Download and run installer
wget https://raw.githubusercontent.com/merlo45m-hub/vis-obj-dctn-svg/main/scripts/install_shroot_heavy.sh
chmod +x install_shroot_heavy.sh
./install_shroot_heavy.sh
```

Or use MagicDesk's Shroot installer with custom recipe.

### 3. Configure Model Paths

Edit `config/models.yaml` - models are shared via `/mnt/android/models/`:

```yaml
models:
  detector:
    path: "/mnt/android/models/yolov10n.onnx"
  svg_generators:
    - path: "/mnt/android/models/ernie-unlimited-svg-0.5b.Q4_K_M.gguf"
  to3d:
    path: "/mnt/android/models/triposr"
  embedder:
    path: "/mnt/android/models/qwen3-embedding-0.6b.onnx"
  # ... etc
```

### 4. Run Pipeline

```bash
# Full pipeline (Termux detection + SVG, Shroot 3D + memory)
python main.py pipeline image.jpg --prompt "metal style illustration"

# Detection only (Termux)
python main.py detect image.jpg --confidence 0.25

# SVG generation only (Termux)
python main.py svg "a futuristic robot" --style auto

# 2D→3D only (Shroot via MCP)
python scripts/mcp_pipeline.py image.jpg --3d --prompt "robot"

# Memory query (Shroot)
python scripts/mcp_pipeline.py --memory --query "robot illustrations"
```

## MagicDesk MCP Automation

Run pipeline headlessly via MagicDesk's MCP server:

```bash
# Enable MCP in MagicDesk: Settings → Integrations → MCP Server → Enable

# Run via MCP client
python scripts/mcp_pipeline.py image.jpg --prompt "metal style" --3d --memory
```

Available MCP tools:
- `run_terminal` - Execute in Termux (User/Shell/Termux sessions)
- `run_shroot` - Execute in Shroot environment
- `read_file` / `write_file` - Android filesystem access
- `start_desktop` / `stop_desktop` - Desktop control

## Project Structure

```
vis-obj-dctn-svg/
├── main.py                    # CLI entry point (Termux)
├── requirements.txt
├── config/
│   ├── settings.yaml          # Pipeline, runtime, memory settings
│   └── models.yaml            # Model configs, paths, download URLs
├── orchestrator/              # VisualOrchestrator + ToolRegistry
│   ├── main.py                # Pipeline coordination, tool routing
│   └── tools.py               # Tool definitions
├── detection/
│   └── detector.py            # YOLOv10n ONNX detector
├── svg_gen/
│   └── generator.py           # Ensemble: ERNIE + Ultimate SVG Metal
├── to3d/
│   └── converter.py           # TripoSR (Shroot) + CLI fallback
├── memory/
│   └── vector_store.py        # ChromaDB (Shroot) + Mock (Termux)
├── audio/
│   └── processor.py           # TTS/ASR/Audio Understanding (Shroot)
├── scripts/
│   ├── download_models.py     # Model downloader with HF URLs
│   ├── install_shroot_heavy.sh # Shroot environment setup
│   └── mcp_pipeline.py        # MCP automation client
├── models/                    # Model files (gitignored, symlink to /mnt/android/models)
├── data/                      # Vector DB, cache (gitignored)
├── output/                    # Generated outputs (gitignored)
└── tests/
```

## Configuration

### `config/settings.yaml`
```yaml
runtime:
  device: "cpu"          # cpu, cuda, metal
  num_threads: 4

pipeline:
  default_confidence: 0.25
  max_detections: 10
  enable_3d: true
  enable_memory: true
  enable_audio: false

memory:
  vector_db_path: "/mnt/android/data/vector_db"
  retrieval_top_k: 5
```

### `config/models.yaml`
All model paths, frameworks, download URLs, and priorities. Edit paths to point to `/mnt/android/models/`.

## Environment Variables

| Variable | Purpose |
|----------|---------|
| `SHROOT_ENV=1` | Forces Shroot code paths (auto-detected) |
| `KMP_DUPLICATE_LIB_OK=TRUE` | Workaround for OpenMP conflict (llama.cpp + ONNX) |
| `PYTHONPATH` | Include project root for imports |

## Troubleshooting

### Termux Issues
- **ONNX Runtime warning**: "Unsupported platform (android)" - non-blocking, works anyway
- **OpenMP abort**: Set `KMP_DUPLICATE_LIB_OK=TRUE`
- **llama-cpp-python build fails**: Install `cmake clang make` via `pkg`, then `pip install --no-binary llama-cpp-python llama-cpp-python`

### Shroot Issues
- **PyTorch not found**: Run `install_shroot_heavy.sh` or `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`
- **TripoSR import fails**: `pip install git+https://github.com/VAST-AI-Research/TripoSR.git`
- **ChromaDB fails**: Requires Rust - only works in Shroot, not Termux

### MagicDesk MCP
- **Connection refused**: Enable MCP in MagicDesk Settings → Integrations
- **Permission denied**: Grant `RUN_COMMAND` and shell permissions in MagicDesk

## License

MIT License - See LICENSE file for details.

## Acknowledgments

- **YOLOv10** by THU-MIG
- **TripoSR** by VAST-AI-Research
- **Inkling-2-Mini** by harness-hub
- **Qwen3-Embedding** by Qwen Team
- **Nemotron models** by NVIDIA
- **ERNIE Unlimited SVG** by Xylolabs
- **MOSS-TTS** by ayeeyokoris
- **GigaAM** by ai-sage
- **Qwen-Audio** by FunAudioLLM
- **MagicDesk** by mekhontsev
- **Shroot** by mekhontsev
- **uProot** by wahyuzero (future consideration)