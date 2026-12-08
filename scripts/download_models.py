#!/usr/bin/env python3
"""
Model Download Script
Downloads all required models for vis-obj-dctn-svg.
"""

import argparse
import hashlib
import os
import sys
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import URLError
import yaml

# Model definitions with URLs and expected SHA256
MODELS = {
    # Critical models
    "yolo11n.onnx": {
        "url": "https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/main/yolo11n.onnx",
        "sha256": "placeholder",  # Update with actual hash
        "category": "critical",
        "description": "YOLO11n object detector (10MB, 54.7 mAP COCO)",
    },
    "triposplat_onnx": {
        "url": "https://huggingface.co/cyburn/TripoSplat-flow-ONNX-fp16",
        "sha256": "183c23b5d6df833515cf8de5e4a256f67eee85af84c5d7a5a2186e94a1eb6df5",
        "category": "critical",
        "description": "TripoSplat 2D→3D flow-matching model (folder: triposplat_flow.onnx + triposplat_flow.onnx.data; sha256 is the .data file)",
        "is_folder": True,
    },
    "sico-gui-2b.Q4_K_M.gguf": {
        "url": "https://huggingface.co/Xylolabs/Sico-GUI-2B-GGUF/resolve/main/Sico-GUI-2B-Q4_K_M.gguf",
        "sha256": "placeholder",
        "category": "critical",
        "description": "Orchestrator LLM (Sico-GUI-2B, Xylolabs GGUF, ~1.2GB, 2B params, tool-use optimized)",
    },

    # High priority models
    "svg-code-generator.Q4_K_M.gguf": {
        "url": "https://huggingface.co/mradermacher/svg-code-generator-GGUF/resolve/main/svg-code-generator.Q4_K_M.gguf",
        "sha256": "97465b28bcab90cdee4a1e2e0820032b622eec99f06807d41cef582f332e4cd7",
        "category": "high",
        "description": "Text-to-SVG generator (Qwen3-0.6B fine-tune, mradermacher quant)",
    },
    "nemotron-3.5-rerank-1b.onnx": {
        "url": "https://huggingface.co/christianengel/Nemotron-3.5-Rerank-1B-ONNX/resolve/main/onnx/model.onnx",
        "sha256": "placeholder",
        "category": "high",
        "description": "Nemotron 3.5 Reranker 1B (ONNX)",
    },
    # Nemotron-3.5-Parse: only f16/q8_0 on HF, no Q4_K_M
    "nemotron-parse-f16.gguf": {
        "url": "https://huggingface.co/SkyContact/Nemotron-3.5-Parse-GGUF/resolve/main/nemotron-parse-f16.gguf",
        "sha256": "placeholder",
        "category": "high",
        "description": "Nemotron 3.5 Parser (GGUF f16 - Q4_K_M not available)",
    },

    # Optional audio models
    "qwen-audio-3.1-tiny.Q4_K_M.gguf": {
        "url": "https://huggingface.co/MarcoGiacobbe99/Qwen-Audio-3.1-Jev-GGUF/resolve/main/Qwen-Audio-3.1-Jev-Q4_K_M.gguf",
        "sha256": "placeholder",
        "category": "optional",
        "description": "Qwen Audio Tiny (GGUF Q4_K_M)",
    },
    # Qwen3-Embedding ONNX Q4 (from onnx-community, single file ~872MB)
    "qwen3-embedding-0.6b.onnx": {
        "url": "https://huggingface.co/onnx-community/Qwen3-Embedding-0.6B-ONNX/resolve/main/onnx/model_q4.onnx",
        "sha256": "placeholder",
        "category": "high",
        "description": "Qwen3 Embedding 0.6B (ONNX Q4 quantized, single file)",
    },
}


def download_file(url: str, dest: Path, expected_sha256: str = None) -> bool:
    """Download a file with progress and optional checksum verification."""
    try:
        print(f"Downloading {dest.name}...")
        req = Request(url, headers={"User-Agent": "vis-obj-dctn-svg/0.1"})

        with urlopen(req) as response:
            total_size = int(response.headers.get("Content-Length", 0))
            downloaded = 0
            chunk_size = 8192

            with open(dest, "wb") as f:
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        pct = downloaded * 100 / total_size
                        print(f"\r  {pct:.1f}% ({downloaded}/{total_size} bytes)", end="", flush=True)

        print()  # Newline after progress

        # Verify checksum if provided
        if expected_sha256 and expected_sha256 != "placeholder":
            actual = hashlib.sha256(dest.read_bytes()).hexdigest()
            if actual != expected_sha256:
                print(f"  WARNING: Checksum mismatch! Expected {expected_sha256}, got {actual}")
                return False

        print(f"  Saved to {dest}")
        return True

    except URLError as e:
        print(f"  ERROR: Failed to download {url}: {e}")
        return False
    except Exception as e:
        print(f"  ERROR: {e}")
        return False


def download_folder(url: str, dest: Path) -> bool:
    """Download a folder from Hugging Face (using git clone)."""
    import subprocess
    try:
        print(f"Cloning {dest.name} from {url}...")
        result = subprocess.run(
            ["git", "clone", url, str(dest)],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            print(f"  Cloned to {dest}")
            return True
        else:
            print(f"  ERROR: {result.stderr}")
            return False
    except Exception as e:
        print(f"  ERROR: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Download models for vis-obj-dctn-svg")
    parser.add_argument("--models-dir", default="models", help="Models directory")
    parser.add_argument("--category", choices=["critical", "high", "optional", "all"], default="critical")
    parser.add_argument("--list", action="store_true", help="List available models")
    parser.add_argument("--verify", action="store_true", help="Verify existing models")
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    if args.list:
        print("Available models:")
        for name, info in MODELS.items():
            print(f"  {name} [{info['category']}]: {info['description']}")
        return

    if args.verify:
        print("Verifying existing models...")
        for name, info in MODELS.items():
            path = models_dir / name
            if path.exists():
                if info.get("sha256") and info["sha256"] != "placeholder" and not info.get("is_folder"):
                    actual = hashlib.sha256(path.read_bytes()).hexdigest()
                    status = "OK" if actual == info["sha256"] else "MISMATCH"
                    print(f"  {name}: {status}")
                else:
                    print(f"  {name}: EXISTS (no checksum)")
            else:
                print(f"  {name}: MISSING")
        return

    # Filter models by category
    if args.category == "all":
        selected = MODELS
    else:
        selected = {k: v for k, v in MODELS.items() if v["category"] == args.category}

    print(f"Downloading {len(selected)} models ({args.category})...")

    success = 0
    failed = 0

    for name, info in selected.items():
        dest = models_dir / name

        if dest.exists():
            print(f"  {name}: Already exists, skipping")
            success += 1
            continue

        if info.get("is_folder"):
            if download_folder(info["url"], dest):
                success += 1
            else:
                failed += 1
        else:
            if download_file(info["url"], dest, info.get("sha256")):
                success += 1
            else:
                failed += 1

    print(f"\nDone: {success} succeeded, {failed} failed")

    if failed > 0:
        print("\nSome models failed to download. You may need to download them manually:")
        for name, info in selected.items():
            dest = models_dir / name
            if not dest.exists():
                print(f"  {name}: {info['url']}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())