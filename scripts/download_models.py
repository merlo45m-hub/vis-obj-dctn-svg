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
    "yolov10n.onnx": {
        "url": "https://github.com/THU-MIG/yolov10/releases/download/v1.1/yolov10n.onnx",
        "sha256": "placeholder",  # Update with actual hash
        "category": "critical",
        "description": "YOLOv10n object detector (6MB)",
    },
    "triposr": {
        "url": "https://huggingface.co/VA3C/TripoSR/resolve/main/",
        "sha256": "folder",
        "category": "critical",
        "description": "TripoSR 2D→3D model (folder)",
        "is_folder": True,
    },
    "inkling-2-mini-pi-adapted.Q4_K_M.gguf": {
        "url": "https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted-GGUF/resolve/main/inkling-2-mini-pi-adapted.Q4_K_M.gguf",
        "sha256": "placeholder",
        "category": "critical",
        "description": "Orchestrator LLM (Inkling-2-Mini)",
    },
    "qwen3-embedding-0.6b.onnx": {
        "url": "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/resolve/main/onnx/model.onnx",
        "sha256": "placeholder",
        "category": "critical",
        "description": "Qwen3 Embedding model",
    },

    # High priority models
    "ultimate-svg-metal-0.5b.Q4_K_M.gguf": {
        "url": "https://huggingface.co/Ultimate-SVG-Metal-0.5b-GGUF/resolve/main/ultimate-svg-metal-0.5b.Q4_K_M.gguf",
        "sha256": "placeholder",
        "category": "high",
        "description": "Ultimate SVG Metal generator (verify HF repo exists)",
    },
    "ernie-unlimited-svg-0.5b.Q4_K_M.gguf": {
        "url": "https://huggingface.co/ERNIE-Unlimited-SVG-0.5b-GGUF/resolve/main/ernie-unlimited-svg-0.5b.Q4_K_M.gguf",
        "sha256": "placeholder",
        "category": "high",
        "description": "ERNIE Unlimited SVG generator (verify HF repo exists)",
    },
    "nemotron-3.5-rerank-1b.onnx": {
        "url": "https://huggingface.co/NVIDIA/Nemotron-3.5-Rerank/resolve/main/onnx/model.onnx",
        "sha256": "placeholder",
        "category": "high",
        "description": "Nemotron 3.5 Reranker (verify HF repo exists)",
    },
    "nemotron-3.5-parse.Q4_K_M.gguf": {
        "url": "https://huggingface.co/NVIDIA/Nemotron-3.5-Parse-GGUF/resolve/main/nemotron-3.5-parse.Q4_K_M.gguf",
        "sha256": "placeholder",
        "category": "high",
        "description": "Nemotron 3.5 Parser (verify HF repo exists)",
    },

    # Optional audio models
    "moss-tts-nano.onnx": {
        "url": "https://huggingface.co/ayeeyokoris/MOSS-TTS-Nano-100M-SO-EN-HD/resolve/main/onnx/model.onnx",
        "sha256": "placeholder",
        "category": "optional",
        "description": "MOSS TTS Nano",
    },
    "gigaam-v4.onnx": {
        "url": "https://huggingface.co/ai-sage/GigaAM-v4/resolve/main/onnx/model.onnx",
        "sha256": "placeholder",
        "category": "optional",
        "description": "GigaAM v4 ASR",
    },
    "qwen-audio-3.1-tiny.Q4_K_M.gguf": {
        "url": "https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands-GGUF/resolve/main/qwen-audio-3.1-tiny.Q4_K_M.gguf",
        "sha256": "placeholder",
        "category": "optional",
        "description": "Qwen Audio Tiny",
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