#!/bin/bash
# Shroot Heavy Dependencies Installer for vis-obj-dctn-svg
# Run inside MagicDesk: User console → New session → User → paste this script
# Or: shroot login ubuntu -- sh install_shroot_heavy.sh

set -euo pipefail

ENV_NAME="${1:-vis-obj-dctn-svg}"
PYTHON_VERSION="3.11"

echo "=== Installing heavy dependencies for $ENV_NAME in Shroot ==="

# Update and install base packages
apt-get update && apt-get install -y \
    python3 python3-venv python3-pip python3-dev \
    git cmake build-essential \
    libglib2.0-0 libsm6 libxext6 libxrender-dev libgl1-mesa-glx \
    libgoogle-glog-dev libgflags-dev libatlas-base-dev \
    wget curl unzip \
    portaudio19-dev libsndfile1 ffmpeg \
    2>/dev/null || true

# Create virtual environment
VENV_DIR="/opt/venv/$ENV_NAME"
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

# Upgrade pip
pip install --upgrade pip setuptools wheel

# Install PyTorch CPU (ARM64) - use official PyTorch index
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install ONNX Runtime
pip install onnxruntime

# Install TripoSR dependencies
pip install \
    trimesh[easy] \
    pyglet \
    imageio \
    imageio-ffmpeg \
    rich \
    tqdm \
    pyyaml \
    opencv-python-headless

# Install chromadb
pip install chromadb

# Install audio dependencies
pip install \
    soundfile \
    librosa \
    scipy \
    transformers \
    accelerate \
    huggingface_hub

# Install llama.cpp Python bindings
pip install llama-cpp-python

# Install TripoSR from source (since no PyPI package)
cd /tmp
if [ ! -d "TripoSR" ]; then
    git clone https://github.com/VAST-AI-Research/TripoSR.git
fi
cd TripoSR
pip install -e .

# Create model directories
mkdir -p /mnt/android/models/triposr
mkdir -p /mnt/android/models/chromadb

# Verify installations
echo "=== Verification ==="
python3 -c "
import torch
print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')
import onnxruntime as ort
print(f'ONNX Runtime: {ort.__version__}')
import chromadb
print(f'ChromaDB: {chromadb.__version__}')
import tsr
print(f'TripoSR: OK')
import llama_cpp
print(f'llama-cpp-python: OK')
import soundfile, librosa
print(f'Audio libs: OK')
"

# Create helper script for easy activation
cat > /usr/local/bin/vis-obj-dctn-svg-env << 'EOF'
#!/bin/bash
source /opt/venv/vis-obj-dctn-svg/bin/activate
export PYTHONPATH="/mnt/android/claude-projects/vis-obj-dctn-svg:$PYTHONPATH"
exec "$@"
EOF
chmod +x /usr/local/bin/vis-obj-dctn-svg-env

echo "=== Installation complete ==="
echo "Activate with: source /opt/venv/vis-obj-dctn-svg/bin/activate"
echo "Or use: vis-obj-dctn-svg-env python your_script.py"
echo ""
echo "Models should be placed in /mnt/android/models/ (bind-mounted from Android)"
echo "Project code at /mnt/android/claude-projects/vis-obj-dctn-svg"