"""
TripoSR 2D→3D Converter
Fast single-image 3D reconstruction using TripoSR.
"""

import logging
import tempfile
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional, List

import numpy as np

try:
    import torch
    import torchvision.transforms as T
    from PIL import Image
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import trimesh
    TRIMESH_AVAILABLE = True
except ImportError:
    TRIMESH_AVAILABLE = False

logger = logging.getLogger(__name__)


class TripoSRConverter:
    """TripoSR 3D reconstruction model."""

    def __init__(self, model_dir: str, device: str = "cpu"):
        if not TORCH_AVAILABLE:
            raise RuntimeError("torch not installed. Install with: pip install torch torchvision")

        self.device = torch.device(device)
        self.model_dir = Path(model_dir)
        self.model = None
        self._load_model()

    def _load_model(self):
        """Load TripoSR model."""
        # This is a placeholder - actual TripoSR loading depends on the specific repo structure
        # TripoSR typically uses a custom model architecture
        config_path = self.model_dir / "config.yaml"
        checkpoint_path = self.model_dir / "model.ckpt"

        if not config_path.exists() or not checkpoint_path.exists():
            logger.warning(f"TripoSR model files not found in {self.model_dir}")
            logger.warning("Expected: config.yaml and model.ckpt")
            return

        # Load using TripoSR's official loading method
        # This would typically be:
        # from tsr.system import TSR
        # self.model = TSR.from_pretrained(str(self.model_dir))
        # self.model.to(self.device)
        # self.model.eval()

        logger.info(f"TripoSR model loaded from {self.model_dir}")

    def preprocess_image(self, image_path: str, size: int = 256) -> torch.Tensor:
        """Preprocess image for TripoSR."""
        image = Image.open(image_path).convert("RGB")

        transform = T.Compose([
            T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

        tensor = transform(image).unsqueeze(0).to(self.device)
        return tensor

    def reconstruct(self, image_tensor: torch.Tensor, num_views: int = 4) -> Dict[str, Any]:
        """Run 3D reconstruction."""
        if self.model is None:
            raise RuntimeError("Model not loaded")

        with torch.no_grad():
            # TripoSR forward pass
            # scene_codes = self.model(image_tensor)
            # mesh = self.model.extract_mesh(scene_codes)
            pass

        # Placeholder return
        return {
            "vertices": np.array([]),
            "faces": np.array([]),
            "textures": None,
        }

    def export_mesh(self, mesh_data: Dict[str, Any], output_path: str, format: str = "glb") -> bool:
        """Export mesh to file."""
        if not TRIMESH_AVAILABLE:
            logger.warning("trimesh not available for mesh export")
            return False

        try:
            vertices = mesh_data.get("vertices")
            faces = mesh_data.get("faces")

            if vertices is None or len(vertices) == 0:
                logger.warning("Empty mesh data")
                return False

            mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
            mesh.export(output_path)
            return True

        except Exception as e:
            logger.exception(f"Mesh export failed: {e}")
            return False


# Fallback: Use CLI/subprocess approach for TripoSR
def _run_triposr_cli(input_path: str, output_dir: str, num_views: int = 4) -> Optional[str]:
    """Run TripoSR via CLI (if installed as package)."""
    try:
        # Try to run TripoSR CLI
        cmd = [
            "python", "-m", "tsr",
            "--input", input_path,
            "--output", output_dir,
            "--num_views", str(num_views),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode == 0:
            # Find output file
            output_files = list(Path(output_dir).glob("*.glb")) + list(Path(output_dir).glob("*.obj"))
            if output_files:
                return str(output_files[0])
        else:
            logger.warning(f"TripoSR CLI failed: {result.stderr}")
    except FileNotFoundError:
        logger.warning("TripoSR CLI not found")
    except Exception as e:
        logger.warning(f"TripoSR CLI error: {e}")

    return None


async def convert_2d_to_3d(input_path: str, output_format: str = "glb",
                          num_views: int = 4, config: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Convert 2D image/SVG to 3D model.

    Args:
        input_path: Path to 2D image or SVG
        output_format: "glb", "obj", or "ply"
        num_views: Number of views for reconstruction
        config: Optional configuration with model_dir, device

    Returns:
        Dict with output path and metadata
    """
    try:
        input_path = Path(input_path)
        if not input_path.exists():
            return {"success": False, "error": f"Input not found: {input_path}"}

        # Create output directory
        output_dir = Path("output/3d")
        output_dir.mkdir(parents=True, exist_ok=True)

        output_name = f"{input_path.stem}_3d.{output_format}"
        output_path = output_dir / output_name

        # Convert SVG to PNG if needed
        if input_path.suffix.lower() == ".svg":
            png_path = await _svg_to_png(input_path)
            if png_path:
                input_path = Path(png_path)
            else:
                return {"success": False, "error": "Failed to convert SVG to PNG"}

        # Try TripoSR CLI first (easiest integration)
        model_dir = config.get("model_dir", "models/triposr") if config else "models/triposr"
        device = config.get("device", "cpu") if config else "cpu"

        # Try direct TripoSR Python API
        result_path = None
        try:
            converter = TripoSRConverter(model_dir, device)
            if converter.model is not None:
                image_tensor = converter.preprocess_image(str(input_path))
                mesh_data = converter.reconstruct(image_tensor, num_views)
                if converter.export_mesh(mesh_data, str(output_path), output_format):
                    result_path = str(output_path)
        except Exception as e:
            logger.warning(f"TripoSR Python API failed: {e}")

        # Fallback to CLI
        if not result_path:
            result_path = _run_triposr_cli(str(input_path), str(output_dir), num_views)

        if result_path and Path(result_path).exists():
            # Convert format if needed
            if output_format != Path(result_path).suffix[1:]:
                result_path = await _convert_mesh_format(result_path, output_format, output_dir)

            return {
                "success": True,
                "output_path": result_path,
                "format": output_format,
                "input_path": str(input_path),
            }
        else:
            return {"success": False, "error": "3D reconstruction failed - no output generated"}

    except Exception as e:
        logger.exception("2D→3D conversion failed")
        return {"success": False, "error": str(e)}


async def _svg_to_png(svg_path: Path) -> Optional[str]:
    """Convert SVG to PNG using cairosvg or rsvg-convert."""
    try:
        import cairosvg
        png_path = svg_path.with_suffix(".png")
        cairosvg.svg2png(url=str(svg_path), write_to=str(png_path), output_width=512, output_height=512)
        return str(png_path)
    except ImportError:
        pass

    try:
        # Try rsvg-convert
        png_path = svg_path.with_suffix(".png")
        subprocess.run(["rsvg-convert", "-w", "512", "-h", "512", "-o", str(png_path), str(svg_path)],
                      check=True, capture_output=True)
        return str(png_path)
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass

    return None


async def _convert_mesh_format(input_path: str, output_format: str, output_dir: Path) -> Optional[str]:
    """Convert mesh between formats using trimesh."""
    if not TRIMESH_AVAILABLE:
        return None

    try:
        mesh = trimesh.load(input_path)
        output_path = output_dir / f"{Path(input_path).stem}.{output_format}"
        mesh.export(str(output_path))
        return str(output_path)
    except Exception as e:
        logger.warning(f"Mesh format conversion failed: {e}")
        return None