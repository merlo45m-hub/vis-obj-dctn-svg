"""
TripoSR / TripoSplat 2D→3D Converter
Fast single-image 3D reconstruction using TripoSR (PyTorch) or TripoSplat (ONNX).

Supports dual environment:
- Termux: ONNX Runtime for TripoSplat, CLI fallback for TripoSR
- Shroot (Ubuntu): Full TripoSR Python API with PyTorch
"""

import logging
import tempfile
import subprocess
import os
from pathlib import Path
from typing import Dict, Any, Optional, List

import numpy as np

# Environment detection
IN_SHROOT = os.environ.get("SHROOT_ENV") == "1" or Path("/.shroot").exists()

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

try:
    from tsr.system import TSR
    TSRAVAILABLE = True
except ImportError:
    TSRAVAILABLE = False

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

logger = logging.getLogger(__name__)


class DINOv2FeatureExtractor:
    """DINOv2 ONNX feature extractor for TripoSplat."""

    def __init__(self, model_path: str, device: str = "cpu"):
        if not ONNX_AVAILABLE:
            raise RuntimeError("onnxruntime not installed. Install with: pip install onnxruntime")

        providers = ["CPUExecutionProvider"] if device == "cpu" else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(model_path, providers=providers)

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        logger.info(f"DINOv2 feature extractor loaded from {model_path} on {device}")

    def extract_features(self, image_tensor: np.ndarray) -> np.ndarray:
        """
        Extract DINOv2 features from image tensor.

        Args:
            image_tensor: [1, 3, H, W] normalized image tensor

        Returns:
            features: [1, num_tokens, feature_dim] - last_hidden_state
        """
        outputs = self.session.run([self.output_name], {self.input_name: image_tensor})
        return outputs[0]  # [1, num_tokens, 1024] for large, [1, num_tokens, 768] for base


class TripoSRConverter:
    """TripoSR 3D reconstruction model (Shroot only)."""

    def __init__(self, model_dir: str, device: str = "cpu"):
        if not TORCH_AVAILABLE:
            raise RuntimeError("torch not installed. Install with: pip install torch torchvision")
        if not TSRAVAILABLE:
            raise RuntimeError("tsr package not installed. Install with: pip install git+https://github.com/VAST-AI-Research/TripoSR.git")

        self.device = torch.device(device)
        self.model_dir = Path(model_dir)
        self.model = None
        self._load_model()

    def _load_model(self):
        """Load TripoSR model from checkpoint."""
        config_path = self.model_dir / "config.yaml"
        checkpoint_path = self.model_dir / "model.ckpt"

        if not config_path.exists() or not checkpoint_path.exists():
            logger.warning(f"TripoSR model files not found in {self.model_dir}")
            logger.warning("Expected: config.yaml and model.ckpt")
            return

        # Load using TripoSR's official method
        self.model = TSR.from_pretrained(str(self.model_dir), config_name="config.yaml")
        self.model.to(self.device)
        self.model.eval()
        logger.info(f"TripoSR model loaded from {self.model_dir} on {self.device}")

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
            scene_codes = self.model(image_tensor)
            mesh = self.model.extract_mesh(scene_codes, resolution=256, threshold=25.0)

        # Convert to numpy
        vertices = mesh.vertices.cpu().numpy() if hasattr(mesh.vertices, 'cpu') else mesh.vertices
        faces = mesh.faces.cpu().numpy() if hasattr(mesh.faces, 'cpu') else mesh.faces

        return {
            "vertices": vertices,
            "faces": faces,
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
            logger.info(f"Mesh exported to {output_path}")
            return True

        except Exception as e:
            logger.exception(f"Mesh export failed: {e}")
            return False


class TripoSplatONNXConverter:
    """TripoSplat 3D reconstruction using ONNX Runtime (flow-matching 3D Gaussian Splatting)."""

    def __init__(self, model_path: str, device: str = "cpu", dino_model_path: str = None):
        if not ONNX_AVAILABLE:
            raise RuntimeError("onnxruntime not installed. Install with: pip install onnxruntime")

        self.device = device
        self.model_path = Path(model_path)

        providers = ["CPUExecutionProvider"] if device == "cpu" else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)

        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]

        # Initialize DINOv2 feature extractor
        self.dino_extractor = None
        if dino_model_path and Path(dino_model_path).exists():
            self.dino_extractor = DINOv2FeatureExtractor(dino_model_path, device)
            logger.info(f"DINOv2 feature extractor initialized from {dino_model_path}")
        else:
            logger.warning("DINOv2 model not provided - TripoSplat will not work without features")

        logger.info(f"TripoSplat ONNX model loaded from {model_path} on {device}")
        logger.info(f"Inputs: {self.input_names}")
        logger.info(f"Outputs: {self.output_names}")

    def preprocess_image(self, image_path: str, size: int = 256) -> np.ndarray:
        """Preprocess image - returns RGB image tensor for feature extractor."""
        from PIL import Image
        import torchvision.transforms as T

        image = Image.open(image_path).convert("RGB")

        transform = T.Compose([
            T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

        tensor = transform(image).unsqueeze(0).numpy()  # [1, 3, H, W]
        return tensor

    def preprocess_for_dino(self, image_path: str, size: int = 896) -> np.ndarray:
        """Preprocess image for DINOv2 (requires larger input for 4101 tokens)."""
        from PIL import Image
        import torchvision.transforms as T

        image = Image.open(image_path).convert("RGB")

        transform = T.Compose([
            T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # ImageNet normalization
        ])

        tensor = transform(image).unsqueeze(0).numpy()  # [1, 3, H, W]
        return tensor

    def _project_features(self, features: np.ndarray, target_dim1: int = 1280, target_dim2: int = 128) -> tuple:
        """
        Project DINOv2 features to TripoSplat expected dimensions.

        This is a simplified projection - in practice, TripoSplat uses learned projections.
        For now, we use random projections (placeholder for learned weights).
        """
        # features: [1, num_tokens, 1024]
        # Simple linear projection to 1280 and 128
        # In production, these would be learned projection matrices
        np.random.seed(42)  # Deterministic for testing
        W1 = np.random.randn(features.shape[-1], target_dim1).astype(np.float32)
        W2 = np.random.randn(features.shape[-1], target_dim2).astype(np.float32)

        feature1 = np.matmul(features, W1)  # [1, num_tokens, 1280]
        feature2 = np.matmul(features, W2)  # [1, num_tokens, 128]

        return feature1, feature2

    def reconstruct(self, image_tensor: np.ndarray, num_views: int = 4) -> Dict[str, Any]:
        """
        Run 3D reconstruction via TripoSplat flow-matching.

        Uses DINOv2 for feature extraction, then projects to TripoSplat dimensions.
        """
        if self.dino_extractor is None:
            logger.error("DINOv2 feature extractor not initialized")
            return {"vertices": np.array([]), "faces": np.array([]), "textures": None}

        try:
            

            # For now, use the provided image_tensor and resize if needed
            # This is a simplified implementation
            features = self.dino_extractor.extract_features(image_tensor)
            logger.info(f"DINOv2 features shape: {features.shape}")

            # Project to TripoSplat dimensions
            feature1, feature2 = self._project_features(features)
            logger.info(f"Projected feature1: {feature1.shape}, feature2: {feature2.shape}")

            # NOTE: Full TripoSplat requires:
            # - latent: [1, 8192, 16] (initialized from noise)
            # - camera: [1, 1, 5] (estimated or fixed)
            # - t: [1] (timestep for flow matching)
            # - feature1, feature2: from DINOv2
            # - Flow-matching sampling loop (multiple denoising steps)

            # This is a minimal test - run one forward pass with dummy inputs
            latent = np.random.randn(1, 8192, 16).astype(np.float32)
            camera = np.array([[[1.0, 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32)
            t = np.array([0.5], dtype=np.float32)

            inputs = {
                "latent": latent,
                "camera": camera,
                "t": t,
                "feature1": feature1.astype(np.float32),
                "feature2": feature2.astype(np.float32),
            }

            # Match input names
            feed_dict = {}
            for name in self.input_names:
                if name in inputs:
                    feed_dict[name] = inputs[name]
                else:
                    logger.warning(f"Missing input: {name}")

            if len(feed_dict) == len(self.input_names):
                outputs = self.session.run(self.output_names, feed_dict)
                logger.info(f"TripoSplat outputs: {[o.shape for o in outputs]}")
                # v_latent: [1, 8192, 16], v_camera: [1, 1, 5]
                # Would need to convert Gaussian splatting to mesh
            else:
                logger.warning(f"Could not run TripoSplat - missing inputs. Provided: {list(feed_dict.keys())}")

            # Return empty for now - full Gaussian->mesh conversion needed
            return {"vertices": np.array([]), "faces": np.array([]), "textures": None}

        except Exception as e:
            logger.error(f"TripoSplat reconstruction failed: {e}")
            return {"vertices": np.array([]), "faces": np.array([]), "textures": None}


def _run_triposr_cli(input_path: str, output_dir: str, num_views: int = 4) -> Optional[str]:
    """Run TripoSR via CLI (fallback for Termux)."""
    try:
        cmd = [
            "python", "-m", "tsr",
            "--input", input_path,
            "--output", output_dir,
            "--num_views", str(num_views),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode == 0:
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
                          num_views: int = 4, config: Optional[Dict] = None,
                          backend: str = "auto",
                          detections: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """
    Convert 2D image/SVG to 3D model.

    Args:
        input_path: Path to 2D image or SVG
        output_format: "glb", "obj", or "ply"
        num_views: Number of views for reconstruction
        config: Optional configuration with model_dir, device, model_type (triposr/triposplat)
        backend: "auto" (scutta when available), "scutta" (code-based CSG), or a
            tripo backend name to force reconstruction
        detections: Optional pre-computed detections; when omitted, scutta runs detection

    Returns:
        Dict with output path and metadata
    """
    try:
        input_path = Path(input_path)
        if not input_path.exists():
            return {"success": False, "error": f"Input not found: {input_path}"}

        backend = (backend or "auto").lower()

        if backend in ("auto", "scutta"):
            from to3d.scutta import convert_detections_to_3d, scutta_available

            use_scutta = backend == "scutta" or scutta_available()
            if use_scutta:
                det_source = input_path
                if input_path.suffix.lower() == ".svg":
                    png_path = await _svg_to_png(input_path)
                    if not png_path:
                        return {"success": False, "error": "Failed to convert SVG to PNG for detection"}
                    det_source = Path(png_path)

                if detections is None:
                    from detection.detector import detect_objects

                    det_result = await detect_objects(str(det_source))
                    if not det_result.get("success"):
                        return {"success": False, "error": f"detection failed: {det_result.get('error')}"}
                    detections = det_result.get("detections") or []

                if not detections:
                    return {"success": False, "error": "No detections; the code-based 3D backend needs at least one detected region"}

                result = convert_detections_to_3d(
                    detections,
                    output_format=output_format,
                    output_dir="output/3d",
                    stem=input_path.stem,
                )
                result["input_path"] = str(input_path)
                return result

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

        model_type = config.get("model_type", "triposplat") if config else "triposplat"
        device = config.get("device", "cpu") if config else "cpu"

        result_path = None

        # Try TripoSplat ONNX (Termux and Shroot)
        if model_type == "triposplat" and ONNX_AVAILABLE:
            try:
                logger.info("Running TripoSplat via ONNX Runtime")
                model_path = config.get("model_path", "models/triposplat_onnx/triposplat_flow.onnx")
                dino_path = config.get("dino_model_path", "models/dinov2-large.onnx")
                converter = TripoSplatONNXConverter(model_path, device, dino_model_path=dino_path)
                image_tensor = converter.preprocess_image(str(input_path))
                mesh_data = converter.reconstruct(image_tensor, num_views)
                vertices = mesh_data.get("vertices")
                faces = mesh_data.get("faces")
                if vertices is not None and len(vertices) > 0 and faces is not None and len(faces) > 0:
                    if TRIMESH_AVAILABLE:
                        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
                        mesh.export(str(output_path))
                        result_path = str(output_path)
                else:
                    logger.warning("TripoSplat returned empty mesh - feature extractor not implemented")
            except Exception as e:
                logger.warning(f"TripoSplat ONNX failed: {e}")

        # Try full TripoSR Python API (Shroot only) - fallback
        if not result_path and IN_SHROOT and TORCH_AVAILABLE and TSRAVAILABLE:
            model_dir = config.get("model_dir", "models/triposr") if config else "models/triposr"
            try:
                logger.info("Running TripoSR via Python API (Shroot)")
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
            logger.info("Falling back to TripoSR CLI")
            result_path = _run_triposr_cli(str(input_path), str(output_dir), num_views)

        if result_path and Path(result_path).exists():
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