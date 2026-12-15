"""
SVG Generator Ensemble
Uses llama.cpp for GGUF model inference.
"""

import logging
import re
from pathlib import Path
from typing import Dict, Any, List, Optional

from .template import generate_template_svg

try:
    from llama_cpp import Llama
    LLAMA_CPP_AVAILABLE = True
except ImportError:
    LLAMA_CPP_AVAILABLE = False
    Llama = None

logger = logging.getLogger(__name__)


class SVGGenerator:
    """Base class for SVG generation models."""

    def __init__(self, model_path: str, name: str, context_length: int = 4096,
                 temperature: float = 0.7, top_p: float = 0.9, device: str = "cpu",
                 prompt_style: str = "chat"):
        if not LLAMA_CPP_AVAILABLE:
            raise RuntimeError("llama-cpp-python not installed. Install with: pip install llama-cpp-python")

        self.name = name
        self.model_path = model_path
        self.prompt_style = prompt_style

        # Determine GPU layers based on device
        n_gpu_layers = -1 if device in ("cuda", "metal") else 0

        self.llm = Llama(
            model_path=model_path,
            n_ctx=context_length,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )
        self.temperature = temperature
        self.top_p = top_p

        logger.info(f"Loaded SVG generator: {name} from {model_path}")

    def generate(self, prompt: str, width: int = 512, height: int = 512) -> str:
        """Generate SVG from prompt."""
        # Format prompt for SVG generation
        formatted_prompt = self._format_prompt(prompt, width, height)

        # Generate
        response = self.llm(
            formatted_prompt,
            max_tokens=2048,
            temperature=self.temperature,
            top_p=self.top_p,
            stop=["</svg>", "<|end|>", "<|im_end|>"],
            echo=False,
        )

        text = response["choices"][0]["text"]
        svg = self._extract_svg(text, width, height)
        return svg

    def _format_prompt(self, prompt: str, width: int, height: int) -> str:
        """Format prompt for the model."""
        if self.prompt_style == "completion":
            return (
                f"Create a valid SVG of: {prompt}\n"
                "Keep it simple: use a few basic shapes, and output only valid, complete SVG code.\n"
                f'Use viewBox="0 0 {width} {height}".\n'
                f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">'
            )
        return f"""<|im_start|>system
You are an expert SVG designer. Create clean, valid SVG code based on the user's description.
Use viewBox="0 0 {width} {height}" and include proper SVG structure.
Output ONLY the SVG code, no explanations.<|im_end|>
<|im_start|>user
{prompt}<|im_end|>
<|im_start|>assistant
"""

    def _extract_svg(self, text: str, width: int = 512, height: int = 512) -> str:
        """Extract SVG from model output."""
        # Find SVG tags
        svg_match = re.search(r'<svg.*?</svg>', text, re.DOTALL)
        if svg_match:
            return svg_match.group(0)

        # Fallback: look for <svg> and add closing tag
        if "<svg" in text:
            start = text.index("<svg")
            svg_content = text[start:]
            if "</svg>" not in svg_content:
                svg_content += "</svg>"
            return svg_content

        # Last resort: wrap in basic SVG
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">'
                f'{text}</svg>')


class SVGGeneratorEnsemble:
    """Ensemble of multiple SVG generators with voting."""

    def __init__(self, generators: List[SVGGenerator]):
        self.generators = generators

    def generate(self, prompt: str, width: int = 512, height: int = 512,
                 strategy: str = "weighted") -> Dict[str, Any]:
        """Generate SVG using ensemble strategy."""
        results = []

        for gen in self.generators:
            try:
                svg = gen.generate(prompt, width, height)
                quality = self._assess_quality(svg)
                results.append({
                    "generator": gen.name,
                    "svg": svg,
                    "quality": quality,
                })
            except Exception as e:
                logger.warning(f"Generator {gen.name} failed: {e}")
                results.append({
                    "generator": gen.name,
                    "svg": "",
                    "quality": 0.0,
                    "error": str(e),
                })

        # Select best based on strategy
        if strategy == "weighted":
            best = max(results, key=lambda x: x["quality"])
        elif strategy == "best_quality":
            valid = [r for r in results if r["quality"] > 0.5]
            best = max(valid, key=lambda x: x["quality"]) if valid else results[0]
        else:  # majority or first valid
            valid = [r for r in results if r["quality"] > 0]
            best = valid[0] if valid else results[0]

        return {
            "svg": best["svg"],
            "generator": best["generator"],
            "quality": best["quality"],
            "all_results": results,
        }

    def _assess_quality(self, svg: str) -> float:
        """Assess SVG quality (0-1)."""
        if not svg or len(svg) < 50:
            return 0.0

        score = 0.0
        # Has proper SVG structure
        if svg.strip().startswith("<svg"):
            score += 0.2
        if "</svg>" in svg:
            score += 0.2
        # Has viewBox
        if "viewBox" in svg:
            score += 0.2
        # Has xmlns
        if "xmlns" in svg:
            score += 0.1
        # Has actual drawing elements
        elements = ["<path", "<rect", "<circle", "<ellipse", "<line", "<polygon", "<g", "<text"]
        if any(el in svg for el in elements):
            score += 0.3

        return min(score, 1.0)


# Global ensemble instance (lazy initialization)
_ensemble: Optional[SVGGeneratorEnsemble] = None


def _get_ensemble(config: Optional[Dict] = None) -> SVGGeneratorEnsemble:
    """Get or create global SVG generator ensemble."""
    global _ensemble
    if _ensemble is None:
        if not LLAMA_CPP_AVAILABLE:
            raise RuntimeError("llama-cpp-python not installed")

        generators = []

        # Default fallback matches config/models.yaml active text-to-SVG model
        model_configs = [
            {
                "name": "svg_code_generator",
                "path": "models/svg-code-generator.Q4_K_M.gguf",
                "context_length": 4096,
                "temperature": 0.2,
                "top_p": 0.9,
                "prompt_style": "completion",
            },
        ]

        if config and "svg_generators" in config:
            model_configs = config["svg_generators"]

        for mc in model_configs:
            path = mc.get("path") or mc.get("model_path")
            if path and Path(path).exists():
                gen = SVGGenerator(
                    model_path=path,
                    name=mc["name"],
                    context_length=mc.get("context_length", 4096),
                    temperature=mc.get("temperature", 0.7),
                    top_p=mc.get("top_p", 0.9),
                    device=mc.get("device", "cpu"),
                    prompt_style=mc.get("prompt_style", "chat"),
                )
                generators.append(gen)
            else:
                logger.warning(f"Model not found: {path}")

        if not generators:
            raise RuntimeError("No SVG generators available")

        _ensemble = SVGGeneratorEnsemble(generators)

    return _ensemble


def _resolve_models_config(config: Optional[Dict]) -> Dict:
    """Load config/models.yaml when callers pass config=None."""
    if config is not None:
        return config
    try:
        from config import load_config
        loaded = load_config()
        resolved = loaded.get("models") or loaded
        if isinstance(resolved, dict) and "svg_generators" not in resolved and "svg_generators" in loaded:
            return loaded
        return resolved if isinstance(resolved, dict) else {}
    except Exception as exc:
        logger.warning("Failed to load model config: %s", exc)
        return {}


def _require_non_empty_svg(svg: Optional[str]) -> str:
    """Ensure generated SVG text is non-empty before returning success."""
    if not svg or len(svg.strip()) < 50:
        raise RuntimeError("SVG generator returned empty output")
    return svg


async def generate_svg(prompt: str, style: str = "auto", width: int = 512,
                       height: int = 512, config: Optional[Dict] = None,
                       detections: Optional[List[Dict[str, Any]]] = None,
                       source_width: float = 512,
                       source_height: float = 512) -> Dict[str, Any]:
    """
    Generate SVG from prompt using ensemble.

    Args:
        prompt: Text prompt for SVG generation
        style: "metal", "unlimited", or "auto" (ensemble)
        width: SVG width
        height: SVG height
        config: Optional configuration

    Returns:
        Dict with SVG content and metadata
    """
    try:
        config = _resolve_models_config(config)
        ensemble = _get_ensemble(config)

        if style == "metal":
            # Use only metal generator
            metal_gen = next((g for g in ensemble.generators if "metal" in g.name.lower()), None)
            if metal_gen:
                svg = _require_non_empty_svg(metal_gen.generate(prompt, width, height))
                return {"success": True, "svg": svg, "generator": metal_gen.name, "quality": ensemble._assess_quality(svg)}
        elif style == "unlimited":
            # Use only unlimited generator
            unlimited_gen = next((g for g in ensemble.generators if "unlimited" in g.name.lower()), None)
            if unlimited_gen:
                svg = _require_non_empty_svg(unlimited_gen.generate(prompt, width, height))
                return {"success": True, "svg": svg, "generator": unlimited_gen.name, "quality": ensemble._assess_quality(svg)}

        # Auto: use ensemble
        result = ensemble.generate(prompt, width, height, strategy="weighted")
        svg = _require_non_empty_svg(result.get("svg"))
        return {
            "success": True,
            "svg": svg,
            "generator": result["generator"],
            "quality": result["quality"],
            "all_results": result["all_results"],
        }

    except Exception as e:
        logger.warning("SVG model unavailable or failed; using template: %s", e)
        fallback = generate_template_svg(
            prompt,
            detections=detections,
            width=width,
            height=height,
            style=style,
            source_width=source_width,
            source_height=source_height,
        )
        fallback["model_error"] = str(e)
        return fallback


async def refine_svg(svg_content: str, instructions: str, config: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Refine an existing SVG based on instructions.

    Args:
        svg_content: Existing SVG to refine
        instructions: Refinement instructions
        config: Optional configuration

    Returns:
        Dict with refined SVG
    """
    try:
        config = _resolve_models_config(config)
        ensemble = _get_ensemble(config)

        # Build refinement prompt
        prompt = f"""Refine this SVG based on the instructions.

Current SVG:
{svg_content}

Instructions: {instructions}

Provide the complete refined SVG:"""

        result = ensemble.generate(prompt, strategy="best_quality")
        svg = _require_non_empty_svg(result.get("svg"))
        return {
            "success": True,
            "svg": svg,
            "generator": result["generator"],
            "quality": result["quality"],
        }

    except Exception as e:
        logger.exception("SVG refinement failed")
        return {"success": False, "error": str(e), "svg": svg_content}