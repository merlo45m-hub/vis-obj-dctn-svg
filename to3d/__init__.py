"""
2D to 3D Conversion Module
TripoSR implementation for single-image 3D reconstruction.
"""

from .code_adapter import convert_2d_to_3d_code

__all__ = ["convert_2d_to_3d", "TripoSRConverter", "convert_2d_to_3d_code"]


def __getattr__(name: str):
    if name == "convert_2d_to_3d":
        from .converter import convert_2d_to_3d
        return convert_2d_to_3d
    if name == "TripoSRConverter":
        from .converter import TripoSRConverter
        return TripoSRConverter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")