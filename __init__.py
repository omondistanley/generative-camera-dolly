"""
Video Processing Package

A modular package for preprocessing video data including:
- Frame extraction
- Optical flow estimation
- Depth estimation
- Semantic segmentation
- Camera pose estimation (COLMAP)
- Pose refinement and kinematics analysis
"""

__version__ = "1.0.0"

from .config import PreprocessConfig, DATA_SOURCES
from .flow_estimator import FlowEstimator
from .pose_refiner import PoseRefiner
from .depth_segmentation import DepthEstimator, Segmentor
from .frame_extraction import FrameExtractor, DataLoader, COLMAPProcessor, check_image_quality
from .pipeline import PreprocessingPipeline

__all__ = [
    "PreprocessConfig",
    "DATA_SOURCES",
    "FlowEstimator",
    "PoseRefiner",
    "DepthEstimator",
    "Segmentor",
    "FrameExtractor",
    "DataLoader",
    "COLMAPProcessor",
    "check_image_quality",
    "PreprocessingPipeline",
]
