"""
Configuration module for video preprocessing pipeline.
"""
import os
from pathlib import Path
from typing import Tuple
import torch

# Set environment variables for thread control
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"


class PreprocessConfig:
    """Configuration for preprocessing pipeline"""
    
    input_videos_dir: str = "input_videos"
    output_dir: str = "processed_videos"
    
    target_fps: int = 24
    target_size: Tuple[int, int] = (512, 512)
    max_frames_per_video: int = 150
    SAMPLE_SIZE_PER_DATASET: int = 30
    
    colmap_executable: str = "/home/stanleyomondi/miniconda3/bin/colmap"
    depth_model: str = "LiheYoung/depth-anything-large-hf"
    flow_format: str = "npy"
    
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def __init__(self):
        """Initialize configuration and create necessary directories."""
        Path(self.output_dir).mkdir(exist_ok=True)
        main_input_dir = Path(self.input_videos_dir)
        main_input_dir.mkdir(exist_ok=True)
        
        # Ensure all input subdirectories exist
        for source, details in DATA_SOURCES.items():
            sub_dir = main_input_dir / details["input_folder"]
            sub_dir.mkdir(exist_ok=True)


# Data sources configuration
DATA_SOURCES = {
    "animals": {"input_folder": "animals", "processor": "images"},
    "TANT": {"input_folder": "tanksandtemples_videos", "processor": "video"}
}
