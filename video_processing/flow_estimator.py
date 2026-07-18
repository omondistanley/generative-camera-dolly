"""
Optical flow estimation module.
Computes forward/backward optical flows between consecutive frames.
"""
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
from typing import List, Tuple

from .config import PreprocessConfig


class FlowEstimator:
    """
    Compute forward/backward optical flows between consecutive frames
    and returns lists of numpy arrays (forward, backward).
    """
    def __init__(self, config: PreprocessConfig):
        self.config = config

    def _load_and_prepare(self, path: Path):
        """Load and prepare image for flow computation."""
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {path}")
        img_resized = cv2.resize(img, self.config.target_size, interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
        return gray, img_resized

    def compute_flow(self, frames_dir: str, output_dir: str) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Compute optical flow between consecutive frames.
        
        Args:
            frames_dir: Directory containing frame images
            output_dir: Directory to save flow files
            
        Returns:
            Tuple of (forward_flows, backward_flows) as lists of numpy arrays
        """
        frames_dir = Path(frames_dir)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        frame_paths = sorted(frames_dir.glob("frame_*.png"))
        num = len(frame_paths)
        if num < 2:
            return [], []

        flows_fwd = []
        flows_bwd = []

        prev_gray, _ = self._load_and_prepare(frame_paths[0])

        for i in tqdm(range(1, num), desc="Flow Estimation"):
            cur_gray, _ = self._load_and_prepare(frame_paths[i])

            flow_fwd = cv2.calcOpticalFlowFarneback(
                prev_gray, cur_gray,
                None,
                pyr_scale=0.5,
                levels=3,
                winsize=15,
                iterations=3,
                poly_n=5,
                poly_sigma=1.2,
                flags=0
            )
            flow_bwd = cv2.calcOpticalFlowFarneback(
                cur_gray, prev_gray,
                None,
                pyr_scale=0.5,
                levels=3,
                winsize=15,
                iterations=3,
                poly_n=5,
                poly_sigma=1.2,
                flags=0
            )

            np.save(out_dir / f"flow_fwd_{i-1:06d}.npy", flow_fwd.astype(np.float32))
            np.save(out_dir / f"flow_bwd_{i-1:06d}.npy", flow_bwd.astype(np.float32))

            flows_fwd.append(flow_fwd)
            flows_bwd.append(flow_bwd)

            prev_gray = cur_gray

        return flows_fwd, flows_bwd
