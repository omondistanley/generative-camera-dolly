"""
Pose refinement module.
Temporal smoothing-based pose refiner that improves frame-to-frame consistency
of COLMAP poses and computes kinematic metrics.
"""
import numpy as np
import cv2
from typing import Dict, List

from .config import PreprocessConfig


class PoseRefiner:
    """
    Temporal smoothing-based pose refiner that improves frame-to-frame consistency
    of COLMAP poses and metrics.
    """
    def __init__(self, config: PreprocessConfig):
        self.config = config

    def mat_from_flat(self, mat_list):
        """Convert flat list to 4x4 matrix."""
        return np.array(mat_list).reshape(4, 4) if np.array(mat_list).size == 16 else np.array(mat_list)

    def _to_rotvec(self, R):
        """Convert rotation matrix to rotation vector."""
        rvec, _ = cv2.Rodrigues(R.astype(np.float64))
        return rvec.reshape(3)

    def _from_rotvec(self, rvec):
        """Convert rotation vector to rotation matrix."""
        R, _ = cv2.Rodrigues(rvec.reshape(3, 1))
        return R

    def _smooth_trajectory(self, mats: List[np.ndarray], window: int = 5) -> List[np.ndarray]:
        """
        Smooth translations and rotation vectors using a moving-average window.
        
        Args:
            mats: List of 4x4 transformation matrices
            window: Size of smoothing window
            
        Returns:
            List of smoothed 4x4 transformation matrices
        """
        n = len(mats)
        trans = np.stack([m[:3, 3] for m in mats], axis=0)
        rotvecs = np.stack([self._to_rotvec(m[:3, :3]) for m in mats], axis=0)

        pad = window // 2
        trans_padded = np.pad(trans, ((pad, pad), (0, 0)), mode='edge')
        rot_padded = np.pad(rotvecs, ((pad, pad), (0, 0)), mode='edge')

        kernel = np.ones(window) / window
        trans_s = np.vstack([np.convolve(trans_padded[:, d], kernel, mode='valid') for d in range(3)]).T
        rot_s = np.vstack([np.convolve(rot_padded[:, d], kernel, mode='valid') for d in range(3)]).T

        smoothed = []
        for i in range(n):
            R_s = self._from_rotvec(rot_s[i])
            T = np.eye(4)
            T[:3, :3] = R_s
            T[:3, 3] = trans_s[i]
            smoothed.append(T)
        return smoothed

    def _calculate_kinematics(self, poses: Dict, start_frame_id: int, fps: int) -> List[Dict]:
        """
        Calculate kinematic metrics (speed, rotation magnitude, jerk) from poses.
        
        Args:
            poses: Dictionary mapping frame names to 4x4 transformation matrices
            start_frame_id: Starting frame ID
            fps: Frames per second
            
        Returns:
            List of dictionaries with kinematic metrics per frame
        """
        names = sorted(poses.keys())
        mats = [np.array(poses[n]) for n in names]
        speeds = []
        rots = []
        jerks = []
        dt = 1.0 / max(1, fps)

        for i in range(1, len(mats)):
            t0 = mats[i-1][:3, 3]
            t1 = mats[i][:3, 3]
            v = np.linalg.norm(t1 - t0) / dt
            speeds.append(float(v))

            R0 = mats[i-1][:3, :3]
            R1 = mats[i][:3, :3]
            Rrel = R1.dot(R0.T)
            angle = np.arccos(np.clip((np.trace(Rrel) - 1) / 2, -1.0, 1.0))
            rots.append(float(angle / dt))

            if i >= 2:
                a0 = np.linalg.norm(mats[i-1][:3, 3] - mats[i-2][:3, 3]) / (dt**2)
                a1 = np.linalg.norm(mats[i][:3, 3] - mats[i-1][:3, 3]) / (dt**2)
                jerks.append(float(abs(a1 - a0)))
            else:
                jerks.append(0.0)

        return [
            {"frame_id": start_frame_id + i, "speed": speeds[i-1], "rotation_mag": rots[i-1], "jerk": jerks[i-1]}
            for i in range(1, len(mats))
        ]

    def refine_and_analyze_poses(self, initial_poses: Dict, intrinsics: List[float], flows_dir: str, num_frames: int) -> Dict:
        """
        Takes COLMAP poses (initial_poses), applies temporal smoothing, and returns refined poses and kinematics.
        
        Args:
            initial_poses: Dictionary of initial poses from COLMAP
            intrinsics: Camera intrinsic parameters
            flows_dir: Directory containing flow files (unused but kept for compatibility)
            num_frames: Number of frames
            
        Returns:
            Dictionary with 'refined_poses' and 'kinematics' keys
        """
        if not initial_poses:
            print("Warning: No poses found")
            return {"refined_poses": {}, "kinematics": []}

        names = sorted(initial_poses.keys())
        mats = [np.array(initial_poses[n]) for n in names]

        smoothed = self._smooth_trajectory(mats, window=5)

        refined = {name: smoothed[i].tolist() for i, name in enumerate(names)}
        kinematics = self._calculate_kinematics(refined, start_frame_id=0, fps=self.config.target_fps)

        return {"refined_poses": refined, "kinematics": kinematics}
