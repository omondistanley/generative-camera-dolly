"""
Main preprocessing pipeline module.
Orchestrates all components to process video datasets.
"""
import random
import shutil
import json
from pathlib import Path
from tqdm import tqdm
from typing import Dict, List, Tuple, Any
import numpy as np

from .config import PreprocessConfig, DATA_SOURCES
from .frame_extraction import FrameExtractor, DataLoader, COLMAPProcessor, check_image_quality, prune_blurry_frames
from .flow_estimator import FlowEstimator
from .pose_refiner import PoseRefiner
from .depth_segmentation import DepthEstimator, Segmentor


class PreprocessingPipeline:
    """Main pipeline that orchestrates all preprocessing components."""
    
    def __init__(self, config, frame_extractor, data_loader, colmap_processor, pose_refiner, depth_estimator, flow_estimator, segmentor):
        """
        Initialize preprocessing pipeline with all components.
        
        Args:
            config: PreprocessConfig instance
            frame_extractor: FrameExtractor instance
            data_loader: DataLoader instance
            colmap_processor: COLMAPProcessor instance
            pose_refiner: PoseRefiner instance
            depth_estimator: DepthEstimator instance
            flow_estimator: FlowEstimator instance
            segmentor: Segmentor instance
        """
        self.config = config
        self.frame_extractor = frame_extractor
        self.data_loader = data_loader
        self.colmap_processor = colmap_processor
        self.pose_refiner = pose_refiner
        self.depth_estimator = depth_estimator
        self.flow_estimator = flow_estimator
        self.segmentor = segmentor

    def _make_unique_dir(self, base_dir: Path) -> Path:
        """
        Create a unique directory, appending a counter if the base directory exists.
        
        Args:
            base_dir: Base directory path
            
        Returns:
            Path to created unique directory
        """
        base_dir = Path(base_dir)
        if not base_dir.exists():
            base_dir.mkdir(parents=True, exist_ok=False)
            return base_dir
        counter = 1
        while True:
            candidate = base_dir.with_name(f"{base_dir.name}_{counter}")
            if not candidate.exists():
                candidate.mkdir(parents=True, exist_ok=False)
                return candidate
            counter += 1

    def process_scene(self, scene_path: Path, source_type: str):
        """
        Process a single scene (video or image directory).
        
        Args:
            scene_path: Path to video file or image directory
            source_type: Type of data source (e.g., "TANT", "animals")
        """
        scene_id = f"{source_type}_{scene_path.stem}"
        print(f"\n{'='*60}\nProcessing {source_type} Scene: {scene_id}\n{'='*60}")
        base_output = Path(self.config.output_dir) / scene_id
        video_output = self._make_unique_dir(base_output)
        rgb_dir = video_output / "rgb"
        camera_dir = video_output / "camera"
        flow_dir = video_output / "flow"
        num_frames = 0
        
        # Extract or load frames
        processor_type = DATA_SOURCES[source_type].get("processor", "video")
        if processor_type == "video":
            num_frames = self.frame_extractor.extract_frames(str(scene_path), str(rgb_dir))
        elif processor_type == "images":
            num_frames = self.data_loader.load_scene_images(str(scene_path), str(rgb_dir))
        else:
            raise ValueError(f"Unknown processor type: {processor_type}")
        
        # Drop the blurriest frames before COLMAP to avoid ill-conditioned BA
        removed = prune_blurry_frames(str(rgb_dir))
        if removed:
            num_frames = len(list(rgb_dir.glob("*.png")))

        if num_frames < 20:
            print(f"Skipping {scene_id} due to insufficient frames ({num_frames}).")
            shutil.rmtree(video_output)
            return
        
        # Check image quality before running COLMAP
        if not check_image_quality(str(rgb_dir)):
            print(f"Skipping {scene_id} due to poor image quality")
            shutil.rmtree(video_output)
            return
        
        # Run COLMAP with improved error handling
        camera_info = self.colmap_processor.run_colmap(str(rgb_dir), str(camera_dir))
        poses = camera_info.get("poses", {})
        cameras = camera_info.get("cameras", {})
        frame_camera_ids = camera_info.get("frame_camera_ids", {})
        initial_poses = poses

        # Keep a deterministic list of all extracted frames to align outputs
        all_frame_paths = sorted(rgb_dir.glob("*.png"))
        all_frame_names = [p.name for p in all_frame_paths]

        # Choose camera intrinsics: prefer id "1", otherwise first available
        camera_ids = sorted(cameras.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x))
        chosen_cam_id = "1" if "1" in cameras else (camera_ids[0] if camera_ids else None)
        colmap_intrinsics = cameras.get(chosen_cam_id, {}).get("params", [])
        
        if not initial_poses:
            print(f"COLMAP FAILED for {scene_id}. Skipping remaining steps.")
            shutil.rmtree(video_output)
            return
        
        # Persist camera intrinsics/extrinsics alongside COLMAP artifacts
        intrinsics_array = np.array(colmap_intrinsics, dtype=np.float32)
        np.save(camera_dir / "intrinsics.npy", intrinsics_array)

        def _to_4x4(mat):
            arr = np.array(mat, dtype=np.float32)
            if arr.shape == (4, 4):
                return arr
            if arr.shape == (3, 4):
                out = np.eye(4, dtype=np.float32)
                out[:3, :4] = arr
                return out
            raise ValueError(f"Unexpected pose shape: {arr.shape}")

        # Normalize all COLMAP poses to 4x4 and create lookup
        pose_lookup = {name: _to_4x4(mat) for name, mat in poses.items()}

        # Fill missing poses so every extracted frame has intrinsics/extrinsics saved
        filled_poses = []
        filled_cam_ids = []
        missing = []

        for idx, frame_name in enumerate(all_frame_names):
            if frame_name in pose_lookup:
                pose_mat = pose_lookup[frame_name]
                cam_id = frame_camera_ids.get(frame_name, chosen_cam_id)
            else:
                missing.append(frame_name)
                # Choose nearest available pose (prefer previous, else next, else identity)
                prev_pose = next((pose_lookup[all_frame_names[j]] for j in range(idx - 1, -1, -1) if all_frame_names[j] in pose_lookup), None)
                next_pose = next((pose_lookup[all_frame_names[j]] for j in range(idx + 1, len(all_frame_names)) if all_frame_names[j] in pose_lookup), None)
                pose_mat = prev_pose if prev_pose is not None else (next_pose if next_pose is not None else np.eye(4, dtype=np.float32))
                cam_id = chosen_cam_id

            filled_poses.append(np.array(pose_mat, dtype=np.float32))
            filled_cam_ids.append(str(cam_id) if cam_id is not None else "")

        if missing:
            print(f"  Warning: COLMAP skipped {len(missing)} frame(s). Filled with nearest pose for: {', '.join(missing[:5])}{' ...' if len(missing) > 5 else ''}")

        # Use filled data to ensure one file per frame
        frame_names = all_frame_names
        extrinsics = np.stack(filled_poses)
        np.save(camera_dir / "extrinsics.npy", extrinsics)
        (camera_dir / "frame_names.txt").write_text("\n".join(frame_names))
        # Override initial_poses so downstream refinement sees one pose per frame
        initial_poses = {name: pose for name, pose in zip(frame_names, filled_poses)}

        # Persist per-frame camera ids (aligned with frame_names order)
        (camera_dir / "frame_camera_ids.txt").write_text("\n".join(map(str, filled_cam_ids)))
        
        # Write per-frame extrinsics to individual files to mirror depth/flow layout
        for name, pose in zip(frame_names, extrinsics):
            stem = Path(name).stem
            np.save(camera_dir / f"{stem}_extrinsic.npy", pose)

        # Write per-frame intrinsics; use per-frame camera id if available, else fallback
        for name, cam_id in zip(frame_names, filled_cam_ids):
            stem = Path(name).stem
            cam_params = cameras.get(str(cam_id), {}).get("params", colmap_intrinsics)
            np.save(camera_dir / f"{stem}_intrinsic.npy", np.array(cam_params, dtype=np.float32))
        
        # Continue with rest of pipeline
        flows_forward, _ = self.flow_estimator.compute_flow(str(rgb_dir), str(flow_dir))
        refined_data = self.pose_refiner.refine_and_analyze_poses(
            initial_poses, colmap_intrinsics, str(flow_dir), num_frames
        )
        self.depth_estimator.estimate_depth(str(rgb_dir), str(video_output / "depth"))
        self.segmentor.segment_frames(str(rgb_dir), str(flow_dir), str(video_output / "segmentation"))
        
        metadata = {
            "video_id": scene_id, 
            "source": source_type, 
            "num_frames": num_frames, 
            "pose_refinement": refined_data, 
            "processing_complete": True
        }
        with open(video_output / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\n Completed processing {scene_id}.")

    def process_all_datasets(self):
        """Process all datasets according to DATA_SOURCES configuration."""
        input_base = Path(self.config.input_videos_dir)
        for source_type, details in DATA_SOURCES.items():
            input_folder = input_base / details["input_folder"]
            processor_type = details.get("processor", "video")
            if processor_type == "video":
                all_paths = sorted(list(input_folder.glob("*.mp4")) + list(input_folder.glob("*.avi")))
            else:
                all_paths = sorted([p for p in input_folder.iterdir() if p.is_dir()])
            if not all_paths:
                print(f"Warning: No raw files/folders found for {source_type} in {input_folder}. Skipping.")
                continue
            num_to_sample = min(len(all_paths), self.config.SAMPLE_SIZE_PER_DATASET)
            selected_scenes = random.sample(all_paths, num_to_sample)
            print(f"\n--- Starting {source_type}: Sampling {num_to_sample} sequences. ---")
            for scene_path in selected_scenes:
                self.process_scene(scene_path, source_type)
