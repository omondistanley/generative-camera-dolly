"""
Frame extraction and COLMAP processing module.
Handles video frame extraction, image loading, and COLMAP-based camera pose estimation.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"  # Single thread to prevent double-free crash
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import cv2
import shutil
from pathlib import Path
from tqdm import tqdm
from typing import Dict
import warnings
import json
import time

try:
    import pycolmap
    PYCOLMAP_AVAILABLE = True
except ImportError:
    pycolmap = None
    PYCOLMAP_AVAILABLE = False
    print("Warning: pycolmap not available. COLMAP processing will fail.")

from .config import PreprocessConfig


class FrameExtractor:
    """Extract frames from video files"""
    
    def __init__(self, config: PreprocessConfig):
        self.config = config
    
    def extract_frames(self, video_path: str, output_dir: str) -> int:
        """
        Extract frames from video at target FPS with increased overlap.
        
        Args:
            video_path: Path to input video file
            output_dir: Directory to save extracted frames
            
        Returns:
            Number of frames extracted
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Cannot open video {video_path}")
            return 0
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"  Video info: {fps:.1f} FPS, {total_frames} total frames")
        
        # Reduce frame_interval for more overlap (2.0x overlap for better COLMAP matching)
        frame_interval = max(1, int(fps / (self.config.target_fps * 2.0)))
        print(f"  Frame interval: {frame_interval} (extracting every {frame_interval}th frame for 2.0x overlap)")
        
        frame_count = 0
        saved_count = 0
        
        with tqdm(desc=f"Extracting frames", total=min(self.config.max_frames_per_video, total_frames // frame_interval)) as pbar:
            while saved_count < self.config.max_frames_per_video:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_count % frame_interval == 0:
                    resized = cv2.resize(frame, self.config.target_size)
                    cv2.imwrite(str(output_dir / f"frame_{saved_count:06d}.png"), resized)
                    saved_count += 1
                    pbar.update(1)
                
                frame_count += 1
        
        cap.release()
        print(f"Extracted {saved_count} frames from {Path(video_path).name}")
        return saved_count


class DataLoader:
    """Load images from directories"""
    
    def __init__(self, config: PreprocessConfig):
        self.config = config
    
    def load_scene_images(self, scene_dir: str, output_dir: str) -> int:
        """
        Copy and resize images from scene directory.
        
        Args:
            scene_dir: Directory containing input images
            output_dir: Directory to save processed images
            
        Returns:
            Number of images loaded
        """
        scene_path = Path(scene_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        image_files = sorted(
            list(scene_path.glob("*.png")) + 
            list(scene_path.glob("*.jpg")) + 
            list(scene_path.glob("*.jpeg"))
        )
        
        count = 0
        for img_file in tqdm(image_files[:self.config.max_frames_per_video], desc="Loading images"):
            img = cv2.imread(str(img_file))
            if img is not None:
                resized = cv2.resize(img, self.config.target_size)
                cv2.imwrite(str(output_path / f"frame_{count:06d}.png"), resized)
                count += 1
        
        print(f"Loaded {count} images from {scene_path.name}")
        return count


def check_image_quality(images_dir: str) -> bool:
    """
    Check if images are suitable for COLMAP (more lenient criteria).
    
    Args:
        images_dir: Directory containing images to check
        
    Returns:
        True if images pass quality check, False otherwise
    """
    images = list(Path(images_dir).glob("*.png"))
    
    if len(images) < 5:
        print(f"Too few images: {len(images)}")
        return False
    
    # Sample up to 10 images for quality assessment
    sample_size = min(10, len(images))
    sample_images = images[::max(1, len(images) // sample_size)]
    
    low_texture_count = 0
    mean_std_values = []
    
    print(f"  Sampling {len(sample_images)} images for quality check...")
    
    for img_path in sample_images:
        try:
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f" Cannot read {img_path.name}")
                continue
            
            std_dev = img.std()
            mean_std_values.append(std_dev)
            
            # Lower threshold - some real videos have naturally low texture
            if std_dev < 5:  # Very low variance - almost uniform
                low_texture_count += 1
                print(f"  Very low texture in {img_path.name} (std={std_dev:.1f})")
            elif std_dev < 15:
                print(f"  low-medium texture in {img_path.name} (std={std_dev:.1f})")
            else:
                print(f"   Good texture in {img_path.name} (std={std_dev:.1f})")
        except Exception as e:
            print(f"    Error processing {img_path.name}: {e}")
            continue
    
    # Compute statistics
    if not mean_std_values:
        print("Could not assess any images")
        return False
    
    avg_std = np.mean(mean_std_values)
    print(f"  Average texture std: {avg_std:.2f}")
    
    # More lenient criteria - allow up to 50% low texture images
    low_texture_ratio = low_texture_count / len(sample_images)
    if low_texture_ratio > 0.5:
        print(f"Too many very-low-texture images ({low_texture_ratio*100:.0f}%)")
        return False
    
    # Also check if average is too low (indicates mostly uniform images)
    if avg_std < 3:
        print(f"Overall texture too low (avg std={avg_std:.2f})")
        return False
    
    print(f"Image quality check PASSED ({len(images)} images, avg texture std={avg_std:.2f})")
    return True


def prune_blurry_frames(images_dir: str, min_laplacian_var: float = 60.0, max_drop_ratio: float = 0.25) -> int:
    """
    Remove the blurriest frames to improve COLMAP stability.

    Args:
        images_dir: Directory containing frames (png)
        min_laplacian_var: Minimum Laplacian variance to keep a frame
        max_drop_ratio: Max fraction of frames allowed to drop

    Returns:
        Number of frames removed
    """
    image_paths = sorted(Path(images_dir).glob("*.png"))
    if len(image_paths) < 2:
        return 0

    scores = []
    for path in image_paths:
        try:
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            blur_score = cv2.Laplacian(img, cv2.CV_64F).var()
            scores.append((blur_score, path))
        except Exception:
            continue

    if not scores:
        return 0

    # Identify worst frames
    scores.sort(key=lambda x: x[0])
    max_drop = int(len(scores) * max_drop_ratio)
    to_remove = [p for s, p in scores if s < min_laplacian_var][:max_drop]

    for p in to_remove:
        try:
            p.unlink()
        except FileNotFoundError:
            pass

    if to_remove:
        kept = len(scores) - len(to_remove)
        print(f"  Pruned {len(to_remove)} blurry frame(s); kept {kept} frames (threshold var<{min_laplacian_var})")

    return len(to_remove)


class COLMAPProcessor:
    """Run COLMAP for camera pose estimation with robust error handling"""
    
    def __init__(self, config: PreprocessConfig):
        self.config = config
    
    def run_colmap(self, images_dir: str, output_dir: str) -> Dict:
        """
        Run COLMAP SfM pipeline with detailed diagnostics.
        
        Args:
            images_dir: Directory containing input images
            output_dir: Directory to save COLMAP output
            
        Returns:
            Dictionary with 'poses' and 'cameras' keys
        """
        # Check if pycolmap is available
        if not PYCOLMAP_AVAILABLE or pycolmap is None:
            print("  ERROR: pycolmap is not installed. Cannot run COLMAP processing.")
            print("  Please install pycolmap: pip install pycolmap")
            return {"poses": {}, "cameras": {}}
        
        # Thread limits already set at module import time (OMP_NUM_THREADS=1)
        # This prevents the double-free crash in FAISS IndexFlatL2 destructor
        # The crash is a known bug in pycolmap/FAISS when using multiple threads
        import os
        original_omp = os.environ.get("OMP_NUM_THREADS")
        original_mkl = os.environ.get("MKL_NUM_THREADS")
        # Ensure single-threaded mode is still active (should already be set at import)
        if os.environ.get("OMP_NUM_THREADS") != "1":
            os.environ["OMP_NUM_THREADS"] = "1"
        if os.environ.get("MKL_NUM_THREADS") != "1":
            os.environ["MKL_NUM_THREADS"] = "1"
        
        images_path = Path(images_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        database_path = output_path / "database.db"
        sparse_root = output_path / "sparse"
        sparse_root.mkdir(parents=True, exist_ok=True)
        sparse_path = sparse_root / "0"
        sparse_path.mkdir(parents=True, exist_ok=True)
        
        print(f"Running COLMAP on frames in {images_path}...")
        
        # Count images
        image_files = list(images_path.glob("*.png")) + list(images_path.glob("*.jpg"))
        num_images = len(image_files)
        print(f"  Found {num_images} images")
        
        if num_images < 3:
            print(f"  ERROR: Need at least 3 images, found {num_images}")
            # Restore environment
            if original_omp is not None:
                os.environ["OMP_NUM_THREADS"] = original_omp
            elif "OMP_NUM_THREADS" in os.environ:
                del os.environ["OMP_NUM_THREADS"]
            return {"poses": {}, "cameras": {}}
        
        try:
            # Feature extraction
            print("  Starting Feature Extraction...")
            pycolmap.extract_features(
                str(database_path),  # Convert to string explicitly
                str(images_path)
            )
            
            # Feature matching - use more lenient parameters
            print("  Starting Feature Matching...")
            
            # Try sequential matching with larger overlap first
            try:
                # Try new API format first (with options objects)
                try:
                    matching_options = pycolmap.FeatureMatchingOptions()
                    pairing_options = pycolmap.SequentialPairingOptions()
                    pairing_options.overlap = 20
                    pairing_options.loop_detection = False  # disable loop detection when vocab tree is absent
                    # #region agent log
                    try:
                        with open(LOG_PATH, "a") as f:
                            f.write(json.dumps({
                                "sessionId": "debug-session",
                                "runId": "post-fix",
                                "hypothesisId": "H3",
                                "location": "frame_extraction.py:match_sequential",
                                "message": "Sequential matching attempt",
                                "data": {
                                    "overlap": pairing_options.overlap,
                                    "loop_detection": pairing_options.loop_detection,
                                    "vocab_tree_path": pairing_options.vocab_tree_path
                                },
                                "timestamp": int(time.time() * 1000)
                            }) + "\n")
                    except Exception:
                        pass
                    # #endregion
                    pycolmap.match_sequential(
                        str(database_path),  # Convert to string
                        matching_options=matching_options,
                        pairing_options=pairing_options
                    )
                except (TypeError, AttributeError) as api_error:
                    # Fallback: try old API format if new one doesn't work
                    # Old API - but this will likely fail based on error message, so we'll fall through to exhaustive
                    raise api_error
            except Exception as e:
                print(f"    Sequential matching failed: {e}")
                print("    Trying exhaustive matching (slower but more robust)...")
                # #region agent log
                try:
                    with open(LOG_PATH, "a") as f:
                        f.write(json.dumps({
                            "sessionId": "debug-session",
                            "runId": "post-fix",
                            "hypothesisId": "H3",
                            "location": "frame_extraction.py:match_fallback",
                            "message": "Sequential failed, using exhaustive",
                            "data": {"error": str(e)},
                            "timestamp": int(time.time() * 1000)
                        }) + "\n")
                except Exception:
                    pass
                # #endregion
                # Thread limits already set at module import, but verify they're still active
                import os
                if os.environ.get("OMP_NUM_THREADS") != "1":
                    print(f"    WARNING: OMP_NUM_THREADS is {os.environ.get('OMP_NUM_THREADS')}, resetting to 1")
                    os.environ["OMP_NUM_THREADS"] = "1"
                
                print(f"    Using single-threaded matching (OMP_NUM_THREADS=1) to prevent double-free crash")
                print(f"    This is slower but necessary due to a known pycolmap/FAISS bug with multi-threading")
                
                # Try with options first to explicitly set single thread
                try:
                    matching_options = pycolmap.FeatureMatchingOptions()
                    if hasattr(matching_options, 'num_threads'):
                        matching_options.num_threads = 1  # Force single thread
                    pycolmap.match_exhaustive(str(database_path), matching_options=matching_options)
                except (TypeError, AttributeError):
                    # Fallback: call without options if API doesn't support it
                    # OMP_NUM_THREADS=1 should still be enforced
                    print(f"    API doesn't support num_threads option, using OMP_NUM_THREADS=1")
                    pycolmap.match_exhaustive(str(database_path))
            
            # Incremental mapping
            print("  Starting Incremental SfM Reconstruction...")
            pipeline_opts = None
            mapper_opts = None
            try:
                pipeline_opts = pycolmap.IncrementalPipelineOptions()
                mapper_opts = getattr(pipeline_opts, "mapper", None)
            except Exception:
                pipeline_opts = None
                mapper_opts = None
            
            if mapper_opts:
                # Prefer more stable BA: lock intrinsics, tighten reprojection filters, require stronger geometry
                if hasattr(mapper_opts, "ba_refine_focal_length"):
                    mapper_opts.ba_refine_focal_length = False
                if hasattr(mapper_opts, "ba_refine_principal_point"):
                    mapper_opts.ba_refine_principal_point = False
                if hasattr(mapper_opts, "ba_refine_extra_params"):
                    mapper_opts.ba_refine_extra_params = False
                if hasattr(mapper_opts, "ba_local_max_num_iterations"):
                    mapper_opts.ba_local_max_num_iterations = 50
                if hasattr(mapper_opts, "ba_global_max_num_iterations"):
                    mapper_opts.ba_global_max_num_iterations = 80
                if hasattr(mapper_opts, "ba_local_use_pba"):
                    mapper_opts.ba_local_use_pba = False
                if hasattr(mapper_opts, "ba_global_use_pba"):
                    mapper_opts.ba_global_use_pba = False
                if hasattr(mapper_opts, "filter_max_reproj_error"):
                    mapper_opts.filter_max_reproj_error = 3.0
                if hasattr(mapper_opts, "min_track_length"):
                    mapper_opts.min_track_length = max(3, mapper_opts.min_track_length)
                if hasattr(mapper_opts, "ba_global_max_num_consecutive_failures"):
                    mapper_opts.ba_global_max_num_consecutive_failures = 5
                if hasattr(mapper_opts, "min_triangulation_angle"):
                    mapper_opts.min_triangulation_angle = 2.5
                elif hasattr(mapper_opts, "min_tri_angle"):
                    mapper_opts.min_tri_angle = 2.5
                if hasattr(mapper_opts, "abs_pose_min_num_inliers"):
                    mapper_opts.abs_pose_min_num_inliers = max(15, mapper_opts.abs_pose_min_num_inliers)
                if hasattr(mapper_opts, "init_min_num_inliers"):
                    mapper_opts.init_min_num_inliers = max(15, mapper_opts.init_min_num_inliers)
                if hasattr(mapper_opts, "min_num_matches"):
                    mapper_opts.min_num_matches = max(15, mapper_opts.min_num_matches)
                # #region agent log
                try:
                    with open(LOG_PATH, "a") as f:
                        f.write(json.dumps({
                            "sessionId": "debug-session",
                            "runId": "post-fix",
                            "hypothesisId": "H1",
                            "location": "frame_extraction.py:mapper_options",
                            "message": "Mapper options applied",
                            "data": {
                                "ba_refine_focal_length": getattr(mapper_opts, "ba_refine_focal_length", None),
                                "ba_refine_principal_point": getattr(mapper_opts, "ba_refine_principal_point", None),
                                "ba_refine_extra_params": getattr(mapper_opts, "ba_refine_extra_params", None),
                                "ba_local_max_num_iterations": getattr(mapper_opts, "ba_local_max_num_iterations", None),
                                "ba_global_max_num_iterations": getattr(mapper_opts, "ba_global_max_num_iterations", None),
                                "filter_max_reproj_error": getattr(mapper_opts, "filter_max_reproj_error", None),
                                "min_track_length": getattr(mapper_opts, "min_track_length", None),
                                "ba_global_max_num_consecutive_failures": getattr(mapper_opts, "ba_global_max_num_consecutive_failures", None),
                                "min_triangulation_angle": getattr(mapper_opts, "min_triangulation_angle", getattr(mapper_opts, "min_tri_angle", None)),
                                "abs_pose_min_num_inliers": getattr(mapper_opts, "abs_pose_min_num_inliers", None),
                                "init_min_num_inliers": getattr(mapper_opts, "init_min_num_inliers", None),
                                "min_num_matches": getattr(mapper_opts, "min_num_matches", None)
                            },
                            "timestamp": int(time.time() * 1000)
                        }) + "\n")
                except Exception:
                    pass
                # #endregion
            
            if pipeline_opts:
                maps = pycolmap.incremental_mapping(
                    database_path, 
                    images_path, 
                    sparse_root,
                    options=pipeline_opts
                )
            else:
                maps = pycolmap.incremental_mapping(
                    database_path, 
                    images_path, 
                    sparse_root
                )
            # #region agent log
            try:
                with open(LOG_PATH, "a") as f:
                    f.write(json.dumps({
                        "sessionId": "debug-session",
                        "runId": "post-fix",
                        "hypothesisId": "H1",
                        "location": "frame_extraction.py:incremental_mapping",
                        "message": "Incremental mapping result",
                        "data": {
                            "maps_count": len(maps) if (maps is not None and hasattr(maps, "__len__")) else (1 if maps is not None else 0)
                        },
                        "timestamp": int(time.time() * 1000)
                    }) + "\n")
            except Exception:
                pass
            # #endregion
            
            if not maps:
                print("  ERROR: COLMAP reconstruction failed - no maps generated")
                print("  Possible issues:")
                print("    - Not enough visual features in images")
                print("    - Insufficient overlap between frames")
                print("    - Too much motion blur or low texture")
                return {"poses": {}, "cameras": {}}
            
            # Load reconstruction from disk (choose highest-index sparse/<id>)
            recon_dirs = [
                d for d in sparse_root.iterdir()
                if d.is_dir() and d.name.isdigit()
            ]
            if recon_dirs:
                chosen_recon = max(recon_dirs, key=lambda d: int(d.name))
            else:
                chosen_recon = sparse_path
            print(f"  Loading reconstruction from: {chosen_recon}")
            reconstruction = pycolmap.Reconstruction(chosen_recon)
            
            # Extract camera intrinsics
            print("  --- Extracting Camera Intrinsics ---")
            cameras = {}
            for camera_id, camera in reconstruction.cameras.items():
                try:
                    # Try different attribute access methods
                    model = None
                    params = None
                    
                    # Method 1: Try model.name
                    if hasattr(camera, 'model'):
                        if hasattr(camera.model, 'name'):
                            model = camera.model.name
                        elif hasattr(camera.model, 'value'):
                            model = camera.model.value
                        else:
                            model = str(camera.model)
                    
                    # Method 2: Try params property
                    if hasattr(camera, 'params'):
                        params = camera.params.tolist() if hasattr(camera.params, 'tolist') else list(camera.params)
                    
                    cameras[str(camera_id)] = {
                        "model": model,
                        "width": camera.width,
                        "height": camera.height,
                        "params": params
                    }
                except Exception as e:
                    print(f"    Warning: Could not extract camera {camera_id}: {e}")
                    continue
            
            print(f"  Extracted {len(cameras)} camera(s)")
            
            # Extract camera poses
            print("  --- Extracting Camera Poses ---")
            poses = {}
            frame_camera_ids = {}
            extraction_stats = {}
            
            # Get first image to test methods
            first_image = next(iter(reconstruction.images.values()))
            
            # Try different extraction methods
            test_methods = {}
            
            # Method 1: cam_from_world (callable -> matrix)
            try:
                if hasattr(first_image, 'cam_from_world'):
                    if callable(first_image.cam_from_world):
                        test_pose = first_image.cam_from_world()
                        if hasattr(test_pose, 'matrix'):
                            pose_matrix = np.array(test_pose.matrix())
                        else:
                            pose_matrix = np.array(test_pose)
                        
                        # Ensure 4x4 matrix
                        if pose_matrix.shape != (4, 4):
                            pose_matrix_4x4 = np.eye(4)
                            pose_matrix_4x4[:pose_matrix.shape[0], :pose_matrix.shape[1]] = pose_matrix
                            pose_matrix = pose_matrix_4x4
                        
                        test_methods['method_1_cam_from_world'] = pose_matrix
                        print(f"  METHOD 1 SUCCESS: cam_from_world")
            except Exception as e:
                print(f" METHOD 1 FAILED: {e}")
            
            # Method 2: projection_matrix
            try:
                if hasattr(first_image, 'projection_matrix'):
                    proj = first_image.projection_matrix()
                    pose_matrix = np.eye(4)
                    pose_matrix[:3, :] = proj
                    test_methods['method_2_projection'] = pose_matrix
                    print(f" METHOD 2 SUCCESS: projection_matrix")
            except Exception as e:
                print(f" METHOD 2 FAILED: {e}")
            
            # Method 3: Rotation + translation
            try:
                if hasattr(first_image, 'rotmat') and hasattr(first_image, 'tvec'):
                    pose_matrix = np.eye(4)
                    pose_matrix[:3, :3] = first_image.rotmat()
                    pose_matrix[:3, 3] = first_image.tvec
                    test_methods['method_3_rotmat_tvec'] = pose_matrix
                    print(f"  METHOD 3 SUCCESS: rotmat + tvec")
            except Exception as e:
                print(f"  METHOD 3 FAILED: {e}")
            
            # Select best method
            if not test_methods:
                print("  ERROR: No valid pose extraction method found!")
                return {"poses": {}, "cameras": cameras}
            
            # Use the first successful method
            selected_method = list(test_methods.keys())[0]
            print(f"  Using extraction method: {selected_method}")
            
            # Extract all poses using selected method
            for image_id, image in reconstruction.images.items():
                try:
                    if 'method_1' in selected_method:
                        cam_from_world = image.cam_from_world()
                        if hasattr(cam_from_world, 'matrix'):
                            pose_matrix = np.array(cam_from_world.matrix())
                        else:
                            pose_matrix = np.array(cam_from_world)
                        
                        if pose_matrix.shape != (4, 4):
                            pose_matrix_4x4 = np.eye(4)
                            pose_matrix_4x4[:pose_matrix.shape[0], :pose_matrix.shape[1]] = pose_matrix
                            pose_matrix = pose_matrix_4x4
                    
                    elif 'method_2' in selected_method:
                        proj = image.projection_matrix()
                        pose_matrix = np.eye(4)
                        pose_matrix[:3, :] = proj
                    
                    elif 'method_3' in selected_method:
                        pose_matrix = np.eye(4)
                        pose_matrix[:3, :3] = image.rotmat()
                        pose_matrix[:3, 3] = image.tvec
                    
                    poses[image.name] = pose_matrix.tolist()
                    frame_camera_ids[image.name] = str(image.camera_id) if hasattr(image, "camera_id") else None
                    extraction_stats[selected_method] = extraction_stats.get(selected_method, 0) + 1
                    
                except Exception as e:
                    print(f"    Warning: Failed to extract pose for {image.name}: {e}")
                    continue
            
            # Print reconstruction statistics
            num_points3D = len(reconstruction.points3D)
            print(f"  Successfully parsed {len(poses)}/{len(reconstruction.images)} camera poses ({len(poses)/len(reconstruction.images)*100:.1f}%)")
            print(f"  Reconstructed {num_points3D} 3D points")
            
            if len(poses) < num_images * 0.3:  # Less than 30% success rate
                print(f"  WARNING: Only {len(poses)}/{num_images} poses reconstructed")
                print("  This may indicate:")
                print("    - Rapid camera motion between frames")
                print("    - Low-texture scenes")
                print("    - Insufficient overlap")
            
            return {"poses": poses, "cameras": cameras, "frame_camera_ids": frame_camera_ids}
            
        except Exception as e:
            print(f"  COLMAP CRITICAL ERROR: {e}")
            import traceback
            traceback.print_exc()
            return {"poses": {}, "cameras": {}}
        finally:
            # Restore original environment variables
            import os
            if original_omp is not None:
                os.environ["OMP_NUM_THREADS"] = original_omp
            elif "OMP_NUM_THREADS" in os.environ and original_omp is None:
                # Only delete if we set it and it wasn't set before
                if os.environ.get("OMP_NUM_THREADS") == "1":
                    pass  # Keep it as 1 since config.py also sets it
            if original_mkl is not None:
                os.environ["MKL_NUM_THREADS"] = original_mkl
            elif "MKL_NUM_THREADS" in os.environ and original_mkl is None:
                if os.environ.get("MKL_NUM_THREADS") == "1":
                    # Keep it as 1 since config.py also sets it
                    pass
