"""
Main entry point for video preprocessing pipeline.
"""
import warnings
import sys
from pathlib import Path

_package_is_empty = '__package__' not in globals() or not __package__ or __package__ == ""
_is_direct_execution = (__name__ == "__main__") or (__name__ == "main" and _package_is_empty)

if _is_direct_execution:
    # When running directly, add parent directory to path and set up package context
    current_dir = Path(__file__).parent
    parent_dir = current_dir.parent
    if str(parent_dir) not in sys.path:
        sys.path.insert(0, str(parent_dir))
    # Set __package__ to enable relative imports in imported modules
    __package__ = "video_processing"

# Suppress warnings
warnings.filterwarnings("ignore")

# Try to import required libraries
try:
    import pycolmap
    from transformers import pipeline, AutoImageProcessor, Mask2FormerForUniversalSegmentation
except ImportError:
    print("Warning: Missing required libraries (pycolmap, transformers).")

# Use absolute imports when run directly, relative when run as module
if _is_direct_execution:
    from video_processing.config import PreprocessConfig, DATA_SOURCES
    from video_processing.frame_extraction import FrameExtractor, DataLoader, COLMAPProcessor
    from video_processing.flow_estimator import FlowEstimator
    from video_processing.pose_refiner import PoseRefiner
    from video_processing.depth_segmentation import DepthEstimator, Segmentor
    from video_processing.pipeline import PreprocessingPipeline
else:
    try:
        from .config import PreprocessConfig, DATA_SOURCES
        from .frame_extraction import FrameExtractor, DataLoader, COLMAPProcessor
        from .flow_estimator import FlowEstimator
        from .pose_refiner import PoseRefiner
        from .depth_segmentation import DepthEstimator, Segmentor
        from .pipeline import PreprocessingPipeline
    except ImportError as e:
        raise


def main():
    """Main execution function."""
    # Initialize configuration
    config = PreprocessConfig()
    
    # Ensure all input subdirectories exist
    print("Ensuring all input subdirectories exist...")
    main_input_dir = Path(config.input_videos_dir)
    for source, details in DATA_SOURCES.items():
        sub_dir = main_input_dir / details["input_folder"]
        sub_dir.mkdir(exist_ok=True)
        print(f"Created/Checked: {sub_dir}")
    
    print(f"Configuration loaded. Device: {config.device}. COLMAP is mandatory for all samples.")
    
    # Initialize all components
    print("\nInitializing components...")
    frame_extractor = FrameExtractor(config)
    data_loader = DataLoader(config)
    colmap_processor = COLMAPProcessor(config)
    pose_refiner = PoseRefiner(config)
    depth_estimator = DepthEstimator(config)
    flow_estimator = FlowEstimator(config)
    segmentor = Segmentor(config)
    
    print("Frame extractor, data loader, and COLMAP processor initialized with robust error handling.")
    
    # Create pipeline
    pipeline = PreprocessingPipeline(
        config, 
        frame_extractor, 
        data_loader, 
        colmap_processor, 
        pose_refiner, 
        depth_estimator, 
        flow_estimator, 
        segmentor
    )
    
    # Execute pipeline
    print("\n" + "="*60)
    print("Starting preprocessing pipeline execution")
    print("="*60)
    pipeline.process_all_datasets()
    print("\n Full Preprocessing Pipeline Execution Complete.")


if _is_direct_execution:
    main()
