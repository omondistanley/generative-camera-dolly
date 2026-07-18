# Video Processing Pipeline

A comprehensive preprocessing pipeline for video data that extracts frames, estimates camera poses, computes optical flow, depth maps, and semantic segmentation.

## Overview

This pipeline processes video datasets through the following stages:

1. **Frame Extraction**: Extracts frames from videos or loads existing image sequences
2. **COLMAP Processing**: Estimates camera poses and intrinsics using structure-from-motion
3. **Optical Flow Estimation**: Computes forward and backward optical flow between frames
4. **Pose Refinement**: Refines camera poses using optical flow constraints
5. **Depth Estimation**: Generates monocular depth maps using MiDaS
6. **Semantic Segmentation**: Performs semantic segmentation using Mask2Former/DeepLabV3

## Requirements

### System Dependencies

- **COLMAP**: Required for camera pose estimation. The pipeline expects COLMAP at `/home/stanleyomondi/miniconda3/bin/colmap` by default (configurable in `config.py`)
- **CUDA-capable GPU**: Recommended for faster processing (depth estimation, segmentation, flow estimation)

### Python Dependencies

Install all required packages:

```bash
pip install -r requirements.txt
```

Key dependencies include:
- `pycolmap` - COLMAP Python bindings
- `transformers` - For segmentation models
- `torch`, `torchvision` - Deep learning frameworks
- `opencv-python` - Image processing
- `fiftyone` - Dataset management
- `numpy`, `pandas` - Data processing

## Directory Structure

```
video_processing/
├── __init__.py          # Package initialization
├── main.py              # Main entry point
├── pipeline.py          # Pipeline orchestration
├── config.py            # Configuration settings
├── frame_extraction.py  # Frame extraction and COLMAP
├── flow_estimator.py    # Optical flow computation
├── pose_refiner.py      # Pose refinement
├── depth_segmentation.py # Depth and segmentation
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Configuration

Edit `config.py` to customize:

- `input_videos_dir`: Directory containing input videos/images (default: `"input_videos"`)
- `output_dir`: Output directory for processed data (default: `"processed_videos"`)
- `target_fps`: Target frames per second for extraction (default: `24`)
- `target_size`: Target frame resolution (default: `(512, 512)`)
- `max_frames_per_video`: Maximum frames to extract per video (default: `150`)
- `SAMPLE_SIZE_PER_DATASET`: Number of videos to sample per dataset (default: `30`)
- `colmap_executable`: Path to COLMAP executable
- `depth_model`: HuggingFace model for depth estimation
- `device`: Processing device (`"cuda"` or `"cpu"`)

### Data Sources

The pipeline supports multiple data sources configured in `config.py`:

```python
DATA_SOURCES = {
    "animals": {"input_folder": "animals", "processor": "images"},
    "TANT": {"input_folder": "tanksandtemples_videos", "processor": "video"}
}
```

- **"animals"**: Processes image directories (not video files)
- **"TANT"**: Processes video files (`.mp4`, `.avi`)

## Usage

### Running the Complete Pipeline

**From within the video_processing directory** (simplest):

```bash
cd video_processing
python3 main.py
```

or

```bash
python main.py
```

**From the parent directory** (alternative):

```bash
cd /root/workspace/DATA-Persistent/nrgteam-data
python -m video_processing.main
```

### Input Data Organization

Place your input data in the following structure:

```
input_videos/
├── animals/                    # For image-based datasets
│   └── scene_name/
│       ├── image001.jpg
│       ├── image002.jpg
│       └── ...
└── tanksandtemples_videos/     # For video datasets
    ├── video1.mp4
    ├── video2.mp4
    └── ...
```

### Output Structure

The pipeline creates the following output structure for each processed scene:

```
processed_videos/
└── {source_type}_{scene_name}/
    ├── rgb/                    # Extracted frames
    │   ├── frame_0000.png
    │   ├── frame_0001.png
    │   └── ...
    ├── camera/                 # COLMAP outputs
    │   ├── cameras.bin
    │   ├── images.bin
    │   └── points3D.bin
    ├── flow/                   # Optical flow (forward)
    │   ├── flow_0000_0001.npy
    │   └── ...
    ├── depth/                  # Depth maps
    │   ├── depth_0000.npy
    │   └── ...
    ├── segmentation/          # Segmentation masks
    │   ├── seg_0000.png
    │   └── ...
    └── metadata.json           # Processing metadata
```

## Pipeline Stages

### 1. Frame Extraction
- Extracts frames from videos at target FPS
- Resizes frames to target resolution
- For image-based sources, loads and validates existing images

### 2. COLMAP Processing
- Runs structure-from-motion to estimate camera poses
- Extracts camera intrinsics and extrinsics
- Saves them as `.npy` and `.bin` files
- **Critical**: COLMAP must succeed for the pipeline to continue

### 3. Optical Flow
- Computes forward optical flow between consecutive frames
- Uses RAFT or similar flow estimation methods
- Saves flow fields as `.npy` files

### 4. Pose Refinement
- Refines COLMAP poses using optical flow constraints
- Analyzes camera motion kinematics
- Generates refined pose data

### 5. Depth Estimation
- Estimates monocular depth using MiDaS model
- Falls back to proxy depth if MiDaS unavailable
- Saves depth maps as `.npy` arrays

### 6. Semantic Segmentation
- Performs semantic segmentation using Mask2Former
- Generates segmentation masks for each frame
- Saves masks as PNG images

## Error Handling

The pipeline includes robust error handling:

- **Insufficient frames**: Scenes with < 20 frames are skipped
- **Poor image quality**: Scenes failing quality checks are skipped
- **COLMAP failures**: Scenes where COLMAP fails are skipped (COLMAP is mandatory)
- **Unique directories**: If output directory exists, creates numbered variants

## Performance Notes

- **Threading**: The pipeline sets thread limits to prevent crashes with pycolmap
- **GPU Usage**: CUDA is used when available for depth estimation, segmentation, and flow
- **Sampling**: By default, samples 30 videos per dataset type (configurable)
- **Memory**: Large videos may require significant RAM/VRAM

## Troubleshooting

### COLMAP Not Found
- Update `colmap_executable` path in `config.py`
- Ensure COLMAP is installed and accessible

### Import Errors
- Make sure you're running from the correct directory
- Install all dependencies: `pip install -r requirements.txt`
- Check that the package structure is intact

### CUDA Out of Memory
- Reduce `max_frames_per_video` in config
- Process fewer videos at a time
- Use CPU mode (set `device = "cpu"` in config)

### pycolmap Crashes
- The pipeline sets thread limits to prevent this
- If crashes persist, ensure single-threaded execution
- Check COLMAP installation

## Example Workflow

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Organize input data
mkdir -p input_videos/tanksandtemples_videos
# Copy your videos to input_videos/tanksandtemples_videos/

# 3. Run the pipeline
cd /root/workspace/DATA-Persistent/nrgteam-data
python -m video_processing.main

# 4. Check outputs
ls processed_videos/
```


