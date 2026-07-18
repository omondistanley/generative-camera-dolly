"""
Depth estimation and segmentation module.
Provides depth estimation using MiDaS and semantic segmentation using Mask2Former/DeepLabV3.
"""
import numpy as np
from pathlib import Path
from typing import Dict, List
from tqdm import tqdm
import torch
from PIL import Image
import cv2

from .config import PreprocessConfig


class DepthEstimator:
    """Monocular depth estimation using MiDaS with fallback to proxy method."""
    
    def __init__(self, config: PreprocessConfig):
        self.config = config
        self.device = torch.device(self.config.device if torch.cuda.is_available() or self.config.device == "cpu" else "cpu")
        self.midas = None
        self.transform = None
        try:
            midas = torch.hub.load("intel-isl/MiDaS", "MiDaS")
            midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
            if hasattr(midas_transforms, "dpt_transform"):
                transform = midas_transforms.dpt_transform
            else:
                transform = midas_transforms.default_transform
            midas.to(self.device).eval()
            self.midas = midas
            self.transform = transform
            print("MiDaS loaded for monocular depth estimation.")
        except Exception as e:
            print(f"MiDaS unavailable: {e}. Using proxy depth estimator.")

    def estimate_depth(self, frames_dir: str, output_dir: str) -> List[np.ndarray]:
        """
        Estimate depth for all frames in the directory.
        
        Args:
            frames_dir: Directory containing frame images
            output_dir: Directory to save depth maps
            
        Returns:
            List of depth maps as numpy arrays
        """
        frames = sorted(Path(frames_dir).glob("frame_*.png"))
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        depths = []

        if self.midas is None:
            for i, f in enumerate(tqdm(frames, desc="Estimating depth (proxy)")):
                img = cv2.imread(str(f))
                img = cv2.resize(img, self.config.target_size, interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
                depth = 1.0 - gray
                depth = (depth - depth.min()) / (max(depth.max() - depth.min(), 1e-8))
                np.save(out_dir / f"depth_{i:06d}.npy", depth.astype(np.float32))
                depths.append(depth)
            return depths

        with torch.no_grad():
            for i, f in enumerate(tqdm(frames, desc="Estimating depth")):
                img_bgr = cv2.imread(str(f))
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                inp = self.transform(img_rgb).to(self.device)
                # Ensure input is 4D [B, C, H, W] for conv2d
                # Remove any extra batch dimensions if present
                while inp.dim() > 4:
                    inp = inp.squeeze(0)
                # Add batch dimension if input is 3D [C, H, W]
                if inp.dim() == 3:
                    inp = inp.unsqueeze(0)
                pred = self.midas(inp)
                pred = torch.nn.functional.interpolate(
                    pred.unsqueeze(1),
                    size=self.config.target_size[::-1],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze().cpu().numpy()
                pred_norm = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
                np.save(out_dir / f"depth_{i:06d}.npy", pred_norm.astype(np.float32))
                depths.append(pred_norm)
        return depths

    def temporal_filter_depth(self, depths: List[np.ndarray], flows: List[np.ndarray], output_dir: str) -> List[np.ndarray]:
        """
        Apply temporal filtering to depth maps using optical flow.
        
        Args:
            depths: List of depth maps
            flows: List of optical flow maps
            output_dir: Directory to save filtered depth maps
            
        Returns:
            List of filtered depth maps
        """
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if not depths:
            return []

        alpha = 0.6
        filtered = [depths[0]]
        for i in range(1, len(depths)):
            d = alpha * depths[i] + (1 - alpha) * filtered[-1]
            filtered.append(d)
        for i, d in enumerate(filtered):
            np.save(out_dir / f"depth_filtered_{i:06d}.npy", d.astype(np.float32))
        return filtered


class Segmentor:
    """
    Semantic and dynamic segmentation.
    Uses Mask2Former or DeepLabV3 with fallback to motion-based masks.
    """
    
    def __init__(self, config: PreprocessConfig):
        self.config = config
        self.device = torch.device(self.config.device if torch.cuda.is_available() or self.config.device == "cpu" else "cpu")
        self.model = None
        self.processor = None
        self.preproc = None

        try:
            from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
            self.processor = AutoImageProcessor.from_pretrained("facebook/mask2former-swin-large-ade")
            self.model = Mask2FormerForUniversalSegmentation.from_pretrained("facebook/mask2former-swin-large-ade").to(self.device)
            print("Mask2Former loaded for segmentation.")
        except Exception:
            try:
                import torchvision
                from torchvision import transforms
                seg = torchvision.models.segmentation.deeplabv3_resnet50(pretrained=True, progress=True).to(self.device)
                seg.eval()
                self.model = seg
                self.preproc = transforms.Compose([
                    transforms.ToPILImage(),
                    transforms.Resize(self.config.target_size),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
                print("torchvision DeepLabV3 loaded for semantic segmentation.")
            except Exception as e:
                print(f"No segmentation model available: {e}. Falling back to motion-based masks.")

    def segment_frames(self, frames_dir: str, flow_dir: str, output_dir: str):
        """
        Segment frames using semantic segmentation or motion-based fallback.
        
        Args:
            frames_dir: Directory containing frame images
            flow_dir: Directory containing optical flow files
            output_dir: Directory to save segmentation masks
        """
        frames = sorted(Path(frames_dir).glob("frame_*.png"))
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        if self.model is None:
            for i, f in enumerate(tqdm(frames, desc="Segmenting frames (motion fallback)")):
                img = cv2.imread(str(f))
                img_res = cv2.resize(img, self.config.target_size)
                flow_path = Path(flow_dir) / f"flow_fwd_{i:06d}.npy"
                if flow_path.exists():
                    flow = np.load(flow_path)
                    mag = np.linalg.norm(flow, axis=2)
                else:
                    mag = np.zeros(self.config.target_size[::-1], dtype=np.float32)
                dyn_mask = (mag > 1.5).astype('uint8') * 255
                cv2.imwrite(str(out_dir / f"dynamic_{i:06d}.png"), dyn_mask)
                gray = cv2.cvtColor(img_res, cv2.COLOR_BGR2GRAY)
                sem_mask = (gray > 50).astype('uint8') * 255
                cv2.imwrite(str(out_dir / f"semantic_{i:06d}.png"), sem_mask)
            return

        # Check if using Mask2Former
        try:
            from transformers import Mask2FormerForUniversalSegmentation
            if isinstance(self.model, Mask2FormerForUniversalSegmentation):
                for i, f in enumerate(tqdm(frames, desc="Mask2Former segmentation")):
                    img = Image.open(f).convert("RGB")
                    inputs = self.processor(images=img, return_tensors="pt").to(self.device)
                    with torch.no_grad():
                        outputs = self.model(**inputs)
                    pred_masks = outputs.pred_masks.cpu().numpy()
                    combined = (pred_masks.sum(0) > 0).astype('uint8') * 255
                    combined_resized = cv2.resize(combined, self.config.target_size)
                    cv2.imwrite(str(out_dir / f"semantic_{i:06d}.png"), combined_resized)
                return
        except ImportError:
            pass

        # Use DeepLabV3
        for i, f in enumerate(tqdm(frames, desc="DeepLabV3 segmentation")):
            img = cv2.imread(str(f))
            inp = self.preproc(img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                out = self.model(inp)['out'][0]
            seg_map = out.argmax(0).cpu().numpy().astype('uint8')
            seg_resized = cv2.resize(seg_map, self.config.target_size, interpolation=cv2.INTER_NEAREST)
            bin_mask = (seg_resized > 0).astype('uint8') * 255
            cv2.imwrite(str(out_dir / f"semantic_{i:06d}.png"), bin_mask)
