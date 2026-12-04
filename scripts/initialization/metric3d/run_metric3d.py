"""
Metric3D depth and normal estimation script
This code is adapted from https://github.com/YvanYin/Metric3D/blob/main/hubconf.py
and https://github.com/ant-research/PlanarSplatting
"""

import os
import sys
import argparse
from pathlib import Path
from tqdm import tqdm
import glob
import shutil

# Add paths
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, "../../../"))
sys.path.insert(0, project_root)

# Import COLMAP utilities from project
from utils.read_write_model import read_images_text, read_images_binary

metric3d_dir = os.path.join(project_root, 'submodules/Metric3D')
sys.path.append(metric3d_dir)

import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms

# Import Config from mmcv or mmengine
try:
    from mmcv.utils import Config, DictAction
except:
    try:
        from mmengine import Config
    except:
        raise ImportError("Please install mmcv or mmengine: pip install mmcv-full or pip install mmengine")

from mono.model.monodepth_model import get_configured_monodepth_model


trans_topil = transforms.ToPILImage()


MODEL_TYPE = {
    'ConvNeXt-Tiny': {
        'cfg_file': f'{metric3d_dir}/mono/configs/HourglassDecoder/convtiny.0.3_150.py',
        'ckpt_file': 'https://huggingface.co/JUGGHM/Metric3D/resolve/main/convtiny_hourglass_v1.pth',
    },
    'ConvNeXt-Large': {
        'cfg_file': f'{metric3d_dir}/mono/configs/HourglassDecoder/convlarge.0.3_150.py',
        'ckpt_file': 'https://huggingface.co/JUGGHM/Metric3D/resolve/main/convlarge_hourglass_0.3_150_step750k_v1.1.pth',
    },
    'ViT-Small': {
        'cfg_file': f'{metric3d_dir}/mono/configs/HourglassDecoder/vit.raft5.small.py',
        'ckpt_file': 'https://huggingface.co/JUGGHM/Metric3D/resolve/main/metric_depth_vit_small_800k.pth',
    },
    'ViT-Large': {
        'cfg_file': f'{metric3d_dir}/mono/configs/HourglassDecoder/vit.raft5.large.py',
        'ckpt_file': 'https://huggingface.co/JUGGHM/Metric3D/resolve/main/metric_depth_vit_large_800k.pth',
    },
    'ViT-giant2': {
        'cfg_file': f'{metric3d_dir}/mono/configs/HourglassDecoder/vit.raft5.giant2.py',
        'ckpt_file': 'https://huggingface.co/JUGGHM/Metric3D/resolve/main/metric_depth_vit_giant2_800k.pth',
    },
}


def metric3d_convnext_tiny(pretrain=False, **kwargs):
    """
    Return a Metric3D model with ConvNeXt-Tiny backbone and Hourglass-Decoder head.
    Args:
        pretrain (bool): whether to load pretrained weights.
    Returns:
        model (nn.Module): a Metric3D model.
    """
    cfg_file = MODEL_TYPE['ConvNeXt-Tiny']['cfg_file']
    ckpt_file = MODEL_TYPE['ConvNeXt-Tiny']['ckpt_file']

    cfg = Config.fromfile(cfg_file)
    model = get_configured_monodepth_model(cfg)
    if pretrain:
        model.load_state_dict(
            torch.hub.load_state_dict_from_url(ckpt_file)['model_state_dict'], 
            strict=False,
        )
    return model


def metric3d_convnext_large(pretrain=False, **kwargs):
    """
    Return a Metric3D model with ConvNeXt-Large backbone and Hourglass-Decoder head.
    Args:
        pretrain (bool): whether to load pretrained weights.
    Returns:
        model (nn.Module): a Metric3D model.
    """
    cfg_file = MODEL_TYPE['ConvNeXt-Large']['cfg_file']
    ckpt_file = MODEL_TYPE['ConvNeXt-Large']['ckpt_file']

    cfg = Config.fromfile(cfg_file)
    model = get_configured_monodepth_model(cfg)
    if pretrain:
        model.load_state_dict(
            torch.hub.load_state_dict_from_url(ckpt_file)['model_state_dict'], 
            strict=False,
        )
    return model


def metric3d_vit_small(pretrain=False, **kwargs):
    """
    Return a Metric3D model with ViT-Small backbone and RAFT-4iter head.
    Args:
        pretrain (bool): whether to load pretrained weights.
    Returns:
        model (nn.Module): a Metric3D model.
    """
    cfg_file = MODEL_TYPE['ViT-Small']['cfg_file']
    ckpt_file = MODEL_TYPE['ViT-Small']['ckpt_file']

    cfg = Config.fromfile(cfg_file)
    model = get_configured_monodepth_model(cfg)
    if pretrain:
        model.load_state_dict(
            torch.hub.load_state_dict_from_url(ckpt_file)['model_state_dict'], 
            strict=False,
        )
    return model


def metric3d_vit_large(pretrain=False, **kwargs):
    """
    Return a Metric3D model with ViT-Large backbone and RAFT-8iter head.
    Args:
        pretrain (bool): whether to load pretrained weights.
    Returns:
        model (nn.Module): a Metric3D model.
    """
    cfg_file = MODEL_TYPE['ViT-Large']['cfg_file']
    ckpt_file = MODEL_TYPE['ViT-Large']['ckpt_file']

    cfg = Config.fromfile(cfg_file)
    model = get_configured_monodepth_model(cfg)
    if pretrain:
        model.load_state_dict(
            torch.hub.load_state_dict_from_url(ckpt_file)['model_state_dict'], 
            strict=False,
        )
    return model


def metric3d_vit_giant2(pretrain=False, **kwargs):
    """
    Return a Metric3D model with ViT-Giant2 backbone and RAFT-8iter head.
    Args:
        pretrain (bool): whether to load pretrained weights.
    Returns:
        model (nn.Module): a Metric3D model.
    """
    cfg_file = MODEL_TYPE['ViT-giant2']['cfg_file']
    ckpt_file = MODEL_TYPE['ViT-giant2']['ckpt_file']

    cfg = Config.fromfile(cfg_file)
    model = get_configured_monodepth_model(cfg)
    if pretrain:
        model.load_state_dict(
            torch.hub.load_state_dict_from_url(ckpt_file)['model_state_dict'], 
            strict=False,
        )
    return model


def load_intrinsic(intrinsic_file):
    """Load camera intrinsics from file"""
    if intrinsic_file.endswith('.txt'):
        intrinsic_matrix = np.loadtxt(intrinsic_file, dtype=float)
    else:
        raise ValueError(f"Unsupported intrinsic file format: {intrinsic_file}")
    return intrinsic_matrix


def load_colmap_images(images_path):
    """
    Load COLMAP images.txt or images.bin file
    Args:
        images_path: path to images.txt or directory containing images.txt/images.bin
    Returns:
        list of image names in COLMAP order, or None if failed
    """
    if not os.path.exists(images_path):
        return None
    
    images_dict = None
    
    # If it's a directory, look for images.txt or images.bin
    if os.path.isdir(images_path):
        txt_path = os.path.join(images_path, 'images.txt')
        bin_path = os.path.join(images_path, 'images.bin')
        
        if os.path.exists(txt_path):
            images_dict = read_images_text(txt_path)
        elif os.path.exists(bin_path):
            images_dict = read_images_binary(bin_path)
    else:
        # It's a file path
        if images_path.endswith('.txt'):
            images_dict = read_images_text(images_path)
        elif images_path.endswith('.bin'):
            images_dict = read_images_binary(images_path)
    
    if images_dict is None:
        return None
    
    # Extract image names in order of image_id
    image_names = [img.name for img_id, img in sorted(images_dict.items())]
    return image_names


def process_single_image(rgb_origin, intrinsic_matrix, model, model_type):
    """
    Process a single image to extract depth and normal
    Args:
        rgb_origin: input RGB image (H, W, 3) in BGR format
        intrinsic_matrix: camera intrinsic matrix (3, 3)
        model: loaded Metric3D model
        model_type: model type string
    Returns:
        pred_depth: predicted depth map (H, W)
        pred_normal: predicted normal map (3, H, W) in range [0, 1]
    """
    # Get device from model
    device = next(model.parameters()).device
    
    intrinsic = [intrinsic_matrix[0, 0], intrinsic_matrix[1, 1], 
                 intrinsic_matrix[0, 2], intrinsic_matrix[1, 2]]

    # Adjust input size to fit pretrained model
    if 'vit' in model_type.lower():
        input_size = (616, 1064)  # for ViT model
    else:
        input_size = (544, 1216)  # for ConvNeXt model
    
    h, w = rgb_origin.shape[:2]
    scale = min(input_size[0] / h, input_size[1] / w)
    rgb = cv2.resize(rgb_origin, (int(w * scale), int(h * scale)), 
                     interpolation=cv2.INTER_LINEAR)
    
    # Scale intrinsic
    intrinsic = [intrinsic[0] * scale, intrinsic[1] * scale, 
                 intrinsic[2] * scale, intrinsic[3] * scale]
    
    # Padding to input_size
    padding = [123.675, 116.28, 103.53]
    h, w = rgb.shape[:2]
    pad_h = input_size[0] - h
    pad_w = input_size[1] - w
    pad_h_half = pad_h // 2
    pad_w_half = pad_w // 2
    rgb = cv2.copyMakeBorder(rgb, pad_h_half, pad_h - pad_h_half, 
                            pad_w_half, pad_w - pad_w_half, 
                            cv2.BORDER_CONSTANT, value=padding)
    pad_info = [pad_h_half, pad_h - pad_h_half, pad_w_half, pad_w - pad_w_half]
    
    # Normalize
    mean = torch.tensor([123.675, 116.28, 103.53]).float()[:, None, None]
    std = torch.tensor([58.395, 57.12, 57.375]).float()[:, None, None]
    rgb = torch.from_numpy(rgb.transpose((2, 0, 1))).float()
    rgb = torch.div((rgb - mean), std)
    rgb = rgb[None, :, :, :].cuda()
    
    # Inference
    with torch.no_grad():
        pred_depth, confidence, output_dict = model.inference({'input': rgb})

    # Un-pad depth
    pred_depth = pred_depth.squeeze()
    pred_depth = pred_depth[pad_info[0]: pred_depth.shape[0] - pad_info[1], 
                           pad_info[2]: pred_depth.shape[1] - pad_info[3]]
    
    # Upsample to original size
    pred_depth = torch.nn.functional.interpolate(
        pred_depth[None, None, :, :], rgb_origin.shape[:2], mode='bilinear'
    ).squeeze()

    # De-canonical transform
    canonical_to_real_scale = intrinsic[0] / 1000.0
    pred_depth = pred_depth * canonical_to_real_scale
    pred_depth = torch.clamp(pred_depth, 0, 300)

    # Process normal if available
    pred_normal = None
    if 'prediction_normal' in output_dict and 'vit' in model_type.lower():
        pred_normal = output_dict['prediction_normal'][:, :3, :, :]
        pred_normal = pred_normal.squeeze()
        pred_normal = pred_normal[:, 
                                 pad_info[0]: pred_normal.shape[1] - pad_info[1], 
                                 pad_info[2]: pred_normal.shape[2] - pad_info[3]]
        
        pred_normal = torch.nn.functional.interpolate(
            pred_normal[None, :, :, :], rgb_origin.shape[:2], mode='nearest'
        ).squeeze()
        pred_normal = (pred_normal + 1) / 2.0  # normalize to [0, 1]

    return pred_depth.cpu().numpy(), pred_normal.cpu().numpy() if pred_normal is not None else None


def process_scene(scene_path, image_dir, output_dir, intrinsic_file, model_type,
                        use_colmap_images=False, colmap_images_path=None, overwrite=False):
    """
    Batch process all images in a scene
    Args:
        scene_path: path to scene directory
        image_dir: name of image directory (e.g., 'color', 'images')
        output_dir: output directory name for depth and normal maps
        intrinsic_file: path to intrinsic file, intrinsic directory, or None for default
        model_type: model type to use
        use_colmap_images: whether to use only images from COLMAP images.txt
        colmap_images_path: path to COLMAP images.txt file
        overwrite: whether to overwrite existing output directory
    """
    print(f"Processing scene: {scene_path}")
    
    # Setup paths
    images_dir = os.path.join(scene_path, image_dir)
    output_full_dir = os.path.join(scene_path, output_dir)
    depth_output_dir = os.path.join(output_full_dir, 'depth')
    normal_output_dir = os.path.join(output_full_dir, 'normal')
    
    # Handle overwrite
    if overwrite and os.path.exists(output_full_dir):
        print(f"Removing existing output directory: {output_full_dir}")
        shutil.rmtree(output_full_dir)
    
    os.makedirs(depth_output_dir, exist_ok=True)
    os.makedirs(normal_output_dir, exist_ok=True)
    
    # Check if using per-image intrinsics (VGGT format) or single intrinsic
    use_per_image_intrinsics = False
    intrinsic_dir = None
    default_intrinsic = None
    
    # Intrinsic file is required
    if not intrinsic_file:
        raise ValueError(f"Error: intrinsic_file is required but not provided. Please specify --intrinsic_file parameter.")
    
    if not os.path.exists(intrinsic_file):
        raise FileNotFoundError(f"Error: intrinsic file not found at {intrinsic_file}")
    
    if os.path.isdir(intrinsic_file):
        # VGGT format: directory with per-image intrinsics
        use_per_image_intrinsics = True
        intrinsic_dir = intrinsic_file
        print(f"Using per-image intrinsics from directory: {intrinsic_dir}")
    else:
        # Single intrinsic file for all images
        default_intrinsic = load_intrinsic(intrinsic_file)
        print(f"Loaded single intrinsic from {intrinsic_file}")
        print(f"  fx={default_intrinsic[0,0]:.2f}, fy={default_intrinsic[1,1]:.2f}")
        print(f"  cx={default_intrinsic[0,2]:.2f}, cy={default_intrinsic[1,2]:.2f}")
    
    # Get image list BEFORE loading model (to avoid unnecessary model loading)
    colmap_image_names = None
    if use_colmap_images:
        # Determine COLMAP images.txt path
        if colmap_images_path is None:
            # Auto-detect: use the first component of image_dir + colmap/images.txt
            # e.g., image_dir="iphone/rgb" -> "iphone/colmap/images.txt"
            #       image_dir="rgb" -> "rgb/colmap/images.txt"
            image_dir_first = image_dir.split('/')[0] if '/' in image_dir else image_dir
            colmap_images_path = os.path.join(scene_path, image_dir_first, 'colmap', 'images.txt')
            print(f"Auto-detecting COLMAP images at: {colmap_images_path}")
        
        # Try to load COLMAP images using project's read_write_model utilities
        colmap_image_names = load_colmap_images(colmap_images_path)
        
        if colmap_image_names:
            print(f"Loaded {len(colmap_image_names)} images from COLMAP")
        else:
            print(f"Warning: Failed to load COLMAP images from {colmap_images_path}, will process all images")
    
    # Scan all available image files
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(images_dir, ext)))
    
    # Build a map from image name to full path for quick lookup
    image_name_to_path = {os.path.basename(img_path): img_path for img_path in image_files}
    
    if colmap_image_names:
        # Use COLMAP image list
        image_files = []
        missing_images = []
        for img_name in colmap_image_names:
            if img_name in image_name_to_path:
                image_files.append(image_name_to_path[img_name])
            else:
                missing_images.append(img_name)
        
        if missing_images:
            print(f"Warning: {len(missing_images)} images from COLMAP not found in {images_dir}")
            if len(missing_images) <= 5:
                for img in missing_images:
                    print(f"  Missing: {img}")
        
        print(f"Final: {len(image_files)} images to process")
    else:
        # No COLMAP filtering, sort by name
        image_files = sorted(image_files)
        print(f"Found {len(image_files)} images to process")
    
    # Skip if no images to process
    if len(image_files) == 0:
        print("Warning: No images to process, skipping scene")
        return
    
    # Load model ONLY AFTER confirming there are images to process
    print(f"Loading model: {model_type}")
    model = eval(model_type)(pretrain=True)
    
    # Get device from CUDA_VISIBLE_DEVICES or default to cuda:0
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    model.to(device).eval()
    
    # Process each image
    for img_path in tqdm(image_files, desc="Processing images"):
        img_name = os.path.basename(img_path)
        base_name = os.path.splitext(img_name)[0]
        
        # Load image
        rgb_origin = cv2.imread(img_path)
        if rgb_origin is None:
            print(f"Warning: Failed to load {img_path}")
            continue
        
        # Get intrinsic for this image
        if use_per_image_intrinsics:
            # Try to load per-image intrinsic
            per_image_intrinsic_file = os.path.join(intrinsic_dir, f"{base_name}.txt")
            if os.path.exists(per_image_intrinsic_file):
                intrinsic_matrix = load_intrinsic(per_image_intrinsic_file)
            else:
                print(f"Warning: Intrinsic not found for {base_name}, using default")
                intrinsic_matrix = np.array([
                    [1000.0, 0, rgb_origin.shape[1]/2.0],
                    [0, 1000.0, rgb_origin.shape[0]/2.0],
                    [0, 0, 1.0]
                ])
        else:
            intrinsic_matrix = default_intrinsic
        
        # Process
        pred_depth, pred_normal = process_single_image(
            rgb_origin, intrinsic_matrix, model, model_type
        )
        
        # Save depth
        depth_vis_path = os.path.join(depth_output_dir, f"{base_name}.png")
        depth_npy_path = os.path.join(depth_output_dir, f"{base_name}.npy")
        plt.imsave(depth_vis_path, pred_depth, cmap='viridis')
        np.save(depth_npy_path, pred_depth)
        
        # Save normal if available
        if pred_normal is not None:
            normal_vis_path = os.path.join(normal_output_dir, f"{base_name}.png")
            normal_npy_path = os.path.join(normal_output_dir, f"{base_name}.npy")
            trans_topil(torch.from_numpy(pred_normal)).save(normal_vis_path)
            np.save(normal_npy_path, pred_normal)
    
    print(f"Finished processing scene: {scene_path}")
    print(f"  Depth saved to: {depth_output_dir}")
    print(f"  Normal saved to: {normal_output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Metric3D depth and normal estimation')
    parser.add_argument('--scene_path', type=str, required=True,
                       help='Path to scene directory or dataset root')
    parser.add_argument('--image_dir', type=str, default='iphone/rgb',
                       help='Image directory relative to the scene (default: iphone/rgb)')
    parser.add_argument('--output_dir', type=str, default='metric3d',
                       help='Output directory name (default: metric3d)')
    parser.add_argument('--intrinsic_file', type=str,
                       default='iphone/intrinsic/intrinsic_depth.txt',
                       help='Intrinsic file relative to the scene (default: iphone/intrinsic/intrinsic_depth.txt)')
    parser.add_argument('--model_type', type=str, 
                       default='metric3d_vit_large',
                       choices=['metric3d_convnext_tiny', 'metric3d_convnext_large',
                               'metric3d_vit_small', 'metric3d_vit_large', 
                               'metric3d_vit_giant2'],
                       help='Model type to use (default: metric3d_vit_large)')
    parser.add_argument('--all_images', action='store_false', dest='use_colmap_images',
                       help='Process every image in image_dir instead of only images listed by COLMAP')
    parser.set_defaults(use_colmap_images=True)
    parser.add_argument('--colmap_images_path', type=str, default=None,
                       help='Path to COLMAP images.txt (relative to scene). If not specified, will try <image_dir>/colmap/images.txt')
    parser.add_argument('--overwrite', action='store_true',
                       help='Overwrite existing output directory if it exists')
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("Metric3D Depth and Normal Estimation")
    print("=" * 80)
    print(f"Model: {args.model_type}")
    print(f"Scene path: {args.scene_path}")
    print(f"Image directory: {args.image_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Use COLMAP images: {args.use_colmap_images}")
    if args.use_colmap_images:
        print(f"COLMAP images.txt: {args.colmap_images_path}")
    print(f"Overwrite: {args.overwrite}")
    print("=" * 80)

    if os.path.isabs(args.intrinsic_file):
        intrinsic_file = args.intrinsic_file
    else:
        intrinsic_file = os.path.join(args.scene_path, args.intrinsic_file)

    colmap_images_path = None
    if args.use_colmap_images and args.colmap_images_path:
        if os.path.isabs(args.colmap_images_path):
            colmap_images_path = args.colmap_images_path
        else:
            colmap_images_path = os.path.join(args.scene_path, args.colmap_images_path)

    process_scene(
        args.scene_path,
        args.image_dir,
        args.output_dir,
        intrinsic_file,
        args.model_type,
        args.use_colmap_images,
        colmap_images_path,
        args.overwrite,
    )
    
    print("=" * 80)
    print("All done!")
    print("=" * 80)


if __name__ == '__main__':
    main()

