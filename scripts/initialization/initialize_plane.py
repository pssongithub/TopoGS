import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed


script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, "../../"))
sys.path.insert(0, project_root)

from utils.plane_utils import *
from utils.graphics_utils import *
from utils.segment2D_utils import *

from tqdm import tqdm
import numpy as np
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
import torch
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, OptimizationParams

from scene import Scene, GaussianModel
import matplotlib.pyplot as plt


depth_dir_name = "metric3d/depth"
normal_dir_name = "metric3d/normal"
output_dir = "init_planes"
overwrite_output = True
min_area_ratio = 500.0  # scannetpp origin resolution 5000


sam_checkpoint_path = os.path.join(project_root, "scripts/sam/checkpoint/sam_vit_h_4b8939.pth")
sam = sam_model_registry["vit_h"](checkpoint=sam_checkpoint_path)
_ = sam.to(device="cuda")


DOMINANT_PLANE_RATIO_THRESHOLD = 0.7


def load_view_io(view, args, normal_dir_name, depth_dir_name):
    image_name   = os.path.basename(view.image_path)
    ext          = image_name.split(".")[-1]
    image_prefix = image_name.split(".")[0]


    img = plt.imread(view.image_path)


    normal_file  = os.path.join(args.source_path, normal_dir_name, image_name.replace(ext, "png"))
    normal_image = plt.imread(normal_file)


    depth_npy = None
    depth_file = os.path.join(args.source_path, depth_dir_name, image_name.replace(ext, "npy"))
    if os.path.exists(depth_file):
        depth_npy = np.load(depth_file)

    return {
        "view": view,
        "image": img,
        "normal_image": normal_image,
        "depth_npy": depth_npy,
        "image_prefix": image_prefix,
        "ext": ext
    }


def process_one_camera(data, generator, init_path):
    """
    data: Values returned by ``load_view_io``.
    generator: SamAutomaticMaskGenerator
    """
    view            = data['view']
    image           = data['image']
    normal_image    = data['normal_image']
    depth_npy       = data['depth_npy']
    image_prefix    = data['image_prefix']

    print(f"Processing {image_prefix}.png ...")

    normal_image = torch.from_numpy(normal_image).cuda().float()        # [H,W,3], 0..1
    normal_image = normal_image * 2 - 1                                 # [-1,1]

    label_path = os.path.join(init_path, "sam_mask", f"{image_prefix}_sam_label.npy")


    print(f"  Running SAM for {image_prefix}.png ...")
    masks = generator.generate(image)   # GPU heavy


    init_masks = np.stack([m['segmentation'] for m in masks], axis=0)  # (M, H, W)
    init_masks = remove_small_masks(init_masks, area_thresh=min_area_ratio)


    split_masks = second_split_by_normal(init_masks, normal_image, bandwidth=0.5)
    split_masks = remove_small_masks(split_masks, area_thresh=min_area_ratio)


    mask_iou_indices = numpy_mask_iou(split_masks, iou_threshold=0.8)
    iou_masks        = split_masks[mask_iou_indices]


    nooverlap_masks = split_overlapping_masks(iou_masks)
    nooverlap_masks = remove_small_masks(nooverlap_masks, area_thresh=min_area_ratio)


    filled_label = masks_to_label(nooverlap_masks)
    filled_label = fill_unassigned_pixels(filled_label, radius=5, complete=False)

    merge_label = merge_small_gaps(filled_label, small_thresh=100)
    merge_masks = labels_to_masks(merge_label)


    final_masks = merge_masks
    print(f"  Masks ready for {image_prefix}.png")


    sam_label = np.full((final_masks.shape[1], final_masks.shape[2]), -1, dtype=np.int32)
    for i in range(final_masks.shape[0]):
        sam_label[final_masks[i]] = i
    np.save(label_path, sam_label)


    H, W = image.shape[0], image.shape[1]
    world_view_transform = view.world_view_transform[:3, :3].T.contiguous()

    num_masks = len(final_masks)
    print(f"  Processing {num_masks} masks...")

    local_plane_params = []
    local_plane_label  = np.full((H, W), -1, dtype=np.int32)
    plane_count = 0
    for i, mask in enumerate(final_masks):
        # Compute average normal more efficiently
        mask_tensor = torch.from_numpy(mask).cuda()
        mask_normals = normal_image[mask_tensor]
        avg_normal = torch.mean(mask_normals, dim=0)
        avg_normal = avg_normal / (torch.norm(avg_normal)+1e-8)

        # Transform to global coordinates
        global_normal = torch.matmul(avg_normal, world_view_transform)
        global_normal = global_normal / (torch.norm(global_normal)+1e-8)
        global_normal = -global_normal
        a, b, c = global_normal

        # Calculate plane parameters (a, b, c, d)
        if depth_npy is not None:
            depths = torch.from_numpy(depth_npy).float().cuda()
            depths = depths[mask_tensor]            # (N,)
            ys, xs = torch.where(mask_tensor)
            pixels = torch.stack([ys, xs], dim=1)   # (N,2) (h,w)
            depth_mask = depths > 0
            depths = depths[depth_mask]
            pixels = pixels[depth_mask]
            points_world = depth_to_world_coords(pixels, depths, view)
            points_world = points_world.cpu().numpy()
            if points_world.shape[0] < 10:
                print(f"Mask {i}: too few points ({points_world.shape[0]}), skipping")
                continue

            plane, inliers, avg_distance = fit_plane_ransac(points_world, threshold=0.02)
            if plane is None:
                print(f"Mask {i}: RANSAC plane fitting failed, skipping")
                continue
            if inliers.shape[0] / points_world.shape[0] < DOMINANT_PLANE_RATIO_THRESHOLD:
                print(f"Mask {i}: RANSAC inlier ratio too low ({inliers.shape[0]}/{points_world.shape[0]}), skipping")
                continue
            normal, d = plane
            centroid = points_world[inliers].mean(axis=0)
            direction = view.camera_center.cpu().numpy() - centroid
            if normal.dot(direction) < 0:
                normal = -normal
                d = -d
            a, b, c = normal

            if normal.dot(direction) / (np.linalg.norm(normal)*np.linalg.norm(direction)+1e-8) < 0.2:
                print(f"Mask {i}: plane normal too oblique to view, skipping")
                continue
            plane_params = torch.tensor([a, b, c, d], device='cuda')
            local_plane_params.append(plane_params.detach().cpu().numpy())
            local_plane_label[mask] = plane_count
            plane_count += 1

    return image_prefix, local_plane_params, local_plane_label

def init_masks(dataset):

    print("Overwrite output:", overwrite_output)


    if not os.path.exists(os.path.join(args.source_path, normal_dir_name)):
        print("No metric3D_normal directory found, returning.")
        return
    if not os.path.exists(os.path.join(args.source_path, depth_dir_name)):
        print("No metric3D_depth directory found, returning.")
        return


    gaussians = GaussianModel(3)
    scene = Scene(dataset, gaussians, camera_only=True)
    init_path = os.path.join(args.source_path, output_dir)


    if os.path.exists(init_path):
        if overwrite_output:
            print(f"Overwriting existing output directory: {init_path}")
            shutil.rmtree(init_path)
        else:
            print(f"Error: Output directory already exists: {init_path}")
            print(
                "Set overwrite_output=True at the top of this script to overwrite, or choose a different output directory.")

    os.makedirs(init_path, exist_ok=True)
    os.makedirs(os.path.join(init_path, "sam_mask"), exist_ok=True)

    # Sort cameras once
    print("Sorting cameras...")
    cameras = scene.getTrainCameras()
    cameras = sorted(cameras, key=lambda x: int(''.join(filter(str.isdigit, x.image_name))))
    total_cameras = len(cameras)
    print(f"Total cameras to process: {total_cameras}")

    # Generate SAM model once
    print("Initializing SAM model...")
    generator = SamAutomaticMaskGenerator(sam, points_per_side=32)


    batch_size = 4
    batch_progress = tqdm(total=len(cameras), desc="Processing camera batches", unit="cameras")
    IO_WORKERS = min(8, os.cpu_count() or 4)

    results = []
    for batch_start in range(0, len(cameras), batch_size):
        batch_end     = min(batch_start + batch_size, len(cameras))
        batch_cameras = cameras[batch_start:batch_end]

        with ThreadPoolExecutor(max_workers=IO_WORKERS) as ex:
            futures = [ex.submit(
                load_view_io, view, args, normal_dir_name, depth_dir_name
            ) for view in batch_cameras]
            batch_data = [f.result() for f in as_completed(futures)]

            batch_data.sort(key=lambda d: int(''.join(filter(str.isdigit, d['image_prefix']))))

        for d in batch_data:
            res = process_one_camera(d, generator, init_path)
            results.append(res)
            batch_progress.update(1)

    batch_progress.close()

    all_plane_params = []
    offset = 0
    for image_prefix, local_params, local_plane_label in results:

        all_plane_params.extend(local_params)

        plane_label_global = np.where(local_plane_label == -1, -1,
                                    local_plane_label + offset)
        np.save(os.path.join(init_path, "sam_mask", f"{image_prefix}_plane_label.npy"),
                plane_label_global)
        offset += len(local_params)


    all_plane_params = np.array(all_plane_params, dtype=np.float32)
    np.save(os.path.join(init_path, "sam_mask", "all_plane_params.npy"), all_plane_params)

if __name__ == "__main__":
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    args = parser.parse_args(sys.argv[1:])

    init_masks(lp.extract(args))
