#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch

from scene import Scene
import os
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, OptimizationParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
import numpy as np
import cv2
import open3d as o3d

from utils.visualize_utils import visualize_and_save_planes

import random

def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     random.seed(seed)
     torch.backends.cudnn.deterministic = True
setup_seed(22)


def render_set(model_path, name, iteration, views, gaussians, pipeline, background,
               max_depth=5.0, volume=None, use_depth_filter=False):
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    render_depth_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders_depth")
    render_normal_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders_normal")

    makedirs(render_path, exist_ok=True)
    makedirs(render_depth_path, exist_ok=True)
    makedirs(render_normal_path, exist_ok=True)

    depths_tsdf_fusion = []
    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        out = render(view, gaussians, pipeline, background,
                     return_plane=True, return_depth_normal=True)
        rendering = out["render"].clamp(0.0, 1.0)
        if view.mask is not None:
            rendering *= view.mask

        _, H, W = rendering.shape

        depth = out["plane_depth"].squeeze()
        depth_tsdf = depth.clone()
        depth = depth.detach().cpu().numpy()
        np.save(os.path.join(render_depth_path, view.image_name + ".npy"), depth)
        depth_i = depth / (depth.max() + 1e-20)
        depth_i = (depth_i * 255).clip(0, 255).astype(np.uint8)
        depth_color = cv2.applyColorMap(depth_i, cv2.COLORMAP_JET)

        normal = out["rendered_normal"].permute(1,2,0)
        normal = normal/(normal.norm(dim=-1, keepdim=True)+1.0e-8)
        normal_global = torch.matmul(normal, view.world_view_transform[:3, :3].T)
        normal = normal.detach().cpu().numpy()
        normal = ((normal+1) * 127.5).astype(np.uint8).clip(0, 255)
        normal_global = normal_global.detach().cpu().numpy()
        normal_global = ((normal_global+1) * 127.5).astype(np.uint8).clip(0, 255)
        normal_global = normal_global[:,:,[2,1,0]] # convert to BGR for visualization

        if name == 'test':
            torchvision.utils.save_image(rendering, os.path.join(render_path, view.image_name + ".png"))
        elif name == 'train':
            torchvision.utils.save_image(rendering, os.path.join(render_path, view.image_name + ".jpg"))
        else:
            rendering_np = (rendering.permute(1,2,0).clamp(0,1)[:,:,[2,1,0]]*255).detach().cpu().numpy().astype(np.uint8)
            cv2.imwrite(os.path.join(render_path, view.image_name + ".jpg"), rendering_np)
        cv2.imwrite(os.path.join(render_depth_path, view.image_name + ".jpg"), depth_color)
        cv2.imwrite(os.path.join(render_normal_path, view.image_name + ".jpg"), normal)
        cv2.imwrite(os.path.join(render_normal_path, view.image_name + "_global.jpg"), normal_global)

        if use_depth_filter:
            view_dir = torch.nn.functional.normalize(view.get_rays(), p=2, dim=-1)
            depth_normal = out["depth_normal"].permute(1,2,0)
            depth_normal = torch.nn.functional.normalize(depth_normal, p=2, dim=-1)
            dot = torch.sum(view_dir*depth_normal, dim=-1).abs()
            angle = torch.acos(dot)
            mask = angle > (80.0 / 180 * 3.14159)
            depth_tsdf[mask] = 0
        depths_tsdf_fusion.append(depth_tsdf.squeeze().cpu())

    if volume is not None:
        depths_tsdf_fusion = torch.stack(depths_tsdf_fusion, dim=0)
        for idx, view in enumerate(tqdm(views, desc="TSDF Fusion progress")):
            ref_depth = depths_tsdf_fusion[idx].cuda()

            if view.mask is not None:
                ref_depth[view.mask.squeeze() < 0.5] = 0
            ref_depth[ref_depth>max_depth] = 0
            ref_depth = ref_depth.detach().cpu().numpy()

            pose = np.identity(4)
            pose[:3,:3] = view.R.transpose(-1,-2)
            pose[:3, 3] = view.T
            color = o3d.io.read_image(os.path.join(render_path, view.image_name + ".jpg"))
            depth = o3d.geometry.Image((ref_depth*1000).astype(np.uint16))
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color, depth, depth_scale=1000.0, depth_trunc=max_depth, convert_rgb_to_intensity=False)
            volume.integrate(
                rgbd,
                o3d.camera.PinholeCameraIntrinsic(W, H, view.Fx, view.Fy, view.Cx, view.Cy),
                pose)

def render_sets(dataset: ModelParams, iteration: int, opt: OptimizationParams,
                pipeline: PipelineParams, skip_train: bool, skip_test: bool,
                max_depth: float, voxel_size: float, use_depth_filter: bool):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree, opt)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
        iteration = scene.loaded_iter
        gaussians.select_topology_pairs(None)
        if skip_train:
            raise ValueError("--skip_train cannot be used because planar assembly requires training-view TSDF fusion.")
        checkpoint_dir = os.path.join(scene.model_path, "point_cloud", f"iteration_{iteration}")
        debug_dir = os.path.join(scene.model_path, "debug", "render", f"iteration_{iteration}")
        os.makedirs(debug_dir, exist_ok=True)

        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_size,
            sdf_trunc=4.0*voxel_size,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)

        render_set(dataset.model_path, "train", iteration, scene.getTrainCameras(), gaussians,
                   pipeline, background, max_depth=max_depth,
                   volume=volume, use_depth_filter=use_depth_filter)

        print("Extracting triangle mesh")
        mesh = volume.extract_triangle_mesh()

        if not skip_test:
            render_set(dataset.model_path, "test", iteration, scene.getTestCameras(), gaussians,
                       pipeline, background)

        del volume
        torch.cuda.empty_cache()

        xyz = gaussians.get_xyz.detach().cpu().numpy().astype(np.float32)
        rots = gaussians.get_rotation.detach().cpu().numpy().astype(np.float32)
        scales = gaussians.get_scaling.detach().cpu().numpy().astype(np.float32)
        normals = gaussians.get_smallest_axis().detach().cpu().numpy().astype(np.float32)
        opacities = gaussians.get_opacity.detach().cpu().numpy().astype(np.float32) # (num_images*num_uvs,1)
        uvs_plane_indices = gaussians.plane_labels                      # (num_images, num_uvs,)
        uvs_plane_indices = uvs_plane_indices.reshape(-1)               # (num_images*num_uvs,)
        plane_indices = uvs_plane_indices.cpu().numpy().reshape(-1,1)   # (num_images*num_uvs,1)
        _, xyz_plane_parameters = gaussians.get_xyz_plane_parameters    # (num_images*num_uvs, 4)
        xyz_normals = xyz_plane_parameters[:, :3].detach().cpu().numpy().astype(np.float32)  # (num_images*num_uvs, 3)

        valid_mask = gaussians.valid_mask.detach().cpu().numpy()
        xyz = xyz[valid_mask]
        rots = rots[valid_mask]
        scales = scales[valid_mask]
        normals = normals[valid_mask]
        opacities = opacities[valid_mask]
        xyz_normals = xyz_normals[valid_mask]
        plane_indices = plane_indices[valid_mask]

        print("Exporting plane model before refinement")
        visualize_and_save_planes(xyz, xyz_normals, plane_indices,
                                os.path.join(debug_dir, "planar_mesh_before_refinement.ply"))

        gaussians.prune_planes(mesh, distance_threshold = 0.05,
                               output_dir=None)

        gaussians.merge_planes(
                        merge_threshold = 0.01,
                        normal_threshold = 0.9,
                        iou_threshold = 0.8,
                        output_dir=None)

        xyz = gaussians.get_xyz.detach().cpu().numpy().astype(np.float32)
        rots = gaussians.get_rotation.detach().cpu().numpy().astype(np.float32)
        scales = gaussians.get_scaling.detach().cpu().numpy().astype(np.float32)
        normals = gaussians.get_smallest_axis().detach().cpu().numpy().astype(np.float32)
        opacities = gaussians.get_opacity.detach().cpu().numpy().astype(np.float32) # (num_images*num_uvs,1)
        uvs_plane_indices = gaussians.plane_labels                      # (num_images, num_uvs,)
        uvs_plane_indices = uvs_plane_indices.reshape(-1)               # (num_images*num_uvs,)
        plane_indices = uvs_plane_indices.cpu().numpy().reshape(-1,1)   # (num_images*num_uvs,1)
        _, xyz_plane_parameters = gaussians.get_xyz_plane_parameters    # (num_images*num_uvs, 4)
        xyz_normals = xyz_plane_parameters[:, :3].detach().cpu().numpy().astype(np.float32)  # (num_images*num_uvs, 3)

        valid_mask = gaussians.valid_mask.detach().cpu().numpy()
        xyz = xyz[valid_mask]
        rots = rots[valid_mask]
        scales = scales[valid_mask]
        normals = normals[valid_mask]
        opacities = opacities[valid_mask]
        xyz_normals = xyz_normals[valid_mask]
        plane_indices = plane_indices[valid_mask]

        print("Exporting refined plane model")
        visualize_and_save_planes(xyz, xyz_normals, plane_indices,
                                os.path.join(checkpoint_dir, "planar_mesh_unassembled.ply"))

        gaussians.select_topology_pairs2(None,
                                        short_threshold=100, line_threshold=3, coplanar_threshold=0.85, 
                                        var_threshold=20.0, mean_threshold=10.0)
        gaussians.save_infos(os.path.join(debug_dir, "topology"))
        struct_mesh = gaussians.plane_assembly(os.path.join(debug_dir, "assembly"))
        o3d.io.write_triangle_mesh(os.path.join(checkpoint_dir, "planar_mesh_assembled.ply"), struct_mesh)

        return xyz, rots, scales, normals, opacities, plane_indices, xyz_normals

if __name__ == "__main__":
    torch.set_num_threads(8)
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    opt = OptimizationParams(parser)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=6000, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--max_depth", default=10.0, type=float)
    parser.add_argument("--voxel_size", default=0.05, type=float)
    parser.add_argument("--use_depth_filter", action="store_true")

    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)
    xyz, rots, scales, normals, opacities, plane_indices, xyz_normals = render_sets(model.extract(args), args.iteration, opt.extract(args), pipeline.extract(args),
                                                  args.skip_train, args.skip_test, args.max_depth, args.voxel_size, args.use_depth_filter)
