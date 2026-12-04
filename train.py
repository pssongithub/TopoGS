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

import os
import sys
import uuid
import random
from random import randint

import numpy as np
import torch
import cv2
from tqdm import tqdm
from argparse import ArgumentParser, Namespace

from utils.loss_utils import l1_loss, ssim
from utils.graphics_utils import (
    project_to_image_coords,
    dist_to_line,
    reproject_to_world_coords_with_real_depth,
)
from utils.general_utils import safe_state
from utils.image_utils import psnr
from utils.visualize_utils import make_color_array
from gaussian_renderer import render
from scene import Scene, GaussianModel
from arguments import ModelParams, PipelineParams, OptimizationParams

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except Exception as e:
    print("tensorboard import failed:", e)
    TENSORBOARD_FOUND = False

def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     random.seed(seed)
     torch.backends.cudnn.deterministic = True
setup_seed(22)

def training(dataset, opt: OptimizationParams, pipe, testing_iterations, saving_iterations, save_interval, checkpoint_iterations, checkpoint, debug_from):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)

    gaussians = GaussianModel(dataset.sh_degree, opt)
    scene = Scene(dataset, gaussians, load_iteration=None)
    
    # Save init gaussians
    scene.save(first_iter)

    with torch.no_grad():
        for i in range(3):
            gaussians.merge_planes(
                    merge_threshold = 0.05,
                    normal_threshold=0.7,
                    iou_threshold=0.5,
                    output_dir=None)
        gaussians.merge_floor_ceiling(floor_threshold=0.1, ceiling_threshold=0.1, output_dir=None)

        gaussians.select_topology_pairs(None)
        

    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_image_for_log = 0.0
    ema_geo_normal_for_log = 0.0
    ema_geo_depth_for_log = 0.0
    ema_scale_for_log = 0.0
    ema_project_loss_for_log = 0.0
    (geometry_normal_loss, geometry_depth_loss) = None, None
    
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    
    debug_path = os.path.join(scene.model_path, "debug")
    os.makedirs(debug_path, exist_ok=True)

    def run_plane_processing(iteration, bg, extra_no_dist_filter_merge=False):
        """TSDF-fuse a mesh from the plane depths, then merge/prune planes and
        re-select topology pairs. Runs at scheduled iterations (2000/4000)."""
        depths_tsdf_fusion = []
        for view in tqdm(gaussians.cameras, desc="Rendering progress"):
            out = render(view, gaussians, pipe, bg,
                         return_plane=True, return_depth_normal=True)
            depths_tsdf_fusion.append(out["plane_depth"].squeeze().cpu())
        depths_tsdf_fusion = torch.stack(depths_tsdf_fusion, dim=0)
        mesh = gaussians.get_mesh(depths_tsdf_fusion)

        for _ in range(5):
            gaussians.merge_planes(
                merge_threshold=0.05, normal_threshold=0.70, iou_threshold=0.3,
                output_dir=None)
        if extra_no_dist_filter_merge:
            gaussians.merge_planes(
                merge_threshold=0.05, normal_threshold=0.70, iou_threshold=0.3, dist_filter=False,
                output_dir=None)
        gaussians.prune_planes(mesh, distance_threshold=0.1,
                               output_dir=None)
        gaussians.merge_floor_ceiling(floor_threshold=0.1, ceiling_threshold=0.1,
                                           output_dir=None)
        gaussians.select_topology_pairs(None)

    for iteration in range(first_iter, opt.iterations + 1):
        if gaussians.fix_xyz and iteration > opt.fix_until_iter:
            gaussians.update_learning_rate(iteration, opt.fix_until_iter)

        iter_start.record()
        # Increase the SH degree every 1,000 iterations, up to the configured maximum.
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random camera
        if not viewpoint_stack:
            viewpoint_stack = list(enumerate(scene.getTrainCameras()))
        cam_id, viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        gt_image, _ = viewpoint_cam.get_image()

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background
        render_pkg = render(viewpoint_cam, gaussians, pipe, bg,
                            return_plane=True,
                            return_depth_normal=True)

        image, visibility_filter = render_pkg["render"], render_pkg["visibility_filter"]

        if viewpoint_cam.mask is not None:
            image = image * viewpoint_cam.mask

        gaussians_valid_mask = gaussians.valid_mask.clone()

        rendered_normal = render_pkg["rendered_normal"]
        rendered_depth = render_pkg["plane_depth"]

        # Loss
        ssim_loss = (1.0 - ssim(image, gt_image))
        Ll1 = l1_loss(image, gt_image)
        image_loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * ssim_loss
        loss = image_loss.clone()

        # scale loss
        scale_loss = None
        if visibility_filter.sum() > 0 and not opt.disable_scale_loss:
            scale = gaussians.get_scaling[gaussians_valid_mask][visibility_filter]
            sorted_scale, _ = torch.sort(scale, dim=-1)
            min_scale_loss = sorted_scale[...,0]
            scale_loss = opt.scale_loss_weight * min_scale_loss.mean()
            loss += scale_loss

        if iteration > opt.geometry_depth_loss_weight_from_iter:
            plane_map_depth = gaussians.render_plane_depth_by_view(cam_id)
            view_depth = rendered_depth.squeeze()
            depth_distance = torch.abs(view_depth - plane_map_depth)
            depth_mask = plane_map_depth > 0
            valid = depth_mask & ~torch.isnan(depth_distance) & ~torch.isinf(depth_distance)
            geometry_depth_loss = opt.geometry_depth_loss_weight * depth_distance[valid].mean()
            loss += geometry_depth_loss

        if iteration > opt.geometry_normal_loss_weight_from_iter:
            plane_map_normal = gaussians.render_plane_normal_by_view(cam_id) # (H, W, 3)
            view_normal = rendered_normal.permute(1,2,0) # (H, W, 3)
            view_normal = view_normal/(view_normal.norm(dim=-1, keepdim=True)+1.0e-8)
            view_normal_global = torch.matmul(view_normal, viewpoint_cam.world_view_transform[:3, :3].T)
            normal_distance = torch.norm(view_normal_global - plane_map_normal, dim=-1)
            plane_map = gaussians.plane_maps[cam_id]  # (H, W)
            normal_mask = plane_map != gaussians.dummy_id
            geometry_normal_loss = opt.geometry_normal_loss_weight * normal_distance[normal_mask].mean()
            loss += geometry_normal_loss

        project_loss = None
        if iteration > opt.project_loss_from_iter:
            project_loss_list = []
            plane_parameters = gaussians.get_plane_parameters
            for c_id, current_view in enumerate(gaussians.cameras):
                plane_map = gaussians.plane_maps[c_id] # (H, W) int64 tensor
                H, W = plane_map.shape
                device = plane_map.device
                view_topology_pairs = gaussians.all_topology_pairs[c_id]
                if view_topology_pairs.shape[0] == 0:
                    continue
                point_pairs_a = view_topology_pairs[:, 0:2]
                point_pairs_b = view_topology_pairs[:, 2:4]

                point_pairs_a_plane_ids = plane_map[point_pairs_a[:,0], point_pairs_a[:,1]]  # (N, )
                point_pairs_b_plane_ids = plane_map[point_pairs_b[:,0], point_pairs_b[:,1]]  # (N, )
                plane_params_a = plane_parameters[point_pairs_a_plane_ids] # (N, 4)
                plane_params_b = plane_parameters[point_pairs_b_plane_ids] # (N, 4)
                points_pairs_a_3d, _ = reproject_to_world_coords_with_real_depth(point_pairs_a, plane_params_a, current_view)
                points_pairs_b_3d, _ = reproject_to_world_coords_with_real_depth(point_pairs_b, plane_params_b, current_view)


                plane_pairs = torch.stack([point_pairs_a_plane_ids, point_pairs_b_plane_ids], dim=1)
                pairs_sorted, _ = torch.sort(plane_pairs, dim=1)
                unique_plane_pairs, inverse_indices, counts = torch.unique(
                    pairs_sorted, dim=0, return_inverse=True, return_counts=True
                )   # unique_plane_pairs: (M, 2), inverse_indices: (N, ), counts: (M, )

                num_pairs = unique_plane_pairs.shape[0]
                planes_a = plane_parameters[unique_plane_pairs[:, 0]] # (M, 4)
                planes_b = plane_parameters[unique_plane_pairs[:, 1]] # (M, 4)
                n1 = planes_a[:, :3] # (M, 3)
                n2 = planes_b[:, :3] # (M, 3)
                d1 = planes_a[:, 3]  # (M,)
                d2 = planes_b[:, 3]  # (M,)
                line_dirs = torch.cross(n1, n2, dim=1) # (M, 3)
                norms = torch.norm(line_dirs, dim=1, keepdim=True)
                line_dirs = line_dirs / (norms + 1e-8)
                norm_valid_mask = (norms > 1e-6).squeeze(dim=-1)

                A = torch.stack([n1, n2, line_dirs], dim=1) # (M, 3, 3)
                b = torch.stack([-d1, -d2, torch.zeros(num_pairs, device=device)], dim=1) # (M, 3)
                p0 = torch.zeros((num_pairs, 3), device=device)
                if norm_valid_mask.any():
                    try:
                        p0[norm_valid_mask] = torch.linalg.solve(A[norm_valid_mask], b[norm_valid_mask])
                    except RuntimeError:
                        print("Warning: Singular matrix encountered in project loss computation.")
                        norm_valid_mask[:] = False # Skip if solve fails
                        continue

                points_all = torch.cat([points_pairs_a_3d, points_pairs_b_3d], dim=0)  # (2N, 3)
                pair_ids_per_point = torch.cat([inverse_indices, inverse_indices], dim=0)  # (2N,)
                p0_per_point = p0[pair_ids_per_point]          # (2N, 3)
                line_dirs_per_point = line_dirs[pair_ids_per_point]  # (2N, 3)
                proj_all = torch.sum((points_all - p0_per_point) * line_dirs_per_point, dim=1)  # (2N,)
                init_min = torch.full((num_pairs,), 1e10, device=device, dtype=proj_all.dtype)
                init_max = torch.full((num_pairs,), -1e10, device=device, dtype=proj_all.dtype)
                min_proj = torch.scatter_reduce(init_min, 0, pair_ids_per_point, proj_all, reduce='amin', include_self=False)
                max_proj = torch.scatter_reduce(init_max, 0, pair_ids_per_point, proj_all, reduce='amax', include_self=False)
                min_proj = torch.where(norm_valid_mask, min_proj, torch.zeros_like(min_proj))
                max_proj = torch.where(norm_valid_mask, max_proj, torch.zeros_like(max_proj))
                line_starts = p0 + min_proj.unsqueeze(1) * line_dirs  # (M, 3)
                line_ends = p0 + max_proj.unsqueeze(1) * line_dirs    # (M, 3)

                line2d_starts, _ = project_to_image_coords(line_starts, current_view)
                line2d_ends, _ = project_to_image_coords(line_ends, current_view)
                # (w,h)->(h,w)
                line2d_starts = line2d_starts[:, [1,0]]
                line2d_ends = line2d_ends[:, [1,0]]

                starts = line2d_starts[inverse_indices] # (N, 2)
                ends = line2d_ends[inverse_indices]     # (N, 2)
                dist_a = dist_to_line(point_pairs_a, starts, ends) # (N,)
                dist_b = dist_to_line(point_pairs_b, starts, ends) # (N,)
                dist_ab = (dist_a + dist_b)/2  # (N,)
                dist_ab_sq = dist_ab ** 2        # (N,)
                group_sum_ab_sq = torch.zeros(num_pairs, device=device).scatter_add_(0, inverse_indices, dist_ab_sq)
                group_mean_ab_sq = group_sum_ab_sq / counts.float()
                group_sum_ab = torch.zeros(num_pairs, device=device).scatter_add_(0, inverse_indices, dist_ab)
                group_mean_ab = group_sum_ab / counts.float()
                line_dist_ab_var = torch.clamp(group_mean_ab_sq - (group_mean_ab ** 2), min=0.0)


                scale = 50.0 
                pro_weight = torch.exp(-(group_mean_ab + line_dist_ab_var) / scale).detach()

                if norm_valid_mask.any():
                    project_loss_list.append(opt.project_loss_weight * (group_mean_ab * pro_weight)[norm_valid_mask].mean())
            

            if len(project_loss_list) > 0 and len(gaussians.cameras) > 0:
                project_loss = torch.stack(project_loss_list).mean()
                loss += project_loss
            else:
                project_loss = None
            

        loss.backward()
        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_image_for_log = 0.4 * image_loss.item() + 0.6 * ema_image_for_log
            ema_geo_normal_for_log = 0.4 * geometry_normal_loss.item() + 0.6 * ema_geo_normal_for_log if geometry_normal_loss is not None else ema_geo_normal_for_log
            ema_geo_depth_for_log = 0.4 * geometry_depth_loss.item() + 0.6 * ema_geo_depth_for_log if geometry_depth_loss is not None else ema_geo_depth_for_log
            ema_scale_for_log = 0.4 * scale_loss.item() + 0.6 * ema_scale_for_log if scale_loss is not None else ema_scale_for_log
            ema_project_loss_for_log = 0.4 * project_loss.item() + 0.6 * ema_project_loss_for_log if project_loss is not None else ema_project_loss_for_log
            if iteration % 10 == 0:
                num_points = len(gaussians.get_xyz)
                if not opt.disable_show_loss:
                    loss_dict = {
                        "Total_Loss": f"{ema_loss_for_log:.{5}f}",
                        "Img_Loss": f"{ema_image_for_log:.{5}f}",
                        "Proj_Loss": f"{ema_project_loss_for_log:.{5}f}",
                        "Depth_Loss": f"{ema_geo_depth_for_log:.{5}f}",
                        "Normal_Loss": f"{ema_geo_normal_for_log:.{5}f}",
                        "Scale_Loss": f"{ema_scale_for_log:.{5}f}",
                        "Points": f"{num_points}"
                    }
                else:
                    loss_dict = {
                        "Total_Loss": f"{ema_loss_for_log:.{5}f}",
                        "Points": f"{num_points}"
                    }
                progress_bar.set_postfix(loss_dict)
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            training_report(tb_writer, iteration,
                            image_loss,
                            geometry_normal_loss, geometry_depth_loss,
                            project_loss,
                            loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background))
                
            if (iteration % save_interval == 0) or (iteration > 3000 and iteration % 500 == 0):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            if iteration % 1000 == 0:
                gt_img_show = ((gt_image).permute(1,2,0).clamp(0,1)[:,:,[2,1,0]]*255).detach().cpu().numpy().astype(np.uint8)

                # rendered normal (global frame)
                view_normal = rendered_normal.permute(1,2,0) # (H, W, 3)
                view_normal = view_normal/(view_normal.norm(dim=-1, keepdim=True)+1.0e-8)
                view_normal_global = torch.matmul(view_normal, viewpoint_cam.world_view_transform[:3, :3].T)
                normal_show = (((view_normal_global+1.0)*0.5).clamp(0,1)*255).detach().cpu().numpy().astype(np.uint8)

                # plane id color map (for GT overlay) and plane normal map
                plane_params_np = gaussians.get_plane_parameters.detach().cpu().numpy()
                color_array = make_color_array(plane_params_np.shape[0])
                plane_map_np = gaussians.plane_maps[cam_id].cpu().numpy()
                pid_valid_mask = (plane_map_np != gaussians.dummy_id)
                plane_map_color = color_array[plane_map_np].astype(np.uint8)  # (H, W, 3)
                plane_map_color[~pid_valid_mask] = 0

                plane_normals_np = plane_params_np[:, :3]
                plane_normal_map = plane_normals_np[plane_map_np]  # (H, W, 3)
                plane_map_normal_show = (((plane_normal_map+1.0)*0.5).clip(0,1)[:,:,[2,1,0]]*255).astype(np.uint8)
                plane_map_normal_show[~pid_valid_mask] = 0

                # plane depth vs rendered depth, shared normalization
                plane_map_depth = gaussians.render_plane_depth_by_view(cam_id)
                plane_map_depth_np = plane_map_depth.detach().cpu().numpy()
                depth_mask_np = plane_map_depth_np > 0
                plane_map_depth_np[~depth_mask_np] = 0.0
                depth_np = rendered_depth.squeeze().detach().cpu().numpy()
                depth_max = max(plane_map_depth_np.max(), depth_np.max())
                depth_min = min(plane_map_depth_np.min(), depth_np.min())

                plane_map_depth_i = (plane_map_depth_np - depth_min) / (depth_max - depth_min + 1e-20)
                plane_map_depth_i = (plane_map_depth_i * 255).clip(0, 255).astype(np.uint8)
                plane_map_depth_i[~depth_mask_np] = 0
                plane_map_depth_color = cv2.applyColorMap(plane_map_depth_i, cv2.COLORMAP_JET)

                depth_i = (depth_np - depth_min) / (depth_max - depth_min + 1e-20)
                depth_i = (depth_i * 255).clip(0, 255).astype(np.uint8)
                depth_color = cv2.applyColorMap(depth_i, cv2.COLORMAP_JET)

                alpha = 0.4
                gt_vis_plane_map = cv2.addWeighted(gt_img_show, 1 - alpha, plane_map_color, alpha, 0)

                row0 = np.concatenate([gt_img_show, normal_show, depth_color], axis=1)
                row1 = np.concatenate([gt_vis_plane_map, plane_map_normal_show, plane_map_depth_color], axis=1)
                image_to_show = np.concatenate([row0, row1], axis=0)
                cv2.imwrite(os.path.join(debug_path, "%05d"%iteration + "_" + viewpoint_cam.image_name + ".jpg"), image_to_show)

            if iteration == 2000:
                run_plane_processing(iteration, bg)

            if iteration == 4000:
                run_plane_processing(iteration, bg, extra_no_dist_filter_merge=True)


            # Reset scales and opacity after plane processing
            if (iteration == 2000 or iteration == 4000):
                print("\n[ITER {}] Resetting Scales and Opacity".format(iteration))
                gaussians.reset_scaling()
                gaussians.reset_opacity()

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

            if iteration in checkpoint_iterations:
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")
    
    torch.cuda.empty_cache()

def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])


    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, iteration,
                    image_loss,
                    geometry_normal_loss, geometry_depth_loss,
                    project_loss,
                    loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/image_loss', image_loss.item(), iteration)
        if geometry_normal_loss is not None:
            tb_writer.add_scalar('train_loss_patches/geometry_normal_loss', geometry_normal_loss.item(), iteration)
        if geometry_depth_loss is not None:
            tb_writer.add_scalar('train_loss_patches/geometry_depth_loss', geometry_depth_loss.item(), iteration)
        if project_loss is not None:
            tb_writer.add_scalar('train_loss_patches/project_loss', project_loss.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # Report test and samples of training set
    if iteration % 1000 == 0:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                print("\n[ITER {}] render {} cameras".format(iteration, len(config['cameras'])))                                            
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    out = renderFunc(viewpoint, scene.gaussians, *renderArgs)
                    image = out["render"]
                    image = torch.clamp(image, 0.0, 1.0)
                    gt_image, _ = viewpoint.get_image()
                    gt_image = torch.clamp(gt_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and (idx < 5):
                        if iteration == 1000:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)
        torch.cuda.empty_cache()

if __name__ == "__main__":
    torch.set_num_threads(8)
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser) 
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6007)
    parser.add_argument('--debug_from', type=int, default=-100)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[3_000, 6_000, 9_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[3_000, 6_000, 9_000])
    parser.add_argument("--save_interval", type=int, default=1000)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.save_interval, args.checkpoint_iterations, args.start_checkpoint, args.debug_from)

    # All done
    print("\nTraining complete.")
