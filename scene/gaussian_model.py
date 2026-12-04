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
import numpy as np
import cv2
import matplotlib.pyplot as plt

from utils.general_utils import *
from torch import nn
import os
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import *
from utils.visualize_utils import *
from utils.segment2D_utils import extract_ordered_boundary, extract_all_ordered_boundaries_simple, extract_all_ordered_boundaries
import open3d as o3d
from utils.plane_utils import *
from scipy.spatial.transform import Rotation as R
from collections import defaultdict
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import AgglomerativeClustering


class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm

        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize

    def __init__(self, sh_degree : int, opt=None):
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree  
        self._xyz = torch.empty(0)
        self._knn_f = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self._vertices = torch.empty(0)
        self._indices = torch.empty(0)                  # [3, F], each face has three vertex indices
        self._offset = torch.empty(0)
        self.optimizer = None
        self.spatial_lr_scale = 0
        self.knn_dists = None
        self.knn_idx = None
        self.setup_functions()
        self.fix_xyz = False
        self.fix_rot = False
        self.optimize_plane_params = True
        self.boundary_mask = torch.empty(0)
        self.plane_matrix = None                        # don't require grad, NxN matrix(0: no relation, 1: can merge, 2: is neighbor)
        self.boundary_neighbor_index_map = None

        self.init_labels = None     # (num_images, H, W), each pixel has an initial sam label, no background
        self.plane_maps = None      # (num_images, H, W), each pixel has a plane label, 0...N
        self.plane_labels = None    # (num_images, num_uvs), each sampled uv point has a plane label, 0...N
        self.sampled_uvs = None     # (num_uvs, 2), each image has the same sampled uv points
        self.valid_mask = None      # (num_images*num_uvs), each GS has a valid mask
        self.cameras = None
        self.sample_scale = 8
        self.dummy_id = -1

        self.plane_origins = torch.empty(0)
        self.plane_rotations = torch.empty(0)
        self.plane_scales = torch.empty(0)
        self.plane_ds = torch.empty(0)
        self._uv_coords = torch.empty(0)

        self.all_topology_pairs = []  # list of view_topology_pairs, view_topology_pairs is a list of (pixel1, pixel2) in this view

        if opt is not None:
            self.fix_xyz = opt.fix_xyz
            self.fix_rot = opt.fix_rot
            self.optimize_plane_params = opt.optimize_plane_params
            self.training_args = opt

    def capture(self):
        return (
            self.active_sh_degree,
            self._xyz,
            self._knn_f,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
        )

    def restore(self, model_args, training_args):
        (self.active_sh_degree, 
        self._xyz, 
        self._knn_f,
        self._features_dc, 
        self._features_rest,
        self._scaling, 
        self._rotation, 
        self._opacity,
        opt_dict,
        self.spatial_lr_scale,
        ) = model_args
        self.training_setup(training_args)
        self.optimizer.load_state_dict(opt_dict)

#get gaussians attributes

    @property
    def get_scaling(self):
        scaling = self.scaling_activation(self._scaling)
        return scaling

    @property
    def get_rotation(self):
        rotation = self.rotation_activation(self._rotation)
        return rotation

    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)

    @property
    def get_opacity(self):
        opacity = self.opacity_activation(self._opacity)
        return opacity

    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    @property
    def get_xyz(self):
        uvs = self.sampled_uvs                                  # (num_uvs, 2)
        uvs_plane_params, _ = self.get_xyz_plane_parameters     # (num_images, num_uvs, 4)
        xyz, valid_mask = batch_reproject_to_world_coords_with_real_depth(uvs, uvs_plane_params, self.cameras) # [num_images, num_uvs, 3]
        xyz = xyz.reshape(-1, 3)                                # (num_images*num_uvs, 3)
        #self.valid_mask = valid_mask.reshape(-1)                # (num_images*num_uvs,)
        self.valid_mask = valid_mask.reshape(-1) & (self.plane_labels.reshape(-1) != self.dummy_id)
        return xyz

    @property
    def get_xyz_plane_parameters(self):
        plane_parameters = self.get_plane_parameters           # (num_planes, 4), to be optimized
        plane_indices = self.plane_labels                      # (num_images, num_uvs)
        uvs_plane_params = plane_parameters[plane_indices]     # (num_images, num_uvs, 4)
        xyz_plane_params = uvs_plane_params.reshape(-1, 4)     # (num_images*num_uvs, 4)
        return uvs_plane_params, xyz_plane_params

    def get_all_uvs_indices(self, scale=4):
        plane_indices = self.plane_maps                                         # (num_images, H, W)
        plane_indices = plane_indices[:, ::scale, ::scale]                      # (num_images, H/scale, W/scale)
        plane_indices = plane_indices.reshape(plane_indices.shape[0], -1)       # (num_images, H/scale * W/scale)
        uvs_plane_indices = plane_indices.reshape(-1)                           # (num_images * H/scale * W/scale)
        return plane_indices, uvs_plane_indices   

    def get_all_plane_parameters(self, scale=4):
        plane_parameters = self.get_plane_parameters                # (num_planes, 4), to be optimized
        plane_indices, _ = self.get_all_uvs_indices(scale=scale)    # (num_images, H/scale * W/scale)
        uvs_plane_params = plane_parameters[plane_indices]          # (num_images, H/scale * W/scale, 4)
        xyz_plane_params = uvs_plane_params.reshape(-1, 4)          # (num_images * H/scale * W/scale, 4)
        return uvs_plane_params, xyz_plane_params

    def get_all_points(self, scale=4):
        H = self.plane_maps.shape[1]
        W = self.plane_maps.shape[2]
        uvs = sample_coordinates(H,W,scale)                                 # (H/scale * W/scale, 2)
        uvs_plane_params, _ = self.get_all_plane_parameters(scale=scale)    # (num_images, H/scale * W/scale, 4)
        xyz, valid_mask = batch_reproject_to_world_coords_with_real_depth(uvs, uvs_plane_params, self.cameras) # [num_images, H/scale * W/scale, 3]
        xyz = xyz.reshape(-1, 3)                                            # (num_images * H/scale * W/scale, 3)
        valid_mask = valid_mask.reshape(-1)                                 # (num_images * H/scale * W/scale,)
        valid_mask = valid_mask & (self.plane_maps[:, ::scale, ::scale].reshape(-1) != self.dummy_id)  # (num_images * H/scale * W/scale,)
        return xyz, valid_mask

    def get_view_uvs_indices(self, cam_id, scale=1):
        plane_indices = self.plane_maps[cam_id]                 # (H, W)
        plane_indices = plane_indices[::scale, ::scale]         # (H/scale, W/scale)
        uvs_plane_indices = plane_indices.reshape(-1)           # (H/scale * W/scale)
        return plane_indices, uvs_plane_indices

    def get_view_plane_parameters(self, cam_id, scale=1):
        plane_parameters = self.get_plane_parameters                        # (num_planes, 4), to be optimized
        plane_indices, _ = self.get_view_uvs_indices(cam_id, scale=scale)   # (H/scale, W/scale)
        uvs_plane_params = plane_parameters[plane_indices]                  # (H/scale, W/scale, 4)
        xyz_plane_params = uvs_plane_params.reshape(-1, 4)                  # (H/scale * W/scale, 4)
        return uvs_plane_params, xyz_plane_params

    def get_view_points(self, cam_id, scale=1):
        H = self.plane_maps.shape[1]
        W = self.plane_maps.shape[2]
        uvs = sample_coordinates(H,W,scale)                                                                         # (H/scale * W/scale, 2)      
        _, xyz_plane_params = self.get_view_plane_parameters(cam_id, scale=scale)                                   # (H/scale * W/scale, 4)
        xyz, valid_mask = reproject_to_world_coords_with_real_depth(uvs, xyz_plane_params, self.cameras[cam_id])    # [H/scale * W/scale, 3]
        valid_mask = valid_mask & (self.plane_maps[cam_id, ::scale, ::scale].reshape(-1) != self.dummy_id)          # (H/scale * W/scale,)
        return xyz, valid_mask

    @property
    def get_plane_parameters(self):
        rot_matrices = quaternion_to_matrix(self.get_plane_rotation)
        normals = rot_matrices[:, :, 2]
        d = self.plane_ds
        plane_parameters = torch.cat([normals, d], dim=1)
        return plane_parameters

    def set_plane_parameters(self, plane_params):
        plane_normals = plane_params[:, :3] # (num_planes, 3)
        norms = torch.norm(plane_normals, dim=-1)   # (N,)
        has_zero = torch.any(norms == 0)            # bool tensor
        if has_zero:
            print("Warning: zero plane normal found!")
        if torch.isnan(plane_normals).any():
            print("Warning: nan plane normal found!")
        plane_ds = plane_params[:, 3:4] # (num_planes, 1)
        norm = torch.norm(plane_normals, dim=1, keepdim=True)
        plane_normals = plane_normals / (norm+1e-8)
        plane_ds = plane_ds / (norm+1e-8)
        rot_matrices, tangents, bitangents = set_rotation_matrix_from_normal(plane_normals)
        quaternions = R.from_matrix(rot_matrices.detach().cpu().numpy()).as_quat()
        quaternions = np.roll(quaternions, shift=1, axis=1)
        quaternions = torch.tensor(quaternions).float().cuda()
        return quaternions, plane_ds

    @property
    def get_plane_rotation(self):
        return self.rotation_activation(self.plane_rotations)

    def get_smallest_axis(self, return_idx=False):
        rotation_matrices = self.get_rotation_matrix()
        smallest_axis_idx = self.get_scaling.min(dim=-1)[1][..., None, None].expand(-1, 3, -1)
        smallest_axis = rotation_matrices.gather(2, smallest_axis_idx)
        if return_idx:
            return smallest_axis.squeeze(dim=2), smallest_axis_idx[..., 0, 0]
        return smallest_axis.squeeze(dim=2)

    def get_normal(self, view_cam):
        normal_global = self.get_smallest_axis()
        gaussian_to_cam_global = view_cam.camera_center - self.get_xyz
        neg_mask = (normal_global * gaussian_to_cam_global).sum(-1) < 0.0
        normal_global[neg_mask] = -normal_global[neg_mask]
        return normal_global

    def get_rotation_matrix(self):
        return quaternion_to_matrix(self.get_rotation)

    def initialize_plane_anchored_gaussians(
            self, 
            init_dir: str,
            spatial_lr_scale: float,
            sample_scale: int,
            save_planes_path=None):
        self.spatial_lr_scale = spatial_lr_scale
        self.sample_scale = sample_scale
        views = self.cameras
        gt_image, _ = views[0].get_image()
        H, W = gt_image.shape[-2:]
        input_dir = os.path.join(init_dir, "sam_mask")

        # compute plane parameters
        plane_params = torch.from_numpy(np.load(f"{input_dir}/all_plane_params.npy")).to("cuda") # (num_planes, 4)
        dummy_plane = torch.tensor([[0.0, 0.0, 1.0, 0.0]]).float().cuda()  # background plane
        plane_parameters_pad = torch.cat([plane_params, dummy_plane], dim=0)  # (num_planes+1, 4)
        self.dummy_id = plane_params.shape[0]
        quaternions, plane_ds = self.set_plane_parameters(plane_parameters_pad)
        self.plane_rotations = nn.Parameter(quaternions, requires_grad=True)
        self.plane_ds = nn.Parameter(plane_ds, requires_grad=True)

        # Step 1: read SAM masks (num_images, H, W) and init planes (num_images, H, W)
        init_labels = []
        for view in views:
            image_prefix = view.image_name
            init_label = torch.from_numpy(np.load(f"{input_dir}/{image_prefix}_sam_label.npy")).to("cuda")# no background, start from 0
            init_labels.append(init_label)
        init_labels = torch.stack(init_labels, dim=0)  # (num_images, H, W)
        self.init_labels = init_labels

        # Step 2: 
        # sample masks sampled_uvs, plane_labels
        sampled_uvs = sample_coordinates(H, W, scale=sample_scale)
        plane_labels = []
        plane_maps = []
        for view in views:
            image_prefix = view.image_name
            plane_map = torch.from_numpy(np.load(f"{input_dir}/{image_prefix}_plane_label.npy")).to("cuda") # has -1
            plane_map[plane_map < 0] = self.dummy_id  # set background to dummy plane
            plane_label = plane_map[sampled_uvs[:,0], sampled_uvs[:,1]]
            plane_labels.append(plane_label)
            plane_maps.append(plane_map)

        plane_labels = torch.stack(plane_labels, dim=0)
        plane_maps = torch.stack(plane_maps, dim=0)  # (num_images, H, W)
        self.plane_maps = plane_maps                 # (num_images, H, W)
        self.plane_labels = plane_labels             # (num_images, num_uvs)
        self.sampled_uvs = sampled_uvs               # (num_uvs, 2)

        # Step 4: set gaussian params, based on each mask sampled uvs
        # each gaussian should know from which image and which uv
        xyz = self.get_xyz # (num_images*num_uvs, 3)
        colors = []
        for view in views:
            image_prefix = view.image_name
            gt_image, _ = view.get_image()
            color = gt_image[:, sampled_uvs[:,0], sampled_uvs[:,1]].transpose(0,1) # (num_uvs, 3)
            colors.append(color)
        colors = torch.cat(colors, dim=0) # (num_images*num_uvs, 3)
        uvs_plane_params, xyz_plane_params = self.get_xyz_plane_parameters 
        xyz_plane_normals = xyz_plane_params[:,:3] # (num_images*num_uvs, 3)
        self.initialize_gaussians(xyz, colors, xyz_plane_normals)

        self.compute_topology_pairs()

        # Step 5: set optimization tensors
        self.training_setup(self.training_args)

    def initialize_gaussians(self, xyzs, colors, plane_normals):
        """
        Initialize Gaussian positions, colors, normals, rotations, scales, and opacity.

        Args:
            xyzs: Point coordinates with shape ``(N, 3)``.
            colors: RGB colors with shape ``(N, 3)``.
            plane_normals: Per-point plane normals with shape ``(N, 3)``.
        """
        fused_point_cloud = xyzs
        fused_color = RGB2SH(colors.float().cuda())
        fused_normal = plane_normals

        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0] = fused_color
        features[:, 3:, 1:] = 0.0

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist = torch.sqrt(torch.clamp_min(distCUDA2(fused_point_cloud.float().cuda()), 1e-7))
        scales = torch.log(dist)[..., None].repeat(1, 3)
        if torch.all(fused_normal.norm(dim=1) > 1e-8):
            scales[:, 2] *= 2

        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1
        if torch.all(fused_normal.norm(dim=1) > 1e-8):
            rot_matrices, tangents, bitangents = set_rotation_matrix_from_normal(fused_normal)
            quaternions = R.from_matrix(rot_matrices.detach().cpu().numpy()).as_quat()
            quaternions = np.roll(quaternions, shift=1, axis=1)
            rots = torch.tensor(quaternions).float().cuda()

        opacities = inverse_sigmoid(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        knn_f = torch.randn((fused_point_cloud.shape[0], 6)).float().cuda()

        self._knn_f = nn.Parameter(knn_f.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(not self.fix_rot))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))

    def merge_planes(self, merge_threshold, normal_threshold, iou_threshold=0.5,
                          is_merge_iou=True, dist_filter=True, output_dir=None, merge_matrix=None):
        print(f"Number of planes before merge: {self.get_plane_parameters.shape[0]}")

        # Step 1: compute plane merge relations
        if merge_matrix is None:
            self.update_plane_merge_matrix(merge_threshold, normal_threshold, iou_threshold=iou_threshold,
                                                is_merge_iou=is_merge_iou, dist_filter=dist_filter)
            merge_matrix = self.plane_matrix         # (num_planes, num_planes)
        device = merge_matrix.device
        num_planes = merge_matrix.shape[0]
        merge_matrix = merge_matrix + torch.eye(num_planes, device=device)
        merge_matrix = merge_matrix.to(torch.int8)

        # Step 2: update self.plane_rotations & self.plane_ds & self.plane_maps
        plane_params = self.get_plane_parameters # (num_planes, 4)
        merge_matrix_np = merge_matrix.cpu().numpy()
        graph = csr_matrix(merge_matrix_np)
        num_components, labels = connected_components(csgraph=graph, directed=False, return_labels=True)
        old2new = torch.tensor(labels, dtype=torch.long, device=device)     # old2new: (num_planes,) 

        updated_plane_params, old2new = self.update_plane_parameters(old2new)
        quaternions, plane_ds = self.set_plane_parameters(updated_plane_params)
        self.plane_rotations = self.replace_tensor_to_optimizer(quaternions, "plane_rotations")["plane_rotations"]
        self.plane_ds = self.replace_tensor_to_optimizer(plane_ds, "plane_ds")["plane_ds"]
        updated_plane_maps = old2new[self.plane_maps] # (num_images, H, W)
        self.plane_maps = updated_plane_maps  # (num_images, H, W)
        self.dummy_id = old2new[self.dummy_id].item()

        # Step 3: update self.plane_labels (num_images, num_uvs)
        self.plane_labels = self.plane_maps[torch.arange(self.plane_maps.shape[0])[:, None],
                               self.sampled_uvs[:, 0][None, :],
                               self.sampled_uvs[:, 1][None, :]]

        # update topology_pairs
        self.compute_topology_pairs(output_dir=None)

        if output_dir is not None:
            self.save_ply(output_dir)
            self.save_plane_map(output_dir)
        num_merged_planes = updated_plane_params.shape[0]
        print(f"Number of planes after merge: {num_merged_planes}")
        pass

    def update_plane_merge_matrix(self, merge_threshold, normal_threshold, iou_threshold=0.5,
                                       is_merge_iou=True, dist_filter=True):
        plane_parameters = self.get_plane_parameters        # (P, 4)
        plane_normals = plane_parameters[:, :3]             # (P, 3)
        plane_ds = plane_parameters[:, 3]                   # (P,)
        num_planes = plane_parameters.shape[0]
        device = plane_parameters.device
        _, uvs_plane_indices = self.get_all_uvs_indices()     # (num_images * H/scale * W/scale,)
        all_uvs_points, _ = self.get_all_points()             # (num_images * H/scale * W/scale, 3)

        valid_num_planes = num_planes - 1
        valid_mask = uvs_plane_indices != self.dummy_id
        uvs_plane_indices = uvs_plane_indices[valid_mask]
        all_uvs_points = all_uvs_points[valid_mask]
        plane_parameters = plane_parameters[:-1]
        plane_normals = plane_normals[:-1]
        plane_ds = plane_ds[:-1]
        merge_matrix = torch.zeros((valid_num_planes, valid_num_planes), dtype=torch.bool, device="cuda")

        normals_norm = torch.linalg.norm(plane_normals, dim=1).clamp_min(1e-8)  # (P,)
        normals_normed = plane_normals / normals_norm.unsqueeze(1)              
        sim = torch.matmul(normals_normed, normals_normed.t())  # (P, P)

        dist_matrix = (1.0 - sim).clamp(min=0).cpu().numpy()

        del sim
        torch.cuda.empty_cache()
        threshold = 1.0 - normal_threshold  # 0.25
        clusterer = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=threshold,
            metric='precomputed',
            linkage='complete'
        )
        labels = clusterer.fit_predict(dist_matrix)
        labels_tensor = torch.from_numpy(labels).to(device)
        normal_cond = labels_tensor.unsqueeze(1) == labels_tensor.unsqueeze(0)

        counts = torch.bincount(uvs_plane_indices, minlength=valid_num_planes).to(device).unsqueeze(1)  # (P,1)
        counts_safe = counts.clone()
        counts_safe[counts_safe == 0] = 1
        count_mask = counts_safe.squeeze(1) > 1  # (P,)
        count_mask = count_mask.unsqueeze(1) & count_mask.unsqueeze(0)  # (P,P)

        if dist_filter:
            plane_center = torch.zeros((valid_num_planes, 3), device=device)
            plane_center.index_add_(0, uvs_plane_indices, all_uvs_points)  # (P, 3)
            plane_center = plane_center / counts_safe  # (P, 3)
            dot_sum = torch.matmul(plane_center, plane_normals.t())  # (P, P)
            planes_mean_dist = torch.abs(dot_sum + plane_ds.unsqueeze(0))  # (P, P)
            dist_sym = torch.minimum(planes_mean_dist, planes_mean_dist.t())
            dist_matrix = dist_sym.cpu().numpy()
            del planes_mean_dist
            torch.cuda.empty_cache()

            clusterer = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=1.0,
                metric='precomputed',
                linkage='complete'
            )
            labels = clusterer.fit_predict(dist_matrix)
            labels_tensor = torch.from_numpy(labels).to(device)
            cond_dist = labels_tensor.unsqueeze(1) == labels_tensor.unsqueeze(0)
            del dot_sum
            torch.cuda.empty_cache()
        else:
            cond_dist = torch.ones_like(normal_cond)

        merge_matrix = (normal_cond & cond_dist & count_mask)
        merge_matrix.fill_diagonal_(False)
        merge_matrix = merge_matrix | merge_matrix.t()

        if not is_merge_iou:
            valid_num_planes = merge_matrix.shape[0]
            for i in range(valid_num_planes):
                for j in range(i + 1, valid_num_planes):
                    if merge_matrix[i, j] == 1:
                        p1 = all_uvs_points[uvs_plane_indices == i]
                        p2 = all_uvs_points[uvs_plane_indices == j]
                        plane1 = plane_parameters[i]
                        plane2 = plane_parameters[j]
                        if not can_merge_neighbor(plane1, p1, plane2, p2, 
                                             merge_threshold=merge_threshold, 
                                             nei_threshold=5): 
                            merge_matrix[i, j] = 0
                            merge_matrix[j, i] = 0

        if is_merge_iou:
            candidates = (merge_matrix == 1).nonzero(as_tuple=False)  # shape (M, 2)
            from tqdm import tqdm
            print(f"Processing {len(candidates)} merge candidates...")

            # sort plane indices by counts descending, and process larger planes first
            plane_counts = counts_safe.squeeze(1)  # (P,)
            plane_order = torch.argsort(plane_counts, descending=True)  # (P,)
            visited = torch.zeros((valid_num_planes,), dtype=torch.bool, device=device)
            pbar = tqdm(plane_order.tolist(), desc="Merge IoU")
            merge_matrix = torch.zeros((valid_num_planes, valid_num_planes), dtype=torch.bool, device="cuda")
            for i in pbar:
                if visited[i]:
                    continue
                merge_partners = candidates[candidates[:,0] == i][:,1]
                plane1 = plane_parameters[i]
                s1 = (uvs_plane_indices == i)
                p1 = all_uvs_points[s1]
                for j in merge_partners.tolist():
                    if visited[j]:
                        continue
                    plane2 = plane_parameters[j]
                    s2 = (uvs_plane_indices == j)
                    p2 = all_uvs_points[s2]
                    if can_merge_iou(plane1, p1, plane2, p2, 
                                    merge_threshold=merge_threshold,
                                    iou_threshold=iou_threshold): 
                        visited[j] = True
                        merge_matrix[i, j] = 1
                        merge_matrix[j, i] = 1

        self.plane_matrix = torch.zeros((num_planes, num_planes), dtype=torch.bool, device="cuda")
        self.plane_matrix[:-1, :-1] = merge_matrix

        # Clean up local variables to free memory for subsequent steps
        del plane_parameters, plane_normals, plane_ds
        del all_uvs_points, uvs_plane_indices
        # delete potential variables inside is_merge_iou block (safely)
        try: del sorted_points, sorted_plane_indices
        except: pass
        try: del plane_start_map, candidates
        except: pass
        torch.cuda.empty_cache()

    def merge_floor_ceiling(self, floor_threshold=0.1, ceiling_threshold=0.1, output_dir=None):
        plane_parameters = self.get_plane_parameters        # (P, 4)
        plane_normals = plane_parameters[:, :3]             # (P, 3)
        plane_ds = plane_parameters[:, 3]                   # (P,)
        num_planes = plane_parameters.shape[0]
        device = plane_parameters.device
        _, uvs_plane_indices = self.get_all_uvs_indices()     # (num_images * H/scale * W/scale,)
        all_uvs_points, _ = self.get_all_points()             # (num_images * H/scale * W/scale, 3)

        valid_num_planes = num_planes - 1
        valid_mask = uvs_plane_indices != self.dummy_id
        uvs_plane_indices = uvs_plane_indices[valid_mask]
        all_uvs_points = all_uvs_points[valid_mask]
        plane_parameters = plane_parameters[:-1]
        plane_normals = plane_normals[:-1]
        plane_ds = plane_ds[:-1]
        merge_matrix = torch.zeros((valid_num_planes, valid_num_planes), dtype=torch.bool, device="cuda")

        counts = torch.bincount(uvs_plane_indices, minlength=valid_num_planes).to(device).unsqueeze(1)  # (P,1)
        counts_safe = counts.clone()
        counts_safe[counts_safe == 0] = 1
        count_mask = counts_safe.squeeze(1) > 1  # (P,)
        count_mask = count_mask.unsqueeze(1) & count_mask.unsqueeze(0)  # (P,P)

        plane_center = torch.zeros((valid_num_planes, 3), device=device)
        plane_center.index_add_(0, uvs_plane_indices, all_uvs_points)  # (P, 3)
        plane_center = plane_center / counts_safe  # (P, 3)
        plane_z_min = plane_center[:, 2].min()
        plane_z_max = plane_center[:, 2].max()

        floor_normal = torch.tensor([0.0, 0.0, 1.0], device=device)
        ceiling_normal = torch.tensor([0.0, 0.0, -1.0], device=device)
        floor_normal_sim = torch.matmul(plane_normals, floor_normal)  # (P,)
        ceiling_normal_sim = torch.matmul(plane_normals, ceiling_normal)  # (P,)
        floor_mask = (floor_normal_sim > 0.7) & (plane_center[:, 2] < plane_z_min + floor_threshold)  # (P,)
        ceiling_mask = (ceiling_normal_sim > 0.7) & (plane_center[:, 2] > plane_z_max - ceiling_threshold)  # (P,)

        floor_clique = floor_mask.unsqueeze(1) & floor_mask.unsqueeze(0)
        merge_matrix[floor_clique] = 1
        ceiling_clique = ceiling_mask.unsqueeze(1) & ceiling_mask.unsqueeze(0)
        merge_matrix[ceiling_clique] = 1

        self.plane_matrix = torch.zeros((num_planes, num_planes), dtype=torch.bool, device="cuda")
        self.plane_matrix[:-1, :-1] = merge_matrix

        # ---- Update plane parameters and plane maps ----
        merge_matrix = self.plane_matrix         # (num_planes, num_planes)
        device = merge_matrix.device
        num_planes = merge_matrix.shape[0]
        merge_matrix = merge_matrix + torch.eye(num_planes, device=device)
        merge_matrix = merge_matrix.to(torch.int8)

        # Step 2: update self.plane_rotations & self.plane_ds & self.plane_maps
        plane_params = self.get_plane_parameters # (num_planes, 4)
        merge_matrix_np = merge_matrix.cpu().numpy()
        graph = csr_matrix(merge_matrix_np)
        num_components, labels = connected_components(csgraph=graph, directed=False, return_labels=True)
        old2new = torch.tensor(labels, dtype=torch.long, device=device)     # old2new: (num_planes,) 

        updated_plane_params, old2new = self.update_plane_parameters(old2new)
        quaternions, plane_ds = self.set_plane_parameters(updated_plane_params)
        self.plane_rotations = self.replace_tensor_to_optimizer(quaternions, "plane_rotations")["plane_rotations"]
        self.plane_ds = self.replace_tensor_to_optimizer(plane_ds, "plane_ds")["plane_ds"]
        updated_plane_maps = old2new[self.plane_maps] # (num_images, H, W)
        self.plane_maps = updated_plane_maps  # (num_images, H, W)
        self.dummy_id = old2new[self.dummy_id].item()

        # Step 3: update self.plane_labels (num_images, num_uvs)
        self.plane_labels = self.plane_maps[torch.arange(self.plane_maps.shape[0])[:, None],
                               self.sampled_uvs[:, 0][None, :],
                               self.sampled_uvs[:, 1][None, :]]

        # update topology_pairs
        self.compute_topology_pairs(output_dir=None)

        if output_dir is not None:
            self.save_ply(output_dir)
            self.save_plane_map(output_dir)
        num_merged_planes = updated_plane_params.shape[0]
        print(f"Number of planes after merge: {num_merged_planes}")
        pass

    def update_plane_parameters(self, old2new, max_error = 0.1, output_dir = None):
        all_xyz_points, _ = self.get_all_points()                   # (num_images * H/scale * W/scale, 3)
        _, xyz_plane_parameters = self.get_all_plane_parameters()   # (num_images * H/scale * W/scale, 4)
        all_xyz_normals = xyz_plane_parameters[:, :3]               # (num_images * H/scale * W/scale, 3)
        _, xyz_plane_indices = self.get_all_uvs_indices()           # (num_images * H/scale * W/scale,)

        device = xyz_plane_indices.device
        old2new = old2new.to(device)
        point_new_pids = old2new[xyz_plane_indices]                 # (num_images*num_uvs,)
        new_num = int(point_new_pids.max().item() + 1)
        orig_plane_parameter = self.get_plane_parameters            # (old_num, 4)

        # Compute new plane parameters (new_num, 4)
        N = all_xyz_points.shape[0]
        chunk_size = 200000 # Process in chunks to reduce peak memory
        sum_normals = torch.zeros((new_num, 3), device=device, dtype=all_xyz_normals.dtype)
        counts = torch.zeros((new_num,), device=device, dtype=all_xyz_normals.dtype)
        # 1. Chunked sum_normals accumulation
        for i in range(0, N, chunk_size):
            end = min(i + chunk_size, N)
            idx_chunk = point_new_pids[i:end]
            norm_chunk = all_xyz_normals[i:end]
            ones_chunk = torch.ones_like(idx_chunk, dtype=counts.dtype)
            sum_normals.index_add_(0, idx_chunk, norm_chunk)
            counts.index_add_(0, idx_chunk, ones_chunk)

        nonzero_mask = counts > 0
        counts_clamped = counts.clone()
        counts_clamped[~nonzero_mask] = 1.0
        avg_normals = sum_normals / counts_clamped[:, None]         # (new_num, 3)
        norms = torch.norm(avg_normals, dim=1, keepdim=True)
        norms_clamped = norms.clone()
        norms_clamped[norms_clamped == 0] = 1.0
        avg_normals_normalized = avg_normals / norms_clamped        # (new_num, 3)

        # 2. Chunked sum_dot
        sum_dot = torch.zeros((new_num,), device=device, dtype=all_xyz_points.dtype)
        for i in range(0, N, chunk_size):
            end = min(i + chunk_size, N)
            idx_chunk = point_new_pids[i:end]
            pts_chunk = all_xyz_points[i:end]
            chunk_plane_normals = avg_normals_normalized[idx_chunk] # (chunk, 3)
            chunk_dot = (pts_chunk * chunk_plane_normals).sum(dim=1) # (chunk,)
            sum_dot.index_add_(0, idx_chunk, chunk_dot)

        mean_dot = sum_dot / counts_clamped
        d_vals = -mean_dot                                          # (new_num,)
        updated_plane_params = torch.cat([avg_normals_normalized, d_vals.unsqueeze(1)], dim=1)  # (new_num, 4)

        if (~nonzero_mask).any():
            print(f"Warning: {(~nonzero_mask).sum()} planes have no points!")
            zero_new_ids = torch.nonzero(~nonzero_mask, as_tuple=False).squeeze(1)  # (B,)
            for new_pid in zero_new_ids:
                corresponding_old_ids = torch.nonzero(old2new == new_pid, as_tuple=False).squeeze(1)
                if corresponding_old_ids.shape[0] == 0:
                    print(f"Error: new plane id {new_pid} has NO corresponding old plane ids!")
                    continue
                if corresponding_old_ids.shape[0] != 1:
                    print(f"Error: new plane id {new_pid} has multiple corresponding old plane ids but no points!")
                old_id = corresponding_old_ids[0]
                updated_plane_params[new_pid] = orig_plane_parameter[old_id]

        if output_dir is not None:
            os.makedirs(output_dir, exist_ok=True)
            for new_pid in range(new_num):
                corresponding_old_ids = torch.nonzero(old2new == new_pid, as_tuple=False).squeeze(1)
                if corresponding_old_ids.shape[0] != 1:

                    pcd = o3d.geometry.PointCloud()
                    plane_points = all_xyz_points[torch.isin(xyz_plane_indices, corresponding_old_ids)]
                    plane_points_np = plane_points.detach().cpu().numpy()
                    pcd.points = o3d.utility.Vector3dVector(plane_points_np)
                    o3d.io.write_point_cloud(f"{output_dir}/merged_plane_{new_pid}_oldpts.ply", pcd)

                    pcd = o3d.geometry.PointCloud()
                    dists = (plane_points * updated_plane_params[new_pid, :3].unsqueeze(0)).sum(dim=1) + updated_plane_params[new_pid, 3]
                    project_points = plane_points - dists.unsqueeze(1) * updated_plane_params[new_pid, :3].unsqueeze(0)
                    project_points_np = project_points.detach().cpu().numpy()
                    pcd.points = o3d.utility.Vector3dVector(project_points_np)
                    o3d.io.write_point_cloud(f"{output_dir}/merged_plane_{new_pid}_newpts.ply", pcd)

        return updated_plane_params, old2new

    def training_setup(self, training_args):
        self.vertices_lr = training_args.position_lr_init * self.spatial_lr_scale
        l = [
            {'params': [self._knn_f], 'lr': 0.01, "name": "knn_f"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"}
        ]

        if not self.optimize_plane_params:
            l = [{'params': [self._vertices], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "vertices"}] + l

        if self.fix_rot:
            l[-1]['lr'] = 0.0

        if self.optimize_plane_params:
            self.uv_lr = training_args.uv_lr
            self.plane_lr = training_args.plane_lr
            l.append({'params': [self._uv_coords], 'lr': training_args.uv_lr, "name": "uv_coords"})
            l.append({'params': [self.plane_origins], 'lr': training_args.plane_lr, "name": "plane_origins"})
            l.append({'params': [self.plane_rotations], 'lr': training_args.plane_lr, "name": "plane_rotations"})
            l.append({'params': [self.plane_ds], 'lr': training_args.plane_lr, "name": "plane_ds"})
            if self.fix_xyz:
                for name in ["uv_coords", "plane_origins", "plane_rotations", "plane_ds"]:
                    for layer in l:
                        if layer["name"] == name:
                            layer["lr"] = 0.0

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)

    def update_learning_rate(self, iteration, update_from_iter):
        ''' Learning rate scheduling per step '''
        if not self.optimize_plane_params:
            for param_group in self.optimizer.param_groups:
                if param_group["name"] == "vertices":
                    if iteration == update_from_iter + 1:
                        lr = self.vertices_lr
                    else:
                        lr = self.xyz_scheduler_args(iteration)
                    param_group['lr'] = lr
        else:
            update_lr_name = ["uv_coords", "plane_origins", "plane_rotations", "plane_ds"]
            for param_group in self.optimizer.param_groups:
                if param_group["name"] in update_lr_name:
                    if param_group["name"] == "uv_coords":
                        lr = self.uv_lr
                    else:
                        lr = self.plane_lr
                    param_group['lr'] = lr

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l

    # Save Gaussian attributes in the standard 3DGS PLY representation.
    def save_ply(self, output_dir, save_debug=False):
        os.makedirs(output_dir, exist_ok=True)
        xyz = self.get_xyz.detach().cpu().numpy()
        normals = self.get_smallest_axis().detach().cpu().numpy()

        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous()
        opacities = self._opacity.detach()
        scale = self._scaling.detach()
        rotation = self._rotation.detach()

        f_dc = f_dc.cpu().numpy()
        f_rest = f_rest.cpu().numpy()
        opacities = opacities.cpu().numpy()
        scale = scale.cpu().numpy()
        rotation = rotation.cpu().numpy()

        colors=[]
        if self.plane_labels is not None:
            uvs_plane_indices = self.plane_labels                       # (num_images, num_uvs)
            uvs_plane_indices = uvs_plane_indices.reshape(-1)           # (num_images*num_uvs,)
            plane_indices = uvs_plane_indices.cpu().numpy()
            unique_planes = np.unique(plane_indices)
            np.random.seed(42)
            color_map = {plane: np.random.randint(0, 256, size=3, dtype=np.uint8) for plane in unique_planes}
            colors = np.array([color_map[plane] for plane in plane_indices], dtype=np.uint8)
            dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()] + [
                ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'), ('plane_idx', 'i4')]
        else:
            dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        if self.plane_labels is not None:
            uvs_plane_indices = self.plane_labels                           # (num_images, num_uvs)
            uvs_plane_indices = uvs_plane_indices.reshape(-1)               # (num_images*num_uvs,)
            plane_indices = uvs_plane_indices.cpu().numpy().reshape(-1,1)   # (num_images*num_uvs,1)
            attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation, colors, plane_indices), axis=1)
        else:
            attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(os.path.join(output_dir, "point_cloud.ply"))

        if not save_debug:
            return

        # Save valid points with their plane IDs for diagnostics.
        if self.plane_labels is not None:
            valid_mask = self.valid_mask.detach().cpu().numpy()
            dtype_full2 = [(attribute, 'f4') for attribute in ['x', 'y', 'z', 'nx', 'ny', 'nz']] + \
                        [('red', 'u1'), ('green', 'u1'), ('blue', 'u1'), ('plane_idx', 'i4')]
            elements2 = np.empty(xyz[valid_mask].shape[0], dtype=dtype_full2)
            attributes2 = np.concatenate((xyz[valid_mask], normals[valid_mask], colors[valid_mask], plane_indices[valid_mask]), axis=1)
            elements2[:] = list(map(tuple, attributes2))
            el2 = PlyElement.describe(elements2, 'vertex')
            PlyData([el2]).write(os.path.join(output_dir, "valid_plane_points.ply"))

    def save_plane_map(self, output_path, save_visualizations=False):
        plane_params = self.get_plane_parameters # (num_planes, 4)
        plane_maps = self.plane_maps # (num_images, H, W)
        output_dir = f"{output_path}/plane_maps"
        os.makedirs(output_dir, exist_ok=True)
        plane_params_np = plane_params.detach().cpu().numpy()
        if np.isnan(plane_params_np).any():
            print(f"Warning: plane_params contains {np.isnan(plane_params_np).sum()} nan values")
            print(f"Nan locations: {np.where(np.isnan(plane_params_np))}")
        np.save(f"{output_dir}/plane_params.npy", plane_params_np)

        if not save_visualizations:
            for camera, plane_map in zip(self.cameras, plane_maps):
                filename = f"{camera.image_name}_plane_map.npy"
                np.save(os.path.join(output_dir, filename), plane_map.cpu().numpy())
            return

        plane_normals_np = plane_params_np[:, :3]
        all_plane_points = []
        all_plane_colors = []
        all_plane_normals = []
        color_array = make_color_array(plane_params_np.shape[0])
        for cam_id, plane_map in enumerate(plane_maps):
            image_prefix = self.cameras[cam_id].image_name
            plane_map_np = plane_map.cpu().numpy()
            np.save(f"{output_dir}/{image_prefix}_plane_map.npy", plane_map_np)

            # vis plane map color
            H, W = plane_map_np.shape
            vis = np.zeros((H,W,3), dtype=np.uint8)
            valid_mask = (plane_map_np >= 0)
            if valid_mask.sum() == 0:
                print(f"Warning: No valid planes for view {image_prefix}!")
                continue
            for pid in np.unique(plane_map_np):
                if pid != self.dummy_id:
                    vis[plane_map_np == pid] = color_array[pid]
                else:
                    vis[plane_map_np == pid] = np.array([0,0,0], dtype=np.uint8)
            plt.imsave(f"{output_dir}/{image_prefix}_plane_map_color.png", vis)

            # vis view plane points
            _, uvs_pid = self.get_view_uvs_indices(cam_id, scale=4)                          # (num_uvs,)
            uvs_pid_np = uvs_pid.cpu().numpy()
            valid_mask = uvs_pid_np >=0
            uvs_plane_normals = plane_normals_np[uvs_pid_np]             # (num_uvs, 3)
            pts_world, _ = self.get_view_points(cam_id, scale=4)                    # (num_uvs, 3)
            pts_world_np = pts_world.detach().cpu().numpy()
            pts_color = np.zeros_like(pts_world_np)
            pts_color = color_array[uvs_pid_np] / 255.0

            pts_world_np = pts_world_np[valid_mask]
            pts_color = pts_color[valid_mask]
            uvs_plane_normals = uvs_plane_normals[valid_mask]

            all_plane_points.append(pts_world_np)
            all_plane_colors.append(pts_color)
            all_plane_normals.append(uvs_plane_normals)

        all_plane_points = np.concatenate(all_plane_points, axis=0)
        all_plane_colors = np.concatenate(all_plane_colors, axis=0)
        all_plane_normals = np.concatenate(all_plane_normals, axis=0)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(all_plane_points)
        pcd.colors = o3d.utility.Vector3dVector(all_plane_colors)
        pcd.normals = o3d.utility.Vector3dVector(all_plane_normals)
        o3d.io.write_point_cloud(f"{output_dir}/all_planes_points.ply", pcd)

    def save_topology_pairs(self, output_path, save_seperate=False, save_intersection_line=False):
        os.makedirs(output_path, exist_ok=True)
        plane_parameters = self.get_plane_parameters  # (P, 4)
        device = plane_parameters.device

        save_dict = {}
        views  = self.cameras
        output_npz = f"{output_path}/topology_pairs.npz"
        for cam_id, current_view in enumerate(views):
            save_dict[f"camid_{cam_id}"] = self.all_topology_pairs[cam_id].cpu().numpy()
        np.savez(output_npz, **save_dict)

        output_imgs = f"{output_path}/topology_pairs_vis"
        os.makedirs(output_imgs, exist_ok=True)
        for cam_id, current_view in enumerate(views):

            view_topology_pairs = self.all_topology_pairs[cam_id]  # (num_pairs, 4)
            if view_topology_pairs.shape[0] == 0:
                continue
            plane_map = self.plane_maps[cam_id]          # (H, W)
            gt_image, _ = current_view.get_image()       # (3, H, W)
            H, W = gt_image.shape[-2:]

            point_pairs_a = view_topology_pairs[:, :2]  # (num_pairs, 2)
            point_pairs_b = view_topology_pairs[:, 2:]  # (num_pairs, 2)

            point_pairs_a_plane_ids = plane_map[point_pairs_a[:,0], point_pairs_a[:,1]]  # (N, )
            point_pairs_b_plane_ids = plane_map[point_pairs_b[:,0], point_pairs_b[:,1]]  # (N, )
            plane_params_a = plane_parameters[point_pairs_a_plane_ids] # (N, 4)
            plane_params_b = plane_parameters[point_pairs_b_plane_ids] # (N, 4)
            points_pairs_a_3d, valid_mask = reproject_to_world_coords_with_real_depth(point_pairs_a, plane_params_a, current_view)
            points_pairs_b_3d, valid_mask = reproject_to_world_coords_with_real_depth(point_pairs_b, plane_params_b, current_view)

            plane_pairs = torch.stack([point_pairs_a_plane_ids, point_pairs_b_plane_ids], dim=1)
            pairs_sorted, _ = torch.sort(plane_pairs, dim=1)
            unique_plane_pairs, inverse_indices, counts = torch.unique(
                pairs_sorted, dim=0, return_inverse=True, return_counts=True
            )   # unique_plane_pairs: (M, 2), inverse_indices: (N, ), counts: (M, )

            #vis
            gt_vis = gt_image.permute(1,2,0).detach().cpu().numpy()  # [H,W,C]
            paired_vis_uvs = torch.zeros((H, W), device=device)
            paired_uvs = torch.cat([point_pairs_a, point_pairs_b], dim=0)        # (2K,2)
            paired_vis_uvs[paired_uvs[:,0], paired_uvs[:,1]] = 1.0
            paired_vis_uvs = paired_vis_uvs.detach().cpu().numpy()
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.imshow(gt_vis)
            ys, xs = np.where(paired_vis_uvs)
            ax.scatter(xs, ys, s=3, c='red', marker='.', alpha=0.9)
            ax.axis('off')
            save_path = os.path.join(output_imgs, f"{current_view.image_name}_selected_topo_lines.png")
            plt.savefig(save_path)
            plt.close()

            if save_intersection_line: 
                num_pairs = unique_plane_pairs.shape[0]
                device = unique_plane_pairs.device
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
                    p0[norm_valid_mask] = torch.linalg.solve(A[norm_valid_mask], b[norm_valid_mask])
                line_starts = torch.zeros((num_pairs, 3), device=device)
                line_ends = torch.zeros((num_pairs, 3), device=device)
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
                line2d_starts = line2d_starts[:, [1,0]] # (w,h)->(h,w)
                line2d_ends = line2d_ends[:, [1,0]]

                # save all intersection lines
                lines_2d = []
                gt_cv_vis = (gt_vis.clip(0, 1)[:,:,[2,1,0]]*255).astype(np.uint8) # -> BGR
                for i in range(num_pairs):
                    a = line2d_starts[i].cpu().numpy() #(h,w)
                    b = line2d_ends[i].cpu().numpy()
                    lines_2d.append((a[1], a[0], b[1], b[0]))  
                vis_project_lines = visualize_image_segments(gt_cv_vis, lines_2d)
                pts_a_np = point_pairs_a.cpu().numpy() # (h,w)
                pts_b_np = point_pairs_b.cpu().numpy()
                for i in range(pts_a_np.shape[0]):
                    pa = (int(round(pts_a_np[i, 1])), int(round(pts_a_np[i, 0])))
                    if 0 <= pa[0] < W and 0 <= pa[1] < H:
                        cv2.circle(vis_project_lines, pa, radius=2, color=(0, 0, 255), thickness=-1)
                    pb = (int(round(pts_b_np[i, 1])), int(round(pts_b_np[i, 0])))
                    if 0 <= pb[0] < W and 0 <= pb[1] < H:
                        cv2.circle(vis_project_lines, pb, radius=2, color=(0, 0, 255), thickness=-1)
                save_path = os.path.join(output_imgs, f"{current_view.image_name}_proj_intersection_lines.png")
                cv2.imwrite(save_path, vis_project_lines)

            # save pair seperately
            if save_seperate:
                output_view_imgs = f"{output_imgs}/{current_view.image_name}"
                os.makedirs(output_view_imgs, exist_ok=True)
                plane_pairs = torch.stack([point_pairs_a_plane_ids, point_pairs_b_plane_ids], dim=1)
                pairs_sorted, _ = torch.sort(plane_pairs, dim=1)
                unique_plane_pairs, inverse_indices, counts = torch.unique(
                    pairs_sorted, dim=0, return_inverse=True, return_counts=True
                )   # unique_plane_pairs: (M, 2), inverse_indices: (N, ), counts: (M, )
                for k in range(unique_plane_pairs.shape[0]):
                    pair_mask_vis = np.zeros((H,W,3), dtype=np.uint8)

                    plane_i = unique_plane_pairs[k, 0].item()
                    plane_j = unique_plane_pairs[k, 1].item()
                    mask_i = plane_map == plane_i
                    mask_j = plane_map == plane_j
                    combined_mask = mask_i | mask_j
                    pair_mask_vis[combined_mask.detach().cpu().numpy()] = gt_image.permute(1,2,0).detach().cpu().numpy()[combined_mask.detach().cpu().numpy()]*255

                    boundary_i = extract_ordered_boundary(mask_i)
                    boundary_j = extract_ordered_boundary(mask_j)
                    pair_mask_vis[boundary_i[:,0], boundary_i[:,1]] = np.array([0,0,255], dtype=np.uint8)
                    pair_mask_vis[boundary_j[:,0], boundary_j[:,1]] = np.array([0,255,0], dtype=np.uint8)

                    pair_mask_i = point_pairs_a[inverse_indices == k].cpu().numpy() 
                    pair_mask_j = point_pairs_b[inverse_indices == k].cpu().numpy()
                    pair_mask_vis[pair_mask_i[:,0], pair_mask_i[:,1]] = np.array([255,0,0], dtype=np.uint8)
                    pair_mask_vis[pair_mask_j[:,0], pair_mask_j[:,1]] = np.array([255,0,0], dtype=np.uint8)

                    plt.imsave(f"{output_view_imgs}/plane_pair_{plane_i}_{plane_j}.png", pair_mask_vis)

    def save_infos(self, output_path):
        os.makedirs(output_path, exist_ok=True)

        save_dict = {}
        views  = self.cameras
        output_npz = f"{output_path}/topology_pairs.npz"
        for cam_id, current_view in enumerate(views):
            save_dict[f"camid_{cam_id}"] = self.all_topology_pairs[cam_id].cpu().numpy()
        np.savez(output_npz, **save_dict)

        output_imgs = f"{output_path}/infos_vis"
        os.makedirs(output_imgs, exist_ok=True)
        plane_parameters = self.get_plane_parameters
        plane_params_np = plane_parameters.detach().cpu().numpy()
        color_array = make_color_array2(plane_params_np.shape[0])
        for cam_id, current_view in enumerate(views):
            gt_image, _ = current_view.get_image()       # (3, H, W)
            H, W = gt_image.shape[-2:]
            gt_img_show = ((gt_image).permute(1,2,0).clamp(0,1)[:,:,[2,1,0]]*255).detach().cpu().numpy().astype(np.uint8)

            plane_map = self.plane_maps[cam_id]          # (H, W)
            plane_map_np = plane_map.cpu().numpy()
            pid_valid_mask = (plane_map_np != self.dummy_id)
            plane_map_color = color_array[plane_map_np].astype(np.uint8)  # (H, W, 3), 0....1
            plane_map_color[~pid_valid_mask] = np.array([0,0,0], dtype=np.uint8)
            #RGB->BGR for opencv
            plane_map_color = plane_map_color[:,:,[2,1,0]]

            plane_normals_np = plane_params_np[:, :3]
            plane_normal_map = plane_normals_np[plane_map_np]  # (H, W, 3), 0....1
            plane_map_normal_show = (((plane_normal_map+1.0)*0.5).clip(0,1)[:,:,[2,1,0]]*255).astype(np.uint8)
            plane_map_normal_show[~pid_valid_mask] = np.array([0,0,0], dtype=np.uint8)

            plane_map_depth = self.render_plane_depth_by_view(cam_id)
            plane_map_depth_np = plane_map_depth.detach().cpu().numpy()
            depth_mask_np = plane_map_depth_np > 0
            plane_map_depth_np[~depth_mask_np] = 0.0
            depth_max = plane_map_depth_np.max()
            depth_min = plane_map_depth_np.min()

            plane_map_depth_i = (plane_map_depth_np - depth_min) / (depth_max - depth_min + 1e-20)
            plane_map_depth_i = (plane_map_depth_i * 255).clip(0, 255).astype(np.uint8)
            plane_map_depth_i[~depth_mask_np] = 0
            plane_map_depth_color = cv2.applyColorMap(plane_map_depth_i, cv2.COLORMAP_JET)

            alpha = 0.4
            gt_vis_plane_map = cv2.addWeighted(gt_img_show, 1 - alpha, plane_map_color, alpha, 0)

            # vis topo
            view_topology_pairs = self.all_topology_pairs[cam_id]  # (num_pairs, 4)
            if view_topology_pairs.shape[0] == 0:
                continue
            point_pairs_a = view_topology_pairs[:, :2]  # (num_pairs, 2)
            point_pairs_b = view_topology_pairs[:, 2:]  # (num_pairs, 2)
            point_pairs_a_plane_ids = plane_map[point_pairs_a[:,0], point_pairs_a[:,1]]  # (N, )
            point_pairs_b_plane_ids = plane_map[point_pairs_b[:,0], point_pairs_b[:,1]]  # (N, )
            plane_params_a = plane_parameters[point_pairs_a_plane_ids] # (N, 4)
            plane_params_b = plane_parameters[point_pairs_b_plane_ids] # (N, 4)
            points_pairs_a_3d, valid_mask = reproject_to_world_coords_with_real_depth(point_pairs_a, plane_params_a, current_view)
            points_pairs_b_3d, valid_mask = reproject_to_world_coords_with_real_depth(point_pairs_b, plane_params_b, current_view)
            plane_pairs = torch.stack([point_pairs_a_plane_ids, point_pairs_b_plane_ids], dim=1)
            pairs_sorted, _ = torch.sort(plane_pairs, dim=1)
            unique_plane_pairs, inverse_indices, counts = torch.unique(
                pairs_sorted, dim=0, return_inverse=True, return_counts=True
            )   # unique_plane_pairs: (M, 2), inverse_indices: (N, ), counts: (M, )

            num_pairs = unique_plane_pairs.shape[0]
            device = unique_plane_pairs.device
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
                p0[norm_valid_mask] = torch.linalg.solve(A[norm_valid_mask], b[norm_valid_mask])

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

            lines_2d = []
            for i in range(num_pairs):
                a = line2d_starts[i].cpu().numpy() #(h,w)
                b = line2d_ends[i].cpu().numpy()
                lines_2d.append((a[1], a[0], b[1], b[0]))  
            gt_vis_project_lines = visualize_image_segments(gt_img_show, lines_2d, color = (255,255,255), thickness=8)
            gt_vis_project_lines = visualize_image_segments(gt_vis_project_lines, lines_2d, color = (0, 69, 255), thickness=5)
            plane_map_vis_project_lines = visualize_image_segments(plane_map_color, lines_2d, color = (255,255,255), thickness=8)
            plane_map_vis_project_lines = visualize_image_segments(plane_map_vis_project_lines, lines_2d, color = (0, 69, 255), thickness=5)

            gt_vis_neighbor_lines = gt_img_show.copy()
            plane_map_vis_neighbor_lines = plane_map_color.copy()
            pts_a_np = point_pairs_a.cpu().numpy() # (h,w)
            for i in range(pts_a_np.shape[0]):
                pa = (int(round(pts_a_np[i, 1])), int(round(pts_a_np[i, 0])))
                if 0 <= pa[0] < W and 0 <= pa[1] < H:
                    cv2.circle(gt_vis_neighbor_lines, pa, radius=4, color=(220, 80, 30), thickness=-1)
                    cv2.circle(plane_map_vis_neighbor_lines, pa, radius=4, color=(220, 80, 30), thickness=-1)

            row0 = np.concatenate([gt_img_show, gt_vis_plane_map, gt_vis_project_lines, gt_vis_neighbor_lines], axis=1)
            row1 = np.concatenate([plane_map_color, plane_map_normal_show, plane_map_vis_project_lines, plane_map_vis_neighbor_lines], axis=1)
            image_to_show = np.concatenate([row0, row1], axis=0)
            cv2.imwrite(f"{output_imgs}/{current_view.image_name}.jpg", image_to_show)

    def load_ply(self, path):
        plydata = PlyData.read(os.path.join(path, "point_cloud.ply"))

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]
        opacities = np.ascontiguousarray(opacities)

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        knn_f = torch.randn((xyz.shape[0], 6)).float().cuda()

        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(not self.fix_rot))
        self._knn_f = nn.Parameter(knn_f.requires_grad_(True))

        self.active_sh_degree = self.max_sh_degree

        if "plane_idx" in plydata.elements[0].data.dtype.names:
            self.plane_indices = torch.from_numpy(np.array(plydata.elements[0]["plane_idx"])).cuda()
        else:
            self.plane_indices = None

    def load_plane_map(self, path):
        plane_data = np.load(os.path.join(path, "plane_maps", "plane_params.npy"))
        plane_params = torch.from_numpy(plane_data).float().cuda()
        quaternions, plane_ds = self.set_plane_parameters(plane_params)
        self.plane_rotations = nn.Parameter(quaternions, requires_grad=True)
        self.plane_ds = nn.Parameter(plane_ds, requires_grad=True)
        self.dummy_id = plane_params.shape[0] - 1

        H, W = self.cameras[0].get_image()[0].shape[-2:]
        sampled_uvs = sample_coordinates(H, W, scale=self.sample_scale)
        plane_maps = []
        plane_labels = []
        for i in range(len(self.cameras)):
            image_prefix = self.cameras[i].image_name
            plane_map_data = np.load(os.path.join(path, "plane_maps", f"{image_prefix}_plane_map.npy"))
            plane_map_tensor = torch.from_numpy(plane_map_data).long().cuda()
            plane_maps.append(plane_map_tensor)
            plane_label = plane_map_tensor[sampled_uvs[:,0], sampled_uvs[:,1]]  # (M,)
            plane_labels.append(plane_label)
        plane_maps = torch.stack(plane_maps, dim=0)  # (num_images, H, W)
        plane_labels = torch.stack(plane_labels, dim=0)
        self.plane_maps = plane_maps
        self.plane_labels = plane_labels
        self.sampled_uvs = sampled_uvs

        # set nn.Parameters

    def compute_topology_pairs(self, output_dir=None):
        """
        Compute a list of unique boundary-pixel pairs for every view.
        Each tensor has shape ``(num_pairs, 4)``.
        A pair is represented as ``(y1, x1, y2, x2)``.
        The two coordinate pairs identify adjacent boundary pixels.
        Valid pairs are adjacent pixels with different non-dummy plane IDs.
        Replicate padding prevents artificial boundary pairs at image edges.
        """
        if output_dir is not None:
            os.makedirs(output_dir, exist_ok=True)
        views = self.cameras
        all_unique_pixel_pairs = [] 
        dummy_id = self.dummy_id
        for cam_id, current_view in enumerate(views):

            plane_map = self.plane_maps[cam_id] # (H, W) int64 tensor
            H, W = plane_map.shape
            device = plane_map.device

            plane_map_4d = plane_map.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
            padded_4d = torch.nn.functional.pad(plane_map_4d, (1,1,1,1), mode='replicate')
            padded = padded_4d.squeeze(0).squeeze(0)  # (H+2, W+2)

            top    = padded[:-2, 1:-1]
            bottom = padded[2:, 1:-1]
            left   = padded[1:-1, :-2]
            right  = padded[1:-1, 2:]
            top_left = padded[:-2, :-2]
            top_right    = padded[:-2, 2:]
            bottom_left  = padded[2:, :-2]
            bottom_right = padded[2:, 2:]

            boundary_mask = (
                (top           != plane_map)
                | (bottom      != plane_map)
                | (left        != plane_map)
                | (right       != plane_map)
                | (top_left    != plane_map)
                | (top_right   != plane_map)
                | (bottom_left != plane_map)
                | (bottom_right!= plane_map)
            )

            ys, xs = torch.nonzero(boundary_mask, as_tuple=True)
            neighbors_y = torch.stack([
                torch.where(top[ys, xs] != plane_map[ys, xs], ys-1, torch.full_like(ys, -1)),
                torch.where(bottom[ys, xs] != plane_map[ys, xs], ys+1, torch.full_like(ys, -1)),
                torch.where(left[ys, xs] != plane_map[ys, xs], ys, torch.full_like(ys, -1)),
                torch.where(right[ys, xs] != plane_map[ys, xs], ys, torch.full_like(ys, -1)),
                torch.where(top_left[ys, xs] != plane_map[ys, xs], ys-1, torch.full_like(ys, -1)),
                torch.where(top_right[ys, xs] != plane_map[ys, xs], ys-1, torch.full_like(ys, -1)),
                torch.where(bottom_left[ys, xs] != plane_map[ys, xs], ys+1, torch.full_like(ys, -1)),
                torch.where(bottom_right[ys, xs] != plane_map[ys, xs], ys+1, torch.full_like(ys, -1))
            ], dim=1) # (N, 8)
            neighbors_x = torch.stack([
                torch.where(top[ys, xs] != plane_map[ys, xs], xs, torch.full_like(xs, -1)),
                torch.where(bottom[ys, xs] != plane_map[ys, xs], xs, torch.full_like(xs, -1)),
                torch.where(left[ys, xs] != plane_map[ys, xs], xs-1, torch.full_like(xs, -1)),
                torch.where(right[ys, xs] != plane_map[ys, xs], xs+1, torch.full_like(xs, -1)),
                torch.where(top_left[ys, xs] != plane_map[ys, xs], xs-1, torch.full_like(xs, -1)),
                torch.where(top_right[ys, xs] != plane_map[ys, xs], xs+1, torch.full_like(xs, -1)),
                torch.where(bottom_left[ys, xs] != plane_map[ys, xs], xs-1, torch.full_like(xs, -1)),
                torch.where(bottom_right[ys, xs] != plane_map[ys, xs], xs+1, torch.full_like(xs, -1))
            ], dim=1) # (N, 8)

            valid_mask = neighbors_y != -1
            first_valid_idx = (valid_mask.float().cumsum(dim=1) == 1).long().argmax(dim=1)
            idxs = first_valid_idx.unsqueeze(1)
            neighbor_ys = neighbors_y.gather(1, idxs).squeeze(1)
            neighbor_xs = neighbors_x.gather(1, idxs).squeeze(1)
            has_valid = valid_mask.any(dim=1) 
            valid_ys = ys[has_valid]
            valid_xs = xs[has_valid]
            valid_neighbor_ys = neighbor_ys[has_valid]
            valid_neighbor_xs = neighbor_xs[has_valid]

            boundary_plane_ids = plane_map[valid_ys, valid_xs]
            nei_boundary_plane_ids = plane_map[valid_neighbor_ys, valid_neighbor_xs]
            valid_boundary_mask = (boundary_plane_ids != dummy_id) & (nei_boundary_plane_ids != dummy_id)
            final_ys = valid_ys[valid_boundary_mask]
            final_xs = valid_xs[valid_boundary_mask]
            final_nei_ys = valid_neighbor_ys[valid_boundary_mask]
            final_nei_xs = valid_neighbor_xs[valid_boundary_mask]

            pids_a = plane_map[final_ys, final_xs]
            pids_b = plane_map[final_nei_ys, final_nei_xs]
            not_same_plane = (pids_a != pids_b)
            final_ys = final_ys[not_same_plane]
            final_xs = final_xs[not_same_plane]
            final_nei_ys = final_nei_ys[not_same_plane]
            final_nei_xs = final_nei_xs[not_same_plane]

            point_pairs_a = torch.stack([final_ys, final_xs], dim=1)
            point_pairs_b = torch.stack([final_nei_ys, final_nei_xs], dim=1)

            point_pairs_a = torch.stack([final_ys, final_xs], dim=1) # (N', 2), (h,w)
            point_pairs_b = torch.stack([final_nei_ys, final_nei_xs], dim=1) # (N', 2), (h,w)
            all_pairs = torch.cat([point_pairs_a, point_pairs_b], dim=1) # (N', 4)

            val_a = point_pairs_a[:, 0] * 10000 + point_pairs_a[:, 1]
            val_b = point_pairs_b[:, 0] * 10000 + point_pairs_b[:, 1]
            mask = val_a > val_b
            final_a = torch.where(mask.unsqueeze(1), point_pairs_b, point_pairs_a)
            final_b = torch.where(mask.unsqueeze(1), point_pairs_a, point_pairs_b)

            edge_keys = torch.cat([final_a, final_b], dim=1) # (N, 4)
            unique_keys = torch.unique(edge_keys, dim=0)
            all_unique_pixel_pairs.append(unique_keys)

        self.all_topology_pairs = all_unique_pixel_pairs
        if output_dir is not None:
            self.save_topology_pairs(output_dir)

    def compute_edge_adjacency_global(self,
                all_plane_constraint_points_map, 
                all_plane_constraint_edges_map, 
                all_plane_constraint_edge_pids_map,
                dist_threshold=0.05):
        """
        Given adjacent plane pairs and approximate intersection lines,
        retain triplets whose intersection lies near both corresponding lines.
        """
        plane_parameters = self.get_plane_parameters  # (P, 4)
        selected_plane_ids = torch.unique(self.plane_maps).cpu().numpy().tolist()
        selected_plane_ids.remove(self.dummy_id)

        all_valid_triplets = set()
        all_constraint_points = []
        all_constraint_edges = []
        all_constraint_edge_pids = []
        point_offset = 0
        for i in selected_plane_ids:
            pts = all_plane_constraint_points_map[i]
            edges = all_plane_constraint_edges_map[i] + point_offset
            if len(pts) == 0 or len(edges) == 0:
                continue
            all_constraint_points.append(pts)
            all_constraint_edges.append(edges)
            all_constraint_edge_pids.append(all_plane_constraint_edge_pids_map[i])
            point_offset += len(pts)
        if len(all_constraint_points) > 0:
            all_constraint_points = np.concatenate(all_constraint_points, axis=0)
            all_constraint_edges = np.concatenate(all_constraint_edges, axis=0)
            all_constraint_edge_pids = np.concatenate(all_constraint_edge_pids, axis=0)
        else:
            return all_valid_triplets

        num_edges = len(all_constraint_edges)
        for i in range(num_edges):
            for j in range(i + 1, num_edges):
                pids_i = all_constraint_edge_pids[i]
                pids_j = all_constraint_edge_pids[j]

                # check logic
                common = np.intersect1d(pids_i, pids_j)
                if len(common) != 1:
                    continue

                p0 = common[0]
                p1 = pids_i[1] if pids_i[0] == p0 else pids_i[0]
                p2 = pids_j[1] if pids_j[0] == p0 else pids_j[0]
                triplet = tuple(sorted((p0, p1, p2)))

                # check intersection
                edge_i = all_constraint_edges[i]
                edge_j = all_constraint_edges[j]

                point_1 = all_constraint_points[edge_i[0]]
                point_2 = all_constraint_points[edge_i[1]]
                point_3 = all_constraint_points[edge_j[0]]
                point_4 = all_constraint_points[edge_j[1]]

                p0_plane = plane_parameters[p0].detach().cpu().numpy()
                p1_plane = plane_parameters[p1].detach().cpu().numpy()
                p2_plane = plane_parameters[p2].detach().cpu().numpy()
                vertex = intersect_three_planes(p0_plane, p1_plane, p2_plane)
                if vertex is None:
                    continue

                vertex = np.array(vertex)
                if is_close_to_segment(vertex, point_1, point_2, threshold=dist_threshold):
                    if is_close_to_segment(vertex, point_3, point_4,threshold=dist_threshold):
                        all_valid_triplets.add(triplet)

        return all_valid_triplets

    def select_topology_pairs(self, save_path,
                            short_threshold=100, line_threshold=3, coplanar_threshold=0.85, 
                            var_threshold=50.0, mean_threshold=50.0):
        """
        Filter topology pairs using geometric heuristics.
        Reject curved or short boundaries, coplanar pairs, and inconsistent intersection directions.
        """
        all_topology_pairs = self.all_topology_pairs
        views = self.cameras
        plane_parameters = self.get_plane_parameters  # (P, 4)
        for cam_id, current_view in enumerate(views):
            view_topology_pairs = all_topology_pairs[cam_id]  # (num_pairs, 4)
            plane_map = self.plane_maps[cam_id]          # (H, W)
            H, W = plane_map.shape

            point_pairs_a = view_topology_pairs[:, :2]  # (num_pairs, 2)
            point_pairs_b = view_topology_pairs[:, 2:]  # (num_pairs, 2)
            if point_pairs_a.shape[0] == 0:
                continue
            point_pairs_a_plane_ids = plane_map[point_pairs_a[:,0], point_pairs_a[:,1]]  # (N, )
            point_pairs_b_plane_ids = plane_map[point_pairs_b[:,0], point_pairs_b[:,1]]  # (N, )

            plane_params_a = plane_parameters[point_pairs_a_plane_ids] # (N, 4)
            plane_params_b = plane_parameters[point_pairs_b_plane_ids] # (N, 4)
            points_pairs_a_3d, valid_mask = reproject_to_world_coords_with_real_depth(point_pairs_a, plane_params_a, current_view)
            points_pairs_b_3d, valid_mask = reproject_to_world_coords_with_real_depth(point_pairs_b, plane_params_b, current_view)

            pid_pairs = torch.stack([point_pairs_a_plane_ids, point_pairs_b_plane_ids], dim=1)  # (N, 2)
            pairs_sorted, _ = torch.sort(pid_pairs, dim=1)
            unique_plane_pairs, inverse_indices, counts = torch.unique(
                pairs_sorted, dim=0, return_inverse=True, return_counts=True
            )   # unique_plane_pairs: (M, 2), inverse_indices: (N, ), counts: (M, )

            line_mask = torch.zeros(len(unique_plane_pairs), dtype=torch.bool, device=unique_plane_pairs.device)
            short_line_mask = torch.zeros(len(unique_plane_pairs), dtype=torch.bool, device=unique_plane_pairs.device)
            for k in range(len(unique_plane_pairs)):
                mask = (inverse_indices == k)
                pts = point_pairs_a[mask]  # (K, 3)
                line_mask[k] = is_line(pts, line_threshold = line_threshold)
                if pts.shape[0] < short_threshold:
                    short_line_mask[k] = True

            plane_a = plane_parameters[unique_plane_pairs[:, 0]]   # (K, 4)
            plane_b = plane_parameters[unique_plane_pairs[:, 1]]   # (K, 4)
            normal_a = plane_a[:, :3]
            normal_b = plane_b[:, :3]
            normal_a = normal_a / (normal_a.norm(dim=1, keepdim=True) + 1e-8)   # (K, 3)
            normal_b = normal_b / (normal_b.norm(dim=1, keepdim=True) + 1e-8)
            cos_angle = torch.abs((normal_a * normal_b).sum(dim=1))   # (K,)
            coplanar_mask = cos_angle > coplanar_threshold   # (K,)

            num_pairs = unique_plane_pairs.shape[0]
            device = unique_plane_pairs.device
            planes_a = plane_parameters[unique_plane_pairs[:, 0]] # (M, 4)
            planes_b = plane_parameters[unique_plane_pairs[:, 1]] # (M, 4)
            n1 = planes_a[:, :3] # (M, 3)
            n2 = planes_b[:, :3] # (M, 3)
            d1 = planes_a[:, 3]  # (M,)
            d2 = planes_b[:, 3]  # (M,)
            line_dirs = torch.cross(n1, n2, dim=1) # (M, 3)
            norms = torch.norm(line_dirs, dim=1, keepdim=True)
            line_dirs = line_dirs / (norms + 1e-8)
            inter_valid_mask = (norms > 1e-6).squeeze(dim=-1)
            A = torch.stack([n1, n2, line_dirs], dim=1) # (M, 3, 3)
            b = torch.stack([-d1, -d2, torch.zeros(num_pairs, device=device)], dim=1) # (M, 3)
            p0 = torch.zeros((num_pairs, 3), device=device)
            if inter_valid_mask.any():
                p0[inter_valid_mask] = torch.linalg.solve(A[inter_valid_mask], b[inter_valid_mask])
            line_starts = torch.zeros((num_pairs, 3), device=device)
            line_ends = torch.zeros((num_pairs, 3), device=device)
            for i in range(num_pairs):
                if not inter_valid_mask[i]: continue

                points_1 = points_pairs_a_3d[inverse_indices == i]
                points_2 = points_pairs_b_3d[inverse_indices == i]
                pts = torch.cat([points_1, points_2], dim=0)

                # (K, 3) @ (3, 1) -> (K,)
                proj = torch.matmul(pts - p0[i], line_dirs[i])
                min_proj = torch.min(proj)
                max_proj = torch.max(proj)
                line_starts[i] = p0[i] + min_proj * line_dirs[i]
                line_ends[i] = p0[i] + max_proj * line_dirs[i]
            line2d_starts, _ = project_to_image_coords(line_starts, current_view)
            line2d_ends, _ = project_to_image_coords(line_ends, current_view)
            line2d_starts = line2d_starts[:, [1,0]] # (w,h)->(h,w)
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
            proj_valid_mask = (line_dist_ab_var <= var_threshold) & (counts > 1)
            proj_valid_mask = proj_valid_mask & inter_valid_mask

            unique_plane_pairs = unique_plane_pairs[(~coplanar_mask) & line_mask & (~short_line_mask) & proj_valid_mask]

            valid_mask = (pairs_sorted.unsqueeze(1) == unique_plane_pairs.unsqueeze(0)).all(dim=-1).any(dim=-1)
            filtered_topology_pairs = view_topology_pairs[valid_mask]
            self.all_topology_pairs[cam_id] = filtered_topology_pairs

    def select_topology_pairs2(self, save_path, 
                               short_threshold=100, line_threshold=3, coplanar_threshold=0.85, 
                               var_threshold=50.0, mean_threshold=50.0):
        """
        Filter topology pairs using geometric heuristics.
        Reject curved or short boundaries, coplanar pairs, and inconsistent intersection directions.
        +
        Also reject pairs with high post-optimization projection error.
        """
        all_topology_pairs = self.all_topology_pairs
        views = self.cameras
        plane_parameters = self.get_plane_parameters  # (P, 4)
        for cam_id, current_view in enumerate(views):
            view_topology_pairs = all_topology_pairs[cam_id]  # (num_pairs, 4)
            plane_map = self.plane_maps[cam_id]          # (H, W)
            H, W = plane_map.shape

            point_pairs_a = view_topology_pairs[:, :2]  # (num_pairs, 2)
            point_pairs_b = view_topology_pairs[:, 2:]  # (num_pairs, 2)
            if point_pairs_a.shape[0] == 0:
                continue
            point_pairs_a_plane_ids = plane_map[point_pairs_a[:,0], point_pairs_a[:,1]]  # (N, )
            point_pairs_b_plane_ids = plane_map[point_pairs_b[:,0], point_pairs_b[:,1]]  # (N, )

            plane_params_a = plane_parameters[point_pairs_a_plane_ids] # (N, 4)
            plane_params_b = plane_parameters[point_pairs_b_plane_ids] # (N, 4)
            points_pairs_a_3d, valid_mask = reproject_to_world_coords_with_real_depth(point_pairs_a, plane_params_a, current_view)
            points_pairs_b_3d, valid_mask = reproject_to_world_coords_with_real_depth(point_pairs_b, plane_params_b, current_view)

            pid_pairs = torch.stack([point_pairs_a_plane_ids, point_pairs_b_plane_ids], dim=1)  # (N, 2)
            pairs_sorted, _ = torch.sort(pid_pairs, dim=1)
            unique_plane_pairs, inverse_indices, counts = torch.unique(
                pairs_sorted, dim=0, return_inverse=True, return_counts=True
            )   # unique_plane_pairs: (M, 2), inverse_indices: (N, ), counts: (M, )

            line_mask = torch.zeros(len(unique_plane_pairs), dtype=torch.bool, device=unique_plane_pairs.device)
            short_line_mask = torch.zeros(len(unique_plane_pairs), dtype=torch.bool, device=unique_plane_pairs.device)
            for k in range(len(unique_plane_pairs)):
                mask = (inverse_indices == k)
                pts = point_pairs_a[mask]  # (K, 3)
                line_mask[k] = is_line(pts, line_threshold = line_threshold)
                if pts.shape[0] < short_threshold:
                    short_line_mask[k] = True

            plane_a = plane_parameters[unique_plane_pairs[:, 0]]   # (K, 4)
            plane_b = plane_parameters[unique_plane_pairs[:, 1]]   # (K, 4)
            normal_a = plane_a[:, :3]
            normal_b = plane_b[:, :3]
            normal_a = normal_a / (normal_a.norm(dim=1, keepdim=True) + 1e-8)   # (K, 3)
            normal_b = normal_b / (normal_b.norm(dim=1, keepdim=True) + 1e-8)
            cos_angle = torch.abs((normal_a * normal_b).sum(dim=1))   # (K,)
            coplanar_mask = cos_angle > coplanar_threshold   # (K,)

            num_pairs = unique_plane_pairs.shape[0]
            device = unique_plane_pairs.device
            planes_a = plane_parameters[unique_plane_pairs[:, 0]] # (M, 4)
            planes_b = plane_parameters[unique_plane_pairs[:, 1]] # (M, 4)
            n1 = planes_a[:, :3] # (M, 3)
            n2 = planes_b[:, :3] # (M, 3)
            d1 = planes_a[:, 3]  # (M,)
            d2 = planes_b[:, 3]  # (M,)
            line_dirs = torch.cross(n1, n2, dim=1) # (M, 3)
            norms = torch.norm(line_dirs, dim=1, keepdim=True)
            line_dirs = line_dirs / (norms + 1e-8)
            inter_valid_mask = (norms > 1e-6).squeeze(dim=-1)
            A = torch.stack([n1, n2, line_dirs], dim=1) # (M, 3, 3)
            b = torch.stack([-d1, -d2, torch.zeros(num_pairs, device=device)], dim=1) # (M, 3)
            p0 = torch.zeros((num_pairs, 3), device=device)
            if inter_valid_mask.any():
                p0[inter_valid_mask] = torch.linalg.solve(A[inter_valid_mask], b[inter_valid_mask])
            line_starts = torch.zeros((num_pairs, 3), device=device)
            line_ends = torch.zeros((num_pairs, 3), device=device)
            for i in range(num_pairs):
                if not inter_valid_mask[i]: continue

                points_1 = points_pairs_a_3d[inverse_indices == i]
                points_2 = points_pairs_b_3d[inverse_indices == i]
                pts = torch.cat([points_1, points_2], dim=0)

                # (K, 3) @ (3, 1) -> (K,)
                proj = torch.matmul(pts - p0[i], line_dirs[i])
                min_proj = torch.min(proj)
                max_proj = torch.max(proj)
                line_starts[i] = p0[i] + min_proj * line_dirs[i]
                line_ends[i] = p0[i] + max_proj * line_dirs[i]
            line2d_starts, _ = project_to_image_coords(line_starts, current_view)
            line2d_ends, _ = project_to_image_coords(line_ends, current_view)
            line2d_starts = line2d_starts[:, [1,0]] # (w,h)->(h,w)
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
            proj_valid_mask = (line_dist_ab_var <= var_threshold) & (counts > 1)
            proj_valid_mask = proj_valid_mask & inter_valid_mask

            proj_valid_mask2 = group_mean_ab <= mean_threshold

            unique_plane_pairs = unique_plane_pairs[(~coplanar_mask) & line_mask & (~short_line_mask) & proj_valid_mask & proj_valid_mask2]

            valid_mask = (pairs_sorted.unsqueeze(1) == unique_plane_pairs.unsqueeze(0)).all(dim=-1).any(dim=-1)
            filtered_topology_pairs = view_topology_pairs[valid_mask]
            self.all_topology_pairs[cam_id] = filtered_topology_pairs

    def compute_views_boundary_pairs(self):
        """
        Map boundary pixels in every view to their adjacent plane IDs.

        Computes boundary point pairs for all views and maps them to their corresponding plane IDs.
        Returns:
            all_view_boundary_pair_pids_map: A list where each element corresponds to a view and contains a dictionary.
                Each dictionary maps boundary pixel coordinates (y, x) to a tuple of plane IDs (pid0, pid1) that share the boundary.

        """
        views = self.cameras
        plane_parameters = self.get_plane_parameters  # (P, 4)
        boundary_points_dict = defaultdict(list)
        all_view_boundary_pair_pids_map = []
        for cam_id, current_view in enumerate(views):
            plane_map = self.plane_maps[cam_id] # (H, W) int64 tensor
            H, W = plane_map.shape
            device = plane_map.device

            view_topology_pairs = self.all_topology_pairs[cam_id]  # (num_pairs, 4)
            if view_topology_pairs.shape[0] == 0:
                all_view_boundary_pair_pids_map.append({})
                continue
            point_pairs_a = view_topology_pairs[:, :2]  # (num_pairs, 2)
            point_pairs_b = view_topology_pairs[:, 2:]  # (num_pairs, 2)

            point_pairs_a_plane_ids = plane_map[point_pairs_a[:,0], point_pairs_a[:,1]]  # (N, )
            point_pairs_b_plane_ids = plane_map[point_pairs_b[:,0], point_pairs_b[:,1]]  # (N, )
            plane_params_a = plane_parameters[point_pairs_a_plane_ids] # (N, 4)
            plane_params_b = plane_parameters[point_pairs_b_plane_ids] # (N, 4)
            points_pairs_a_3d, valid_mask = reproject_to_world_coords_with_real_depth(point_pairs_a, plane_params_a, current_view)
            points_pairs_b_3d, valid_mask = reproject_to_world_coords_with_real_depth(point_pairs_b, plane_params_b, current_view)

            plane_pairs = torch.stack([point_pairs_a_plane_ids, point_pairs_b_plane_ids], dim=1)
            pairs_sorted, _ = torch.sort(plane_pairs, dim=1)
            unique_plane_pairs, inverse_indices, counts = torch.unique(
                pairs_sorted, dim=0, return_inverse=True, return_counts=True
            )   # unique_plane_pairs: (M, 2), inverse_indices: (N, ), counts: (M, )

            neighbor_plane_pairs = unique_plane_pairs
            view_boundary_pair_pids_map = defaultdict()
            for i in range(len(neighbor_plane_pairs)):
                pair_mask = (inverse_indices == i)
                pid0 = neighbor_plane_pairs[i, 0].item()
                pid1 = neighbor_plane_pairs[i, 1].item()
                boundary_points_dict[(pid0, pid1)].append(
                    points_pairs_a_3d[pair_mask]
                )
                boundary_points_dict[(pid0, pid1)].append(
                    points_pairs_b_3d[pair_mask]
                )
                points_a_2d = point_pairs_a[pair_mask]
                points_b_2d = point_pairs_b[pair_mask]

                for pa in points_a_2d.cpu().numpy():
                    pa_key = (pa[0], pa[1])
                    view_boundary_pair_pids_map[pa_key] = (pid0, pid1)
                for pb in points_b_2d.cpu().numpy():
                    pb_key = (pb[0], pb[1])
                    view_boundary_pair_pids_map[pb_key] = (pid0, pid1)
            all_view_boundary_pair_pids_map.append(view_boundary_pair_pids_map)

        return all_view_boundary_pair_pids_map

    def plane_assembly(self, path):
        os.makedirs(path, exist_ok=True)
        views = self.cameras
        plane_parameters = self.get_plane_parameters  # (P, 4)
        device = plane_parameters.device

        selected_plane_ids = torch.unique(self.plane_maps).cpu().numpy().tolist()
        selected_plane_ids.remove(self.dummy_id)

        if True:
            all_view_boundary_pair_pids_map = self.compute_views_boundary_pairs()
            all_topology_pairs = self.all_topology_pairs
            plane_neighbor_pairs = []
            for cam_id, _ in enumerate(views):
                view_topology_pairs = all_topology_pairs[cam_id]  # (num_pairs, 4)
                plane_map = self.plane_maps[cam_id]          # (H, W)
                H, W = plane_map.shape
                point_pairs_a = view_topology_pairs[:, :2]  # (num_pairs, 2)
                point_pairs_b = view_topology_pairs[:, 2:]  # (num_pairs, 2)
                point_pairs_a_plane_ids = plane_map[point_pairs_a[:,0], point_pairs_a[:,1]]  # (N, )
                point_pairs_b_plane_ids = plane_map[point_pairs_b[:,0], point_pairs_b[:,1]]  # (N, )
                pid_pairs = torch.stack([point_pairs_a_plane_ids, point_pairs_b_plane_ids], dim=1)  # (N, 2)
                pairs_sorted, _ = torch.sort(pid_pairs, dim=1)
                unique_plane_pairs = torch.unique(pairs_sorted, dim=0)
                plane_neighbor_pairs.append(unique_plane_pairs)
            plane_neighbor_pairs = torch.cat(plane_neighbor_pairs, dim=0)  # (K, 2)
            plane_neighbor_pairs_sorted, _ = torch.sort(plane_neighbor_pairs, dim=1)
            plane_neighbor_pairs = torch.unique(plane_neighbor_pairs_sorted, dim=0)
            plane_neighbor_pairs = plane_neighbor_pairs.cpu().numpy().tolist()

        if True:
            all_plane_boundary_points_map = defaultdict(list)
            all_plane_boundary_edges_map = defaultdict(list)
            all_plane_boundary_pair_pids_map = defaultdict(list)
            all_plane_constraint_points_map = defaultdict(list)
            all_plane_constraint_edges_map = defaultdict(list)
            all_plane_constraint_edge_pids_map = defaultdict(list)
            for i in selected_plane_ids:
                plane_boundary_points = []
                plane_boundary_edges = []
                plane_boundary_pair_pids = []
                constraint_points = []
                constraint_edges = []
                constraint_edge_pids = []
                p_offset = 0
                for cam_id, current_view in enumerate(views):
                    plane_map = self.plane_maps[cam_id]

                    view_boundary_pair_pids_map = all_view_boundary_pair_pids_map[cam_id]
                    plane_map = self.plane_maps[cam_id]
                    mask_i = (plane_map == i)

                    if not mask_i.any():
                        continue

                    # Process each view boundary.
                    boundary_i_2d, boundary_i_edges = extract_all_ordered_boundaries(mask_i)
                    boundary_i_2d = torch.from_numpy(boundary_i_2d).long().to(device)  # (N,2)
                    boundary_i_2d_params = self.get_plane_parameters[i].unsqueeze(0).repeat(boundary_i_2d.shape[0],1)  # (N,4)
                    boundary_i_3d, valid_mask = reproject_to_world_coords_with_real_depth(boundary_i_2d, boundary_i_2d_params, current_view)
                    boundary_i_pair_pids = []
                    if not valid_mask.all():
                        print(f"Warning: plane {i} in view {current_view.image_name} has invalid boundary points after reprojection.")
                        continue

                    N = boundary_i_3d.shape[0]
                    for k in range(N):
                        curr_p_2d = boundary_i_2d[k].detach().cpu().numpy()
                        curr_p_2d = (curr_p_2d[0], curr_p_2d[1])
                        pids_curr = view_boundary_pair_pids_map.get(curr_p_2d, None)
                        if pids_curr is None:
                            boundary_i_pair_pids.append((-1,-1))
                        else:
                            boundary_i_pair_pids.append(pids_curr)

                    if len(boundary_i_3d) == 0:
                        continue
                    boundary_i_pair_pids = np.stack(boundary_i_pair_pids, axis=0)
                    boundary_i_points = boundary_i_3d.detach().cpu().numpy()
                    boundary_i_edges = np.array(boundary_i_edges)

                    for edge in boundary_i_edges:
                        p1 = edge[0]
                        p2 = edge[1]
                        pid_p1 = boundary_i_pair_pids[p1]
                        pid_p2 = boundary_i_pair_pids[p2]
                        if np.all(pid_p1 == pid_p2) and pid_p1[0] != -1 and pid_p1[1] != -1:
                            constraint_points.append(boundary_i_points[p1])
                            constraint_points.append(boundary_i_points[p2])
                            constraint_edges.append((len(constraint_points)-2, len(constraint_points)-1))
                            constraint_edge_pids.append(pid_p1)

                    plane_boundary_points.append(boundary_i_points)
                    plane_boundary_edges.append(boundary_i_edges + p_offset)
                    plane_boundary_pair_pids.append(boundary_i_pair_pids)
                    p_offset += boundary_i_points.shape[0]

                if len(plane_boundary_points) > 0: 
                    plane_boundary_points = np.concatenate(plane_boundary_points, axis=0)
                    plane_boundary_edges = np.concatenate(plane_boundary_edges, axis=0)
                    plane_boundary_pair_pids = np.concatenate(plane_boundary_pair_pids, axis=0)
                    all_plane_boundary_points_map[i] = plane_boundary_points
                    all_plane_boundary_edges_map[i] = plane_boundary_edges
                    all_plane_boundary_pair_pids_map[i] = plane_boundary_pair_pids
                else:
                    all_plane_boundary_points_map[i] = np.array([])
                    all_plane_boundary_edges_map[i] = np.array([])
                    all_plane_boundary_pair_pids_map[i] = np.array([])

                if len(constraint_points) > 0:
                    constraint_points = np.stack(constraint_points, axis=0)
                    constraint_edges = np.stack(constraint_edges, axis=0)
                    constraint_edge_pids = np.stack(constraint_edge_pids, axis=0)
                    m_constraint_points, m_constraint_edges, m_constraint_edge_pids = merge_edges(constraint_points, constraint_edges, constraint_edge_pids)
                    all_plane_constraint_points_map[i] = m_constraint_points
                    all_plane_constraint_edges_map[i] = m_constraint_edges
                    all_plane_constraint_edge_pids_map[i] = m_constraint_edge_pids
                else:
                    all_plane_constraint_points_map[i] = np.array([])
                    all_plane_constraint_edges_map[i] = np.array([])
                    all_plane_constraint_edge_pids_map[i] = np.array([])

        if True:
            intersection_lines = defaultdict()
            for pid0, pid1 in plane_neighbor_pairs:
                plane_a = plane_parameters[pid0]  # (4,)
                plane_b = plane_parameters[pid1]  # (4,)
                line_dir = torch.cross(plane_a[:3], plane_b[:3])
                denom = torch.norm(line_dir)
                if denom < 1e-6:
                    continue
                line_dir = line_dir / denom

                boundary_points_a = []
                pids_0 = all_plane_boundary_pair_pids_map[pid0]
                for i in range(len(pids_0)):
                    pids = pids_0[i]
                    if (pids == (pid0, pid1)).all() or (pids == (pid1, pid0)).all():
                        boundary_points_a.append(all_plane_boundary_points_map[pid0][i])
                boundary_points_a = torch.from_numpy(np.array(boundary_points_a)).float().to(device)
                boundary_points_b = []
                pids_1 = all_plane_boundary_pair_pids_map[pid1]
                for i in range(len(pids_1)):
                    pids = pids_1[i]
                    if (pids == (pid0, pid1)).all() or (pids == (pid1, pid0)).all():
                        boundary_points_b.append(all_plane_boundary_points_map[pid1][i])
                boundary_points_b = torch.from_numpy(np.array(boundary_points_b)).float().to(device)
                line_start, _, _ = compute_plane_intersection_segment_torch(plane_a, boundary_points_a, plane_b, boundary_points_b)
                intersection_lines[pid0, pid1] = (line_start.cpu().numpy(), line_dir.cpu().numpy())

        for i in selected_plane_ids:
            constraint_points = all_plane_constraint_points_map[i]
            constraint_edges = all_plane_constraint_edges_map[i]
            constraint_edge_pids = all_plane_constraint_edge_pids_map[i]
            if len(constraint_points) == 0:
                continue
            new_constraint_points = []
            for j in range(constraint_edges.shape[0]):
                edge = constraint_edges[j]
                pid_pair = constraint_edge_pids[j]
                pid0, pid1 = pid_pair
                line_info = intersection_lines.get((pid0, pid1), None)
                if line_info is None:
                    line_info = intersection_lines.get((pid1, pid0), None)
                if line_info is None:
                    print(f"Warning: No intersection line found for plane pair ({pid0}, {pid1}) when projecting constraint edge.")
                    new_constraint_points.append(constraint_points[edge[0]])
                    new_constraint_points.append(constraint_points[edge[1]])
                    continue
                line_start, line_dir = line_info
                p1 = constraint_points[edge[0]]
                p2 = constraint_points[edge[1]]
                p1_proj = project_point_to_line_np(p1, line_start, line_dir)
                p2_proj = project_point_to_line_np(p2, line_start, line_dir)
                new_constraint_points.append(p1_proj)
                new_constraint_points.append(p2_proj)
            new_constraint_points = np.array(new_constraint_points)
            all_plane_constraint_points_map[i] = new_constraint_points

        if True:
            all_valid_triplets = self.compute_edge_adjacency_global(
                all_plane_constraint_points_map, all_plane_constraint_edges_map, all_plane_constraint_edge_pids_map)

            intersection_vertex = []
            valid_triplets_cleaned = []
            for triplet in all_valid_triplets:
                p0, p1, p2 = triplet
                p0_plane = plane_parameters[p0].cpu().numpy()
                p1_plane = plane_parameters[p1].cpu().numpy()
                p2_plane = plane_parameters[p2].cpu().numpy()
                vertex = intersect_three_planes(p0_plane, p1_plane, p2_plane)
                if vertex is not None and not np.isnan(vertex).any():
                    intersection_vertex.append(vertex)
                    valid_triplets_cleaned.append(triplet)
            intersection_vertex = np.array(intersection_vertex)
            all_valid_triplets_list = valid_triplets_cleaned
            intersection_vertex = np.array(intersection_vertex)

        for i in selected_plane_ids:
            constraint_points = all_plane_constraint_points_map[i]
            constraint_edges = all_plane_constraint_edges_map[i]
            constraint_edge_pids = all_plane_constraint_edge_pids_map[i]
            if len(constraint_points) == 0:
                continue
            m_constraint_points, m_constraint_edges, m_constraint_edge_pids = \
                    refine_edges_by_intersection_vertex(constraint_points, constraint_edges, constraint_edge_pids, 
                                                        all_valid_triplets_list, intersection_vertex)
            all_plane_constraint_points_map[i] = m_constraint_points
            all_plane_constraint_edges_map[i] = m_constraint_edges
            all_plane_constraint_edge_pids_map[i] = m_constraint_edge_pids

        if True:
            selected_plane_ids_importance = np.zeros_like(selected_plane_ids)  
            # Visualize images associated with the selected planes.
            img_path = os.path.join(path, "selected_planes_related_imgs")
            os.makedirs(img_path, exist_ok=True)
            for plane_id in selected_plane_ids:
                if plane_id not in np.unique(plane_neighbor_pairs):
                    print(f"Plane {plane_id} has no neighboring planes, skipping boundary processing.")
                    continue
                related_imgs = []
                for cam_id, plane_map in enumerate(self.plane_maps):

                    view_boundary_pair_pids_map = all_view_boundary_pair_pids_map[cam_id]

                    gt_image, _ = self.cameras[cam_id].get_image()
                    gt_image = gt_image.permute(1,2,0).detach().cpu().numpy() 
                    if gt_image.max() <= 1.0:
                        gt_image = (gt_image * 255).astype(np.uint8)
                    plane_map_np = plane_map.cpu().numpy()
                    plane_mask = (plane_map_np == plane_id).astype(np.uint8)*255
                    if plane_mask.sum() > 0:
                        overlay = gt_image.copy()
                        red_mask = np.zeros_like(gt_image)
                        red_mask[..., 0] = 255
                        alpha = 0.7
                        overlay = np.where(plane_mask[..., None] == 255,
                                        (gt_image * (1 - alpha) + red_mask * alpha).astype(np.uint8),
                                        gt_image)

                        boundary_i = extract_ordered_boundary(plane_mask)
                        N = boundary_i.shape[0]
                        paired_vis_uvs = np.zeros_like(plane_mask)
                        for k in range(N):
                            curr_p_2d = boundary_i[k]
                            curr_p_2d = (curr_p_2d[0], curr_p_2d[1])
                            pids_curr = view_boundary_pair_pids_map.get(curr_p_2d, None)
                            if pids_curr is not None:
                                paired_vis_uvs[curr_p_2d[0], curr_p_2d[1]] = 255
                        kernel = np.ones((3, 3), np.uint8) 
                        paired_vis_uvs_thick = cv2.dilate(paired_vis_uvs.astype(np.uint8), kernel, iterations=2)
                        green_mask = np.zeros_like(gt_image)
                        green_mask[..., 1] = 255
                        if paired_vis_uvs.sum() == 0:
                            continue
                        overlay = np.where(paired_vis_uvs_thick[..., None] == 255,
                                        (green_mask).astype(np.uint8),
                                        overlay)
                        related_imgs.append(overlay)
                N = len(related_imgs)
                if N == 0:
                    continue
                H, W = related_imgs[0].shape[:2]
                cols = int(np.ceil(np.sqrt(N)))
                rows = int(np.ceil(N / cols))
                canvas = np.zeros((rows * H, cols * W, 3), dtype=np.uint8)
                for idx, img in enumerate(related_imgs):
                    r = idx // cols
                    c = idx % cols
                    canvas[r*H:(r+1)*H, c*W:(c+1)*W, :] = img
                plt.imsave(f"{img_path}/plane_{plane_id}_all_overlay.png", canvas)
                selected_plane_ids_importance[plane_id] = N
            sorted_selected_plane_ids = sorted(selected_plane_ids, key=lambda x: -selected_plane_ids_importance[x])
            print("Num of planes to be postprocessed:", len(sorted_selected_plane_ids))

        max_plane_idx = np.unique(sorted_selected_plane_ids).max().item()
        color_vis = random_color(max_plane_idx + 100)
        colorMap_vis = color_vis(max_plane_idx + 10)

        all_constraint_points = []
        all_constraint_edges = []
        all_constraint_edge_pids = []
        all_planes_boundary_points = []
        all_planes_boundary_edges = []
        all_plane_sample_points = []
        all_plane_mesh_vertices = []
        all_plane_mesh_faces = []
        all_plane_vertices_colors = []
        pp_offset = 0
        mp_offset = 0
        print("Start to process each selected_plane's boundary...")

        final_selected_plane_ids = []
        for i in sorted_selected_plane_ids:
            plane_boundary_points = []
            plane_boundary_edges = []
            plane_boundary_pair_pids = []
            for cam_id, current_view in enumerate(views):
                plane_map = self.plane_maps[cam_id]

                view_boundary_pair_pids_map = all_view_boundary_pair_pids_map[cam_id]
                plane_map = self.plane_maps[cam_id]
                mask_i = (plane_map == i)

                if not mask_i.any():
                    continue

                # Process each view boundary.
                boundary_i_2d, boundary_i_edges = extract_all_ordered_boundaries_simple(mask_i)
                boundary_i_2d = torch.from_numpy(boundary_i_2d).long().to(device)  # (N,2)
                boundary_i_2d_params = self.get_plane_parameters[i].unsqueeze(0).repeat(boundary_i_2d.shape[0],1)  # (N,4)
                boundary_i_3d, valid_mask = reproject_to_world_coords_with_real_depth(boundary_i_2d, boundary_i_2d_params, current_view)
                boundary_i_pair_pids = []
                if not valid_mask.all():
                    print(f"Warning: plane {i} in view {current_view.image_name} has invalid boundary points after reprojection.")
                    continue

                if len(boundary_i_3d) == 0:
                    continue

                plane_normal = plane_parameters[i][:3].detach().cpu().numpy()
                centroid = boundary_i_3d.mean(dim=0)
                direction = current_view.camera_center.detach().cpu().numpy() - centroid.detach().cpu().numpy()
                if plane_normal.dot(direction) / (np.linalg.norm(plane_normal)*np.linalg.norm(direction)+1e-8) < 0.2:
                    print(f"Mask {i}: plane normal too oblique to view, skipping")
                    continue

                N = boundary_i_3d.shape[0]
                for k in range(N):
                    curr_p_2d = boundary_i_2d[k].detach().cpu().numpy()
                    curr_p_2d = (curr_p_2d[0], curr_p_2d[1])
                    pids_curr = view_boundary_pair_pids_map.get(curr_p_2d, None)
                    if pids_curr is None:
                        boundary_i_pair_pids.append((-1,-1))
                    else:
                        boundary_i_pair_pids.append(pids_curr)

                boundary_i_pair_pids = np.stack(boundary_i_pair_pids, axis=0)
                boundary_i_points = boundary_i_3d.detach().cpu().numpy()
                boundary_i_edges = np.array(boundary_i_edges)

                if has_any_self_intersection(boundary_i_points, boundary_i_edges):
                    print(f"Boundary of (plane_{i}, view_{current_view.image_name}) has self-intersection.")
                    boundary_i_points, boundary_i_edges, boundary_i_pair_pids = resolve_self_intersection(boundary_i_points, boundary_i_edges, boundary_i_pair_pids)
                    if has_any_self_intersection(boundary_i_points, boundary_i_edges):
                        print(f"Warning: Boundary of (plane_{i}, view_{current_view.image_name}) still has self-intersection after resolution.")
                        continue

                if len(plane_boundary_points) == 0:
                    plane_boundary_points = boundary_i_points
                    plane_boundary_edges = boundary_i_edges
                    plane_boundary_pair_pids = boundary_i_pair_pids
                else:
                    plane_boundary_points, plane_boundary_edges, plane_boundary_pair_pids = \
                        update_plane_boundary_multi_loop(plane_boundary_points,
                                            plane_boundary_edges,
                                            plane_boundary_pair_pids,
                                            boundary_i_points,
                                            boundary_i_edges,
                                            boundary_i_pair_pids)

            # Simplify each plane boundary after the union operation.
            if len(plane_boundary_points) > 0:  
                plane_boundary_points, plane_boundary_edges = \
                    boundary_simplification(plane_boundary_points, plane_boundary_edges, error_threshold=0.01)

                plane_boundary_points, plane_boundary_edges = \
                    filter_sharp_angles(plane_boundary_points, plane_boundary_edges, cos_threshold=0.8)

                if has_any_self_intersection(plane_boundary_points, plane_boundary_edges):
                    print(f"Final Boundary of plane_{i} has self-intersection.")
                    plane_boundary_points, plane_boundary_edges, _ = resolve_self_intersection(plane_boundary_points, plane_boundary_edges, None)
                    if has_any_self_intersection(plane_boundary_points, plane_boundary_edges):
                        print(f"Error1: Final Boundary of plane_{i} still has self-intersection after resolution.")
                        continue

            if len(plane_boundary_points) > 0 and all_plane_constraint_edges_map[i].shape[0] > 0:
                m_constraint_points = all_plane_constraint_points_map[i]
                m_constraint_edges = all_plane_constraint_edges_map[i]
                m_constraint_edge_pids = all_plane_constraint_edge_pids_map[i]

                plane_boundary_points, plane_boundary_edges, _, = \
                    update_plane_boundary_by_constraint_edges2(plane_boundary_points, plane_boundary_edges,
                                                        m_constraint_points, m_constraint_edges, m_constraint_edge_pids)

                plane_boundary_points, plane_boundary_edges = \
                    filter_sharp_angles(plane_boundary_points, plane_boundary_edges, cos_threshold=0.8)

                if has_any_self_intersection(plane_boundary_points, plane_boundary_edges):
                    print(f"Final Boundary of plane_{i} has self-intersection.")
                    plane_boundary_points, plane_boundary_edges, _ = resolve_self_intersection(plane_boundary_points, plane_boundary_edges, None)
                    if has_any_self_intersection(plane_boundary_points, plane_boundary_edges):
                        print(f"Error2: Final Boundary of plane_{i} still has self-intersection after resolution.")

                        continue

                if compute_area_of_polygon(plane_boundary_points, plane_boundary_edges) < 0.02:
                    print(f"Warning: Final Boundary of plane_{i} has very small area, skipping.")
                    continue

            if len(plane_boundary_points) > 0:
                plane_mesh_vertices, plane_mesh_tris = triangulate_multi_loop(plane_boundary_points, plane_boundary_edges, plane_parameters[i][:3].detach().cpu().numpy())
                if plane_mesh_vertices is None or len(plane_mesh_vertices) == 0:
                    continue

                plane_sample_points = sample_points_area_multi_loop(plane_boundary_points, plane_boundary_edges)

                vertices_colors = [colorMap_vis[i]/255. for _ in range(len(plane_mesh_vertices))]
                mesh = o3d.geometry.TriangleMesh()
                mesh.vertices = o3d.utility.Vector3dVector(plane_mesh_vertices)
                mesh.triangles = o3d.utility.Vector3iVector(plane_mesh_tris)
                mesh.vertex_colors = o3d.utility.Vector3dVector(vertices_colors)
                mesh.compute_vertex_normals()

                all_plane_sample_points.append(plane_sample_points)
                all_plane_mesh_vertices.append(plane_mesh_vertices)
                all_plane_mesh_faces.append(plane_mesh_tris + mp_offset)
                all_plane_vertices_colors.append(np.array(vertices_colors))
                mp_offset += len(plane_mesh_vertices)

                all_constraint_points.append(m_constraint_points)
                all_constraint_edges.append(m_constraint_edges + len(np.concatenate(all_constraint_points, axis=0)) - len(m_constraint_points))
                all_constraint_edge_pids.append(m_constraint_edge_pids)

                all_planes_boundary_points.append(plane_boundary_points)
                all_planes_boundary_edges.append(plane_boundary_edges + pp_offset)
                pp_offset += len(plane_boundary_points)

                final_selected_plane_ids.append(i)

        if len(all_constraint_points) > 0:
            all_constraint_points = np.concatenate(all_constraint_points, axis=0)
            all_constraint_edges = np.concatenate(all_constraint_edges, axis=0)
            all_constraint_edge_pids = np.concatenate(all_constraint_edge_pids, axis=0)

            mask = np.isin(all_constraint_edge_pids, final_selected_plane_ids).all(axis=1)
            all_constraint_edges = all_constraint_edges[mask]
            all_constraint_edge_pids = all_constraint_edge_pids[mask]

            all_m_constraint_points, all_m_constraint_edges, all_m_constraint_edge_pids = \
                merge_edges(all_constraint_points, all_constraint_edges, all_constraint_edge_pids)

            valid_mask = [set(triplet).issubset(set(final_selected_plane_ids)) for triplet in all_valid_triplets_list]
            all_valid_triplets_list = [t for t, m in zip(all_valid_triplets_list, valid_mask) if m]
            intersection_vertex = [v for v, m in zip(intersection_vertex, valid_mask) if m]

            all_m_constraint_points, all_m_constraint_edges, _ = \
                refine_edges_by_intersection_vertex(all_m_constraint_points, all_m_constraint_edges, all_m_constraint_edge_pids, 
                                                    all_valid_triplets_list, intersection_vertex)

            # Save final intersections after filtering by the selected planes.

            if len(intersection_vertex) > 0:
                intersection_vertex = np.array(intersection_vertex)
                print(f"Number of intersection vertices before deduplication: {len(intersection_vertex)}")
                # Deduplicate vertices at a spatial precision of 1e-5.
                rounded_vertices = np.round(intersection_vertex, decimals=5)
                _, unique_indices = np.unique(rounded_vertices, axis=0, return_index=True)
                intersection_vertex = intersection_vertex[unique_indices]
                print(f"Number of intersection vertices after deduplication: {len(intersection_vertex)}")
                export_points_as_spheres(intersection_vertex, output_path = f"{path}/all_intersection_vertices_sphere.ply", radius=0.05)
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(intersection_vertex)
                o3d.io.write_point_cloud(f"{path}/all_intersection_vertices.ply", pcd)

                # Save final intersection lines as both line segments and cylinders.
                if len(all_m_constraint_points) > 0 and len(all_m_constraint_edges) > 0:
                    # Remove vertices that are not referenced by any edge.
                    # Use integer edge indices for deduplication and remapping.
                    all_m_constraint_edges = all_m_constraint_edges.astype(np.int32)
                    referenced_indices = np.unique(all_m_constraint_edges)

                    # Remap the retained vertex indices.
                    index_map = np.zeros(all_m_constraint_points.shape[0], dtype=np.int32) - 1
                    index_map[referenced_indices] = np.arange(len(referenced_indices))

                    filtered_points = all_m_constraint_points[referenced_indices]

                    # Map edges to new indices
                    filtered_edges = index_map[all_m_constraint_edges]

                    # Ensure every edge references a retained vertex.
                    if np.any(filtered_edges == -1):
                        print("Error: Some edges point to non-existent vertices during filtering.")

                    line_set = o3d.geometry.LineSet(
                        points=o3d.utility.Vector3dVector(filtered_points),
                        lines=o3d.utility.Vector2iVector(filtered_edges)
                    )
                    o3d.io.write_line_set(f"{path}/all_intersection_lines.ply", line_set)
                    save_edges_as_cylinders(filtered_points, filtered_edges,
                                        os.path.join(path, f"all_intersection_lines_cylinders.ply"))

        if len(all_planes_boundary_points) > 0:
            all_plane_sample_points = np.concatenate(all_plane_sample_points, axis=0)
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(all_plane_sample_points)
            o3d.io.write_point_cloud(os.path.join(path, f"all_planes_sampled_interior_points.ply"), pcd)

            all_plane_mesh_vertices = np.concatenate(all_plane_mesh_vertices, axis=0)
            all_plane_mesh_faces = np.concatenate(all_plane_mesh_faces, axis=0)
            all_plane_vertices_colors = np.concatenate(all_plane_vertices_colors, axis=0)
            mesh = o3d.geometry.TriangleMesh()
            mesh.vertices = o3d.utility.Vector3dVector(all_plane_mesh_vertices)
            mesh.triangles = o3d.utility.Vector3iVector(all_plane_mesh_faces)
            mesh.vertex_colors = o3d.utility.Vector3dVector(all_plane_vertices_colors)
            mesh.compute_vertex_normals()
            o3d.io.write_triangle_mesh(os.path.join(path, f"all_planes_triangulated_mesh.ply"), mesh)

            all_planes_boundary_points = np.concatenate(all_planes_boundary_points, axis=0)
            all_planes_boundary_edges = np.concatenate(all_planes_boundary_edges, axis=0)
            save_boundary_as_ply(all_planes_boundary_points, all_planes_boundary_edges, None,
                            os.path.join(path, f"all_planes_updated_boundaries.ply"))

        return mesh

    def reset_scaling(self):
        xyz = self.get_xyz
        dist = torch.sqrt(torch.clamp_min(distCUDA2(xyz.float().cuda()), 1e-7))
        scaling_new = torch.log(dist)[..., None].repeat(1, 3)
        scaling_new[:, 2] *= 2
        optimizable_tensors = self.replace_tensor_to_optimizer(scaling_new, "scaling")
        self._scaling = optimizable_tensors["scaling"]

    def reset_opacity(self):
        all_opacity = self.get_opacity
        opacities_new = inverse_sigmoid(torch.min(all_opacity, torch.ones_like(all_opacity)*0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}

        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                if stored_state is not None:

                    stored_state["exp_avg"] = torch.zeros_like(tensor)
                    stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                    del self.optimizer.state[group['params'][0]]
                    group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                    self.optimizer.state[group['params'][0]] = stored_state

                    optimizable_tensors[group["name"]] = group["params"][0]
                else:
                    group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                    optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def render_plane_depth_by_view(self, cam_id):
        view = self.cameras[cam_id]
        H, W = self.cameras[0].get_image()[0].shape[-2:]
        points, valid_mask = self.get_view_points(cam_id)   # (H*W,3)
        cam_points = points @ view.world_view_transform[:3,:3] + view.world_view_transform[3,:3]   #(H*W,3)
        depth_z = cam_points[..., 2]
        depth_z[valid_mask==0] = 0
        depth_map = depth_z.reshape(H,W)
        return depth_map

    def render_plane_normal_by_view(self, cam_id):
        view = self.cameras[cam_id]
        H, W = self.cameras[0].get_image()[0].shape[-2:]
        plane_map = self.plane_maps[cam_id]  # (H, W)
        normal_map = self.get_plane_parameters[:, :3][plane_map]  # (H, W, 3)
        return normal_map

    def prune_planes(self, mesh, distance_threshold = 0.1, output_dir=None):
        plane_parameters = self.get_plane_parameters.detach()  # (P, 4)
        plane_normals = plane_parameters[:, :3]  # (P, 3)
        plane_ds = plane_parameters[:, 3]  # (P,)
        mesh_vertices = torch.from_numpy(np.asarray(mesh.vertices)).float().cuda()  # (V, 3)
        old_dummy_id = self.dummy_id

        all_xyz_points, _ = self.get_all_points()                   # (num_images * H/scale * W/scale, 3)
        _, xyz_plane_parameters = self.get_all_plane_parameters()   # (num_images * H/scale * W/scale, 4)
        all_xyz_normals = xyz_plane_parameters[:, :3]               # (num_images * H/scale * W/scale, 3)
        _, xyz_plane_indices = self.get_all_uvs_indices()           # (num_images * H/scale * W/scale,)

        valid_plane_mask = torch.ones(plane_parameters.shape[0], dtype=torch.bool).cuda()
        for i in range(plane_parameters.shape[0]):
            # compute plane_points to mesh_vertices nearest_distance
            plane_points = all_xyz_points[xyz_plane_indices == i]  # (N_i, 3)
            if plane_points.shape[0] == 0:
                valid_plane_mask[i] = False
                continue

            # Process in chunks to avoid OOM
            chunk_size = 5000 # Adjust chunk size as needed
            min_dists = []
            for j in range(0, plane_points.shape[0], chunk_size):
                chunk_points = plane_points[j:j+chunk_size]
                chunk_dist = torch.cdist(chunk_points, mesh_vertices) # (N_chunk, V)
                chunk_min_dist, _ = chunk_dist.min(dim=1)
                min_dists.append(chunk_min_dist)

            if len(min_dists) > 0:
                min_dist = torch.cat(min_dists, dim=0)
            else:
                valid_plane_mask[i] = False
                continue

            if min_dist.mean() > distance_threshold:
                valid_plane_mask[i] = False

        # update plane parameters and related tensors
        updated_plane_params = plane_parameters[valid_plane_mask]  # (P_valid, 4), no dummy plane
        dummy_plane = torch.tensor([[0.0, 0.0, 1.0, 0.0]]).float().cuda()  # background plane
        plane_parameters_pad = torch.cat([updated_plane_params, dummy_plane], dim=0)  # (num_planes+1, 4)
        new_dummy_id = plane_parameters_pad.shape[0] - 1
        old2new = torch.full((plane_parameters.shape[0],), new_dummy_id, dtype=torch.long).cuda()
        old2new[valid_plane_mask] = torch.arange(valid_plane_mask.sum(), dtype=torch.long).cuda()

        quaternions, plane_ds = self.set_plane_parameters(plane_parameters_pad)
        self.plane_rotations = self.replace_tensor_to_optimizer(quaternions, "plane_rotations")["plane_rotations"]
        self.plane_ds = self.replace_tensor_to_optimizer(plane_ds, "plane_ds")["plane_ds"]
        updated_plane_maps = old2new[self.plane_maps] # (num_images, H, W)
        self.plane_maps = updated_plane_maps  # (num_images, H, W)
        self.dummy_id = old2new[self.dummy_id].item()
        self.plane_labels = self.plane_maps[torch.arange(self.plane_maps.shape[0])[:, None],
                               self.sampled_uvs[:, 0][None, :],
                               self.sampled_uvs[:, 1][None, :]]

        self.compute_topology_pairs(output_dir=None)

        if output_dir is not None:
            self.save_ply(output_dir)
            self.save_plane_map(output_dir)
        print(f"Number of planes after prune: {plane_parameters_pad.shape[0]}")

    def get_mesh(self, depths_tsdf_fusion):
        volume = None
        voxel_size = 0.05
        max_depth = 10.0
        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_size,
            sdf_trunc=4.0*voxel_size,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)

        views = self.cameras
        for idx, view in enumerate(tqdm(views, desc="TSDF Fusion progress")):
            gt_image, _ = view.get_image()
            W, H = gt_image.shape[2], gt_image.shape[1]
            ref_depth = depths_tsdf_fusion[idx].cuda()

            if view.mask is not None:
                ref_depth[view.mask.squeeze() < 0.5] = 0
            ref_depth[ref_depth>max_depth] = 0
            ref_depth = ref_depth.detach().cpu().numpy()

            pose = np.identity(4)
            pose[:3,:3] = view.R.transpose(-1,-2)
            pose[:3, 3] = view.T
            color = o3d.geometry.Image((gt_image.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
            depth = o3d.geometry.Image((ref_depth*1000).astype(np.uint16))
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color, depth, depth_scale=1000.0, depth_trunc=max_depth, convert_rgb_to_intensity=False)
            volume.integrate(
                rgbd,
                o3d.camera.PinholeCameraIntrinsic(W, H, view.Fx, view.Fy, view.Cx, view.Cy),
                pose)

        mesh = volume.extract_triangle_mesh()
        mesh = post_process_mesh(mesh, 1)
        return mesh
