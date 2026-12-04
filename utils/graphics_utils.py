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
import math
import numpy as np
from typing import NamedTuple
from chamferdist import ChamferDistance
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from collections import Counter, defaultdict

def ndc_2_cam(ndc_xyz, intrinsic, W, H):
    inv_scale = torch.tensor([[W - 1, H - 1]], device=ndc_xyz.device)
    cam_z = ndc_xyz[..., 2:3]
    cam_xy = ndc_xyz[..., :2] * inv_scale * cam_z
    cam_xyz = torch.cat([cam_xy, cam_z], dim=-1)
    cam_xyz = cam_xyz @ torch.inverse(intrinsic[0, ...].t())
    return cam_xyz

def depth2point_cam(sampled_depth, ref_intrinsic):
    B, N, C, H, W = sampled_depth.shape
    valid_z = sampled_depth
    valid_x = torch.arange(W, dtype=torch.float32, device=sampled_depth.device) / (W - 1)
    valid_y = torch.arange(H, dtype=torch.float32, device=sampled_depth.device) / (H - 1)
    valid_x, valid_y = torch.meshgrid(valid_x, valid_y, indexing='xy')
    # B,N,H,W
    valid_x = valid_x[None, None, None, ...].expand(B, N, C, -1, -1)
    valid_y = valid_y[None, None, None, ...].expand(B, N, C, -1, -1)
    ndc_xyz = torch.stack([valid_x, valid_y, valid_z], dim=-1).view(B, N, C, H, W, 3)  # 1, 1, 5, 512, 640, 3
    cam_xyz = ndc_2_cam(ndc_xyz, ref_intrinsic, W, H) # 1, 1, 5, 512, 640, 3
    return ndc_xyz, cam_xyz

def depth2point_world(depth_image, intrinsic_matrix, extrinsic_matrix):
    # depth_image: (H, W), intrinsic_matrix: (3, 3), extrinsic_matrix: (4, 4)
    _, xyz_cam = depth2point_cam(depth_image[None,None,None,...], intrinsic_matrix[None,...])
    xyz_cam = xyz_cam.reshape(-1,3)

    return xyz_cam

def depth_to_world_coords(pixels, depths, view):
    """
    Args:
        pixels: (N, 2) tensor of pixel coordinates (h,w)
        depths: (N,) tensor of depth values
        view: a view object containing intrinsic parameters and world_view_transform
    """
    fx = view.Fx
    fy = view.Fy
    cx = view.Cx
    cy = view.Cy
    X = (pixels[:, 1].float() - cx) * depths / fx
    Y = (pixels[:, 0].float() - cy) * depths / fy
    Z = depths
    pts_in_cam = torch.stack([X, Y, Z], dim=1)
    pts_in_world = (pts_in_cam - view.world_view_transform[3, :3]) @ view.world_view_transform[:3, :3].T
    return pts_in_world


def depth_pcd2normal(xyz, offset=None, gt_image=None):
    hd, wd, _ = xyz.shape 
    if offset is not None:
        ix, iy = torch.meshgrid(
            torch.arange(wd), torch.arange(hd), indexing='xy')
        xy = (torch.stack((ix, iy), dim=-1)[1:-1,1:-1]).to(xyz.device)
        p_offset = torch.tensor([[0,1],[0,-1],[1,0],[-1,0]]).float().to(xyz.device)
        new_offset = p_offset[None,None] + offset.reshape(hd, wd, 4, 2)[1:-1,1:-1]
        xys = xy[:,:,None] + new_offset
        xys[..., 0] = 2 * xys[..., 0] / (wd - 1) - 1.0
        xys[..., 1] = 2 * xys[..., 1] / (hd - 1) - 1.0
        sampled_xyzs = torch.nn.functional.grid_sample(xyz.permute(2,0,1)[None], xys.reshape(1, -1, 1, 2))
        sampled_xyzs = sampled_xyzs.permute(0,2,3,1).reshape(hd-2,wd-2,4,3)
        bottom_point = sampled_xyzs[:,:,0]
        top_point = sampled_xyzs[:,:,1]
        right_point = sampled_xyzs[:,:,2]
        left_point = sampled_xyzs[:,:,3]
    else:
        bottom_point = xyz[..., 2:hd,   1:wd-1, :]
        top_point    = xyz[..., 0:hd-2, 1:wd-1, :]
        right_point  = xyz[..., 1:hd-1, 2:wd,   :]
        left_point   = xyz[..., 1:hd-1, 0:wd-2, :]
    left_to_right = right_point - left_point
    bottom_to_top = top_point - bottom_point 
    xyz_normal = torch.cross(left_to_right, bottom_to_top, dim=-1)
    xyz_normal = torch.nn.functional.normalize(xyz_normal, p=2, dim=-1)
    xyz_normal = torch.nn.functional.pad(xyz_normal.permute(2,0,1), (1,1,1,1), mode='constant').permute(1,2,0)
    return xyz_normal

def normal_from_depth_image(depth, intrinsic_matrix, extrinsic_matrix, offset=None, gt_image=None):
    # depth: (H, W), intrinsic_matrix: (3, 3), extrinsic_matrix: (4, 4)
    # xyz_normal: (H, W, 3)
    xyz_world = depth2point_world(depth, intrinsic_matrix, extrinsic_matrix) # (HxW, 3)        
    xyz_world = xyz_world.reshape(*depth.shape, 3)
    xyz_normal = depth_pcd2normal(xyz_world, offset, gt_image)

    return xyz_normal


class BasicPointCloud(NamedTuple):
    points : np.array
    colors : np.array
    normals : np.array


def getWorld2View2(R, t, translate=np.array([.0, .0, .0]), scale=1.0):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = R.transpose()
    Rt[:3, 3] = t
    Rt[3, 3] = 1.0

    C2W = np.linalg.inv(Rt)
    cam_center = C2W[:3, 3]
    cam_center = (cam_center + translate) * scale
    C2W[:3, 3] = cam_center
    Rt = np.linalg.inv(C2W)
    return np.float32(Rt)

def getProjectionMatrix(znear, zfar, fovX, fovY):
    tanHalfFovY = math.tan((fovY / 2))
    tanHalfFovX = math.tan((fovX / 2))

    top = tanHalfFovY * znear
    bottom = -top
    right = tanHalfFovX * znear
    left = -right

    P = torch.zeros(4, 4)

    z_sign = 1.0

    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P


def fov2focal(fov, pixels):
    return pixels / (2 * math.tan(fov / 2))

def focal2fov(focal, pixels):
    return 2*math.atan(pixels/(2*focal))

def patch_offsets(h_patch_size, device):
    offsets = torch.arange(-h_patch_size, h_patch_size + 1, device=device)
    return torch.stack(torch.meshgrid(offsets, offsets, indexing='xy')[::-1], dim=-1).view(1, -1, 2)

def patch_warp(H, uv):
    B, P = uv.shape[:2]
    H = H.view(B, 3, 3)
    ones = torch.ones((B,P,1), device=uv.device)
    homo_uv = torch.cat((uv, ones), dim=-1)

    grid_tmp = torch.einsum("bik,bpk->bpi", H, homo_uv)
    grid_tmp = grid_tmp.reshape(B, P, 3)
    grid = grid_tmp[..., :2] / (grid_tmp[..., 2:] + 1e-10)
    return grid

def project_to_image_coords(xyz, view):
    """
    Args:
        xyz: [N,3]
    """

    points_hom = torch.cat([xyz, torch.ones_like(xyz[:, :1])], dim=-1)  # [N, 4]

    points_hom = points_hom @ view.full_proj_transform  # [N, 4]
    w = points_hom[:, 3:4] + 1e-4
    points_ndc = points_hom[:, :3] / w  # [N, 3]

    proj = points_ndc[:, :2]  # [N, 2]

    proj[:, 0] = ((proj[:, 0] + 1) * view.image_width - 1) * 0.5
    proj[:, 1] = ((proj[:, 1] + 1) * view.image_height - 1) * 0.5

    mask = ((proj[:, 0] >= 0) & (proj[:, 0] < view.image_width) & (proj[:, 1] >= 0) & (proj[:, 1] < view.image_height))

    return proj, mask

def reproject_to_world_coords(xy, view, depth=None):
    """
    Convert ``(H, W)`` pixels through NDC to world coordinates; real depth resolves ray scale.
    Args:
        xy: ``(N, 2)`` pixel coordinates in ``(H, W)`` order.
    """

    ndc_x = (xy[:, 0] * 2) / view.image_height - 1
    ndc_y = (xy[:, 1] * 2) / view.image_width - 1
    ndc_z = torch.ones_like(ndc_x)
    ones = torch.ones_like(ndc_x)

    points_ndc = torch.stack([ndc_y, ndc_x, ndc_z, ones], dim=-1)

    # points_world_hom @ view.full_proj_transform = points_ndc
    points_world_hom = points_ndc @ view.full_proj_transform.inverse()

    w = points_world_hom[:, 3:4] + 1e-4
    xyz_world = points_world_hom[:, :3] / w

    return xyz_world

def reproject_to_world_coords_with_real_depth(uvs, plane_params, current_view):
    """
    (H,W) to NDC (-1,1) to xyz worlds (with real depth)
    Args:
        uvs: ``(N, 2)`` pixel coordinates in ``(H, W)`` order.
        plane_params: (N, 4) tensor, used to compute real depth
        current_view: Camera parameters.
    Returns:
        pts_world: (N, 3) tensor
        valid_mask: (N,) tensor, True for valid points
    """
    camera_center = current_view.camera_center 
    sampled_xyzs = reproject_to_world_coords(uvs, current_view)
    directions = sampled_xyzs - camera_center
    directions = directions / torch.norm(directions, dim=-1, keepdim=True)
    global_normal = plane_params[:, :3]
    norms = torch.linalg.norm(global_normal, dim=1, keepdim=True)
    d = plane_params[:, 3]
    a, b, c = global_normal[:, 0], global_normal[:, 1], global_normal[:, 2]
    denominator = (a * directions[:, 0] + b * directions[:, 1] + c * directions[:, 2])
    invalid_mask = (denominator == 0)
    valid_mask = denominator < 0
    if norms.any() < 1e-6:
        raise ValueError("Invalid plane parameters (normal vector is zero).")
    t = torch.zeros_like(denominator)
    a_term = a * camera_center[0]
    b_term = b * camera_center[1]
    c_term = c * camera_center[2]
    num = -(a_term + b_term + c_term + d)
    t = torch.where(denominator < -1e-4, num / denominator, torch.ones_like(denominator)*0.5) 
    pts_world = camera_center + t.unsqueeze(-1) * directions
    return pts_world, valid_mask

def batch_reproject_to_world_coords_with_real_depth(uvs, plane_params, views, chunk_size=100):
    """
    Args:
        uvs: Shared ``(num_uvs, 2)`` pixel coordinates for every view.
        plane_params: Per-pixel plane coefficients with shape ``(num_images, num_uvs, 4)``.
        views: Camera objects, one per image.
        chunk_size: default 20
    Returns:
        pts_world: [num_images, num_uvs, 3]
        valid_mask: [num_images, num_uvs]
    """
    num_images = len(views)
    pts_world_list = []
    valid_mask_list = []
    for i in range(0, num_images, chunk_size):
        end = min(i + chunk_size, num_images)
        views_chunk = views[i:end]
        plane_params_chunk = plane_params[i:end]

        proj_inv = torch.stack([v.full_proj_transform.inverse() for v in views_chunk], dim=0)   # (chunk, 4, 4)
        camera_centers = torch.stack([v.camera_center for v in views_chunk], dim=0)            # (chunk, 3)

        H, W = views_chunk[0].image_height, views_chunk[0].image_width
        ndc_x = (uvs[:, 0] * 2) / H - 1
        ndc_y = (uvs[:, 1] * 2) / W - 1
        ndc_z = torch.ones_like(ndc_x)
        ones  = torch.ones_like(ndc_x)
        points_ndc = torch.stack([ndc_y, ndc_x, ndc_z, ones], dim=-1)   # (num_uvs, 4)

        points_ndc = points_ndc.unsqueeze(0).repeat(len(views_chunk),1,1).contiguous() # (chunk, num_uvs, 4)
        points_world_hom = torch.bmm(points_ndc, proj_inv)  # (chunk, num_uvs, 4)
        w = points_world_hom[..., 3:4] + 1e-4
        sampled_xyzs = points_world_hom[..., :3] / w   # (chunk, num_uvs, 3)

        directions = sampled_xyzs - camera_centers.unsqueeze(1)          # (chunk, num_uvs, 3)
        directions = directions / torch.norm(directions, dim=-1, keepdim=True)

        normals = plane_params_chunk[..., :3]                                         # [chunk, num_uvs, 3]
        norms = torch.linalg.norm(normals, dim=-1, keepdim=True)
        d = plane_params_chunk[..., 3]                                                # [chunk, num_uvs]
        denominator = (directions * normals).sum(dim=-1)                        # (chunk, num_uvs)
        num = -(torch.sum(normals * camera_centers.unsqueeze(1), dim=-1) + d)   # (chunk, num_uvs)
        invalid_mask = denominator == 0
        valid_mask = denominator < 0                                            # (chunk, num_uvs)
        if norms.any() < 1e-6:
            raise ValueError("Invalid plane parameters (normal vector is zero).")
        t = torch.where(denominator < -1e-4, num / denominator, torch.ones_like(denominator)*0.5)  # (chunk, num_uvs)
        pts_world = camera_centers.unsqueeze(1) + t.unsqueeze(-1) * directions  # (chunk, num_uvs, 3)

        pts_world_list.append(pts_world)
        valid_mask_list.append(valid_mask)

        # free memory
        del proj_inv, camera_centers, points_ndc, points_world_hom, sampled_xyzs, directions, normals, norms, d, denominator, num, t

    pts_world = torch.cat(pts_world_list, dim=0)
    valid_mask = torch.cat(valid_mask_list, dim=0)
    return pts_world, valid_mask

# todo
# dc: 0.1
# scannet: 0.01

# todo
# dc: 0.5
# scannet: 0.05

def min_distances(A, B, chunk_size=5000):
    """
    Return the minimum distance from each point in A to B.
    Tile both A and B to limit peak memory.
    """
    M = A.shape[0]
    N = B.shape[0]

    device = A.device
    mins = torch.full((M,), float('inf'), device=device, dtype=A.dtype)

    for a_start in range(0, M, chunk_size):
        a_end = min(a_start + chunk_size, M)
        A_chunk = A[a_start:a_end]  # (chunk_A, 3)

        local_min = torch.full((a_end - a_start,), float('inf'),
                               device=device, dtype=A.dtype)

        for b_start in range(0, N, chunk_size):
            b_end = min(b_start + chunk_size, N)
            B_chunk = B[b_start:b_end]  # (chunk_B, 3)

            d = torch.cdist(A_chunk, B_chunk)     # (chunk_A, chunk_B)
            local_min = torch.minimum(local_min, d.min(dim=1).values)

        mins[a_start:a_end] = local_min

    return mins


def can_merge_iou(plane1, points_i, plane2, points_j, 
                  merge_threshold=0.1, 
                  iou_threshold = 0.5):
    device = points_i.device

    d_i_to_j = min_distances(points_i, points_j)
    overlap_i = (d_i_to_j < merge_threshold).float().mean().item()

    d_j_to_i = min_distances(points_j, points_i)
    overlap_j = (d_j_to_i < merge_threshold).float().mean().item()

    overlap_pass = (overlap_i > 0.5) or (overlap_j > 0.5)
    return overlap_pass

def can_merge_neighbor(plane1, points_i, plane2, points_j, 
                       merge_threshold=0.1, 
                       nei_threshold = 5):
    device = points_i.device

    d_i_to_j = min_distances(points_i, points_j)
    neighbor_i = (d_i_to_j < merge_threshold).float().sum().item()

    d_j_to_i = min_distances(points_j, points_i)
    neighbor_j = (d_j_to_i < merge_threshold).float().sum().item()
    neighbor_pass = (neighbor_i > nei_threshold) and (neighbor_j > nei_threshold)
    return neighbor_pass

# todo
# dc: 0.01
# scannet: 0.005


def get_point_on_plane(plane, eps=1e-6):
    # plane: (4,) Tensor [a, b, c, d]
    a, b, c, d = plane
    if abs(c.item()) > eps:

        z = -d / c
        return torch.tensor([0.0, 0.0, z], device=plane.device)
    elif abs(b.item()) > eps:
        y = -d / b
        return torch.tensor([0.0, y, 0.0], device=plane.device)
    elif abs(a.item()) > eps:
        x = -d / a
        return torch.tensor([x, 0.0, 0.0], device=plane.device)
    else:
        raise ValueError("Invalid plane parameters (normal vector too small)")

def compute_plane_intersection_segment_torch(plane1, pts1, plane2, pts2, eps=1e-6):

    n1 = plane1[:3]
    n2 = plane2[:3]
    p1 = get_point_on_plane(plane1, eps)
    p2 = get_point_on_plane(plane2, eps)

    line_dir = torch.cross(n1, n2)
    norm = torch.norm(line_dir)
    if norm < eps:
        print("[Warn] Planes are parallel or nearly parallel.")
        return None, None, None
    line_dir = line_dir / norm

    A = torch.stack([n1, n2, line_dir], dim=0)
    b = torch.tensor([
        torch.dot(n1, p1),
        torch.dot(n2, p2),
        0.0
    ], dtype=torch.float32, device=A.device)
    try:
        p0 = torch.linalg.solve(A, b)
    except RuntimeError:
        print("[Error] Singular matrix.")
        return None, None, None

    all_pts = torch.cat([pts1, pts2], dim=0)
    proj_lengths = torch.matmul(all_pts - p0, line_dir)
    min_proj = torch.min(proj_lengths)
    max_proj = torch.max(proj_lengths)

    line_start = p0 + min_proj * line_dir
    line_end = p0 + max_proj * line_dir

    return line_start, line_end, line_dir

def sample_coordinates(H: int, W: int, scale: int, device="cuda"):
    """
    H, W: Image height and width.
    scale: Uniform sampling stride.
    Returns: ``(num_samples, 2)`` tensor of ``(h, w)`` pixel coordinates.
    """
    rows = torch.arange(0, H, scale, device=device)
    cols = torch.arange(0, W, scale, device=device)
    grid_h, grid_w = torch.meshgrid(rows, cols, indexing="ij")

    coords = torch.stack([grid_h, grid_w], dim=-1)

    coords = coords.reshape(-1, 2) # (num_samples, 2)
    return coords

from utils.visualize_utils import make_color_map, make_color_map2
def save_boundary_as_ply(points, edges, points_pids=None, path=None):
    is_tensor = isinstance(points, torch.Tensor)
    if is_tensor:
        points = points.cpu().numpy()
        edges = edges.cpu().numpy()
        if points_pids is not None:
            points_pids = points_pids.cpu().numpy()

    colors = np.full((len(points), 3), 0, dtype=np.uint8)
    if points_pids is not None:
        pid_colors = make_color_map2(points_pids)
        for i, p in enumerate(points_pids):
            color = pid_colors[(p[0],p[1])] # 2-dim
            colors[i] = np.array(color, dtype=np.uint8)

    if path is None:
        print("Warning: No path provided for saving boundary PLY file. Using default 'boundary.ply'.")
        path = "boundary.ply"

    with open(path, 'w') as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element edge {len(edges)}\n")
        f.write("property int vertex1\nproperty int vertex2\n")
        f.write("end_header\n")

        for (x, y, z), (r, g, b) in zip(points, colors):
            f.write(f"{float(x)} {float(y)} {float(z)} {int(r)} {int(g)} {int(b)}\n")

        for e in edges:
            f.write(f"{int(e[0])} {int(e[1])}\n")


def is_line(pts: torch.Tensor, line_threshold = 5.0):
    is_line = True
    if pts.shape[0] < 3:

        return False

    pts = pts.float()

    mean = pts.mean(dim=0, keepdim=True)        # (1,2)
    X = pts - mean                              # (Nk,2)
    _, _, V = torch.pca_lowrank(X)
    direction = V[:,0]                          # (2,)

    vecs = pts - mean

    cross = vecs[:,0]*direction[1] - vecs[:,1]*direction[0]
    dists = torch.abs(cross)                    # (Nk,)
    mean_dist = dists.mean()

    if mean_dist > line_threshold:
        return False

    return True

def merge_edges(points, edges, edges_pids):
    """
    Group edges by plane-ID pairs and fit segments to their endpoints.
    Merge only overlapping fitted segments.
    Return the merged points, edges, and plane-ID pairs.

    points: ``(N, 3)`` NumPy array.
    edges: ``(M, 2)`` NumPy array.
    edges_pids: 
        ``(M, 2)`` NumPy array mapping each edge to ``(pid0, pid1)``.
    """

    points = np.asarray(points)
    edges = np.asarray(edges, dtype=int)

    if edges_pids is None:

        return points, edges, edges_pids

    ep = np.asarray(edges_pids)

    group_keys = [tuple(row) for row in ep]

    groups = defaultdict(list)
    for idx, key in enumerate(group_keys):
        groups[key].append(idx)

    new_points = []
    new_edges = []
    new_pids = []
    for key, edge_indices in groups.items():

        verts = np.unique(edges[edge_indices].ravel())
        pts = points[verts]

        if pts.shape[0] == 0:
            continue
        elif pts.shape[0] == 1:

            continue
        elif pts.shape[0] == 2:

            p0, p1 = pts
            idx0 = len(new_points)
            idx1 = len(new_points) + 1
            new_points.extend([p0, p1])
            new_edges.append([idx0, idx1])
            new_pids.append(key)
        else:

            ref_origin = pts.min(axis=0)
            ref_dir = pts.max(axis=0) - ref_origin

            if np.linalg.norm(ref_dir) < 1e-12: continue

            temp_projs = np.dot(pts - ref_origin, ref_dir)
            i_min = np.argmin(temp_projs)
            i_max = np.argmax(temp_projs)

            real_origin = pts[i_min]
            real_end = pts[i_max]
            direction = real_end - real_origin
            norm_sq = np.dot(direction, direction)

            if norm_sq < 1e-12: continue

            intervals = []
            for e_idx in edge_indices:
                p_a = points[edges[e_idx, 0]]
                p_b = points[edges[e_idx, 1]]

                v_a = np.dot(p_a - real_origin, direction) / norm_sq
                v_b = np.dot(p_b - real_origin, direction) / norm_sq
                intervals.append([min(v_a, v_b), max(v_a, v_b)])

            intervals.sort(key=lambda x: x[0])
            merged = []
            if intervals:
                c_start, c_end = intervals[0]
                eps = 1e-7 
                for i in range(1, len(intervals)):
                    n_start, n_end = intervals[i]
                    if n_start <= c_end + eps:
                        c_end = max(c_end, n_end)
                    else:
                        merged.append((c_start, c_end))
                        c_start, c_end = n_start, n_end
                merged.append((c_start, c_end))

            for m_start, m_end in merged:
                p0_new = real_origin + m_start * direction
                p1_new = real_origin + m_end * direction

                idx0 = len(new_points)
                idx1 = len(new_points) + 1
                new_points.extend([p0_new, p1_new])
                new_edges.append([idx0, idx1])
                new_pids.append(key)

    new_points = np.asarray(new_points, dtype=points.dtype)
    new_edges = np.asarray(new_edges, dtype=int)
    new_pids = np.array(new_pids, dtype=ep.dtype)

    return new_points, new_edges, new_pids

def refine_edges_by_intersection_vertex(points, edges, edges_pids, valid_triplet, intersection_vertex):
    points_refined = points.copy()

    pair_to_edges = {}
    for e_idx, (ep0, ep1) in enumerate(edges_pids):

        pair = tuple(sorted((int(ep0), int(ep1))))
        if pair not in pair_to_edges:
            pair_to_edges[pair] = []
        pair_to_edges[pair].append(e_idx)

    point_updates = {} # v_idx -> (min_dist, new_pos)

    for pair, pair_edges in pair_to_edges.items():
        pid0, pid1 = pair

        Pv_closest_D = {}
        for triplet in valid_triplet:
            if pid0 in triplet and pid1 in triplet:

                idx = valid_triplet.index(triplet)
                Pv = intersection_vertex[idx]
                if np.isnan(Pv).any(): continue

                for e_idx in pair_edges:
                    v0_idx, v1_idx = edges[e_idx]

                    dist0 = np.linalg.norm(points_refined[v0_idx] - Pv)
                    dist1 = np.linalg.norm(points_refined[v1_idx] - Pv)

                    if idx not in Pv_closest_D or dist0 < Pv_closest_D[idx][0]:
                        Pv_closest_D[idx] = (dist0, v0_idx, Pv)
                    if idx not in Pv_closest_D or dist1 < Pv_closest_D[idx][0]:
                        Pv_closest_D[idx] = (dist1, v1_idx, Pv)

        for idx, (dist, v_idx, Pv) in Pv_closest_D.items():
            if v_idx not in point_updates or dist < point_updates[v_idx][0]:
                point_updates[v_idx] = (dist, Pv)

    for v_idx, (_, new_pos) in point_updates.items():
        points_refined[v_idx] = new_pos

    return points_refined, edges, edges_pids

# Helper to project p onto infinite line segment ab
def project_point_onto_line(p, a, b):
    ab = b - a
    norm_ab_sq = np.dot(ab, ab)
    if norm_ab_sq < 1e-12:
        return a
    ap = p - a
    t = np.dot(ap, ab) / norm_ab_sq
    projection = a + t * ab
    return projection

# Helper to check if point p is close to line segment ab
def is_close_to_segment(p, a, b, threshold=0.1):
    ab = b - a
    norm_ab_sq = np.dot(ab, ab)
    if norm_ab_sq < 1e-12:
        return np.linalg.norm(p - a) < threshold

    ap = p - a
    t = np.dot(ap, ab) / norm_ab_sq
    t_clamped = np.clip(t, 0.0, 1.0)
    closest = a + t_clamped * ab
    return np.linalg.norm(p - closest) < threshold

def update_plane_boundary_by_constraint_edges2(plane_points, plane_edges, 
                                              constraint_points, constraint_edges, constraint_edge_pids):

    # Pre-computation
    plane_points_refined = plane_points.copy()

    # Calculate lengths of constraint edges
    # Sort constraint edges by length (descending)
    c_p0 = constraint_points[constraint_edges[:, 0]]
    c_p1 = constraint_points[constraint_edges[:, 1]]
    c_lengths = np.linalg.norm(c_p1 - c_p0, axis=1)
    sorted_c_indices = np.argsort(c_lengths)[::-1]

    # Convert plane_edges to list because we might add new edges
    if isinstance(plane_edges, np.ndarray):
        current_plane_edges = plane_edges.tolist()
    else:
        current_plane_edges = list(plane_edges)

    plane_edge_pids = [None] * len(current_plane_edges)

    # Convert plane_points to list of arrays to allow appending new points
    plane_points_list = list(plane_points_refined)

    for c_idx in sorted_c_indices:
        cp0_idx, cp1_idx = constraint_edges[c_idx]
        cp0 = constraint_points[cp0_idx]
        cp1 = constraint_points[cp1_idx]

        c_pids = constraint_edge_pids[c_idx]

        # Iterate over all current plane edges
        # Lock loop range to avoid infinite splitting in one pass
        num_edges_current_pass = len(current_plane_edges)
        i = 0
        while i < num_edges_current_pass:
            if plane_edge_pids[i] is not None:
                i += 1
                continue

            pp0_idx, pp1_idx = current_plane_edges[i]
            pp0 = plane_points_list[pp0_idx] 
            pp1 = plane_points_list[pp1_idx]

            # Uniformly sample points on the edge
            num_samples = 20
            sample_ratios = np.linspace(0, 1, num_samples)
            samples = [pp0 + (pp1 - pp0) * r for r in sample_ratios]

            # Check closeness for each sample
            close_mask = [is_close_to_segment(s, cp0, cp1, threshold=0.1) for s in samples]

            # Find the longest consecutive run of True (close)
            longest_run_len = 0
            longest_run_start = -1

            current_run_len = 0
            current_run_start = -1

            for k, is_close in enumerate(close_mask):
                if is_close:
                    if current_run_len == 0:
                        current_run_start = k
                    current_run_len += 1
                else:
                    if current_run_len > longest_run_len:
                        longest_run_len = current_run_len
                        longest_run_start = current_run_start
                    current_run_len = 0

            if current_run_len > longest_run_len:
                longest_run_len = current_run_len
                longest_run_start = current_run_start

            # If the close segment is too short, ignore
            if longest_run_len < 2:
                i += 1
                continue

            start_idx = longest_run_start
            end_idx = longest_run_start + longest_run_len - 1

            p_start = samples[start_idx]
            p_end = samples[end_idx]

            # Check if start/end matches original endpoints (within tolerance)
            is_start_pp0 = (start_idx == 0) or (np.linalg.norm(p_start - pp0) < 1e-6)
            is_end_pp1 = (end_idx == num_samples - 1) or (np.linalg.norm(p_end - pp1) < 1e-6)

            idx_p_start = -1
            idx_p_end = -1

            if is_start_pp0:
                idx_p_start = pp0_idx
            else:
                idx_p_start = len(plane_points_list)
                plane_points_list.append(p_start)

            if is_end_pp1:
                idx_p_end = pp1_idx
            else:
                idx_p_end = len(plane_points_list)
                plane_points_list.append(p_end)

            # Project the matched segment's endpoints onto the constraint line
            plane_points_list[idx_p_start] = project_point_onto_line(plane_points_list[idx_p_start], cp0, cp1)
            plane_points_list[idx_p_end] = project_point_onto_line(plane_points_list[idx_p_end], cp0, cp1)

            segments = []

            # Part 1: Non-matched front
            if not is_start_pp0:
                segments.append({'ids': [pp0_idx, idx_p_start], 'pid': None})

            # Part 2: Matched middle
            segments.append({'ids': [idx_p_start, idx_p_end], 'pid': c_pids})

            # Part 3: Non-matched back
            if not is_end_pp1:
                segments.append({'ids': [idx_p_end, pp1_idx], 'pid': None})

            # Update edges list
            current_plane_edges[i] = segments[0]['ids']
            plane_edge_pids[i] = segments[0]['pid']

            for seg in segments[1:]:
                current_plane_edges.append(seg['ids'])
                plane_edge_pids.append(seg['pid'])

            i += 1

    # Post-processing: Clean up the geometry using Shapely
    # 1. Project points to local 2D plane
    # 2. Use shapely.ops.polygonize to extract valid polygons
    # 3. Handle self-intersections and overlaps

    current_points_np = np.array(plane_points_list)
    current_edges_np = np.array(current_plane_edges)

    if len(current_points_np) < 3 or len(current_edges_np) < 3:
        return current_points_np, current_edges_np, plane_edge_pids

    try:
        from shapely.geometry import MultiLineString, Polygon, LineString
        from shapely.ops import unary_union, polygonize
        from sklearn.decomposition import PCA
    except ImportError:
        # Fallback if libraries are missing
        return current_points_np, current_edges_np, plane_edge_pids

    # 1. Project to 2D
    pca = PCA(n_components=2)
    current_points_2d = pca.fit_transform(current_points_np)

    # 2. Build MultiLineString
    lines = []
    for u, v in current_edges_np:
        p1 = current_points_2d[u]
        p2 = current_points_2d[v]
        # Ignore degenerate lines
        if np.linalg.norm(p1 - p2) > 1e-6:
            lines.append(LineString([p1, p2]))

    if not lines:
         return current_points_np, current_edges_np, plane_edge_pids

    ml = MultiLineString(lines)

    # 3. Node the lines (resolve intersections)
    noded_ml = unary_union(ml)

    # 4. Polygonize
    polys = list(polygonize(noded_ml))

    if not polys:
         # Failed to extract closed polygons, return as is (or handle open lines)
         return current_points_np, current_edges_np, plane_edge_pids

    # 5. Union polygons to handle overlaps
    merged_poly = unary_union(polys)

    # 6. Extract boundaries and reconstruct 3D points

    # Select the largest polygon if MultiPolygon
    final_poly = merged_poly
    if merged_poly.geom_type == 'MultiPolygon':
        final_poly = max(merged_poly.geoms, key=lambda p: p.area)
    elif merged_poly.geom_type != 'Polygon':
        # Should be Polygon or MultiPolygon, but fallback
        if len(polys) > 0:
             final_poly = max(polys, key=lambda p: p.area)
        else:
             return current_points_np, current_edges_np, plane_edge_pids

    def extract_coords(boundary):
        coords = np.array(boundary.coords)
        if len(coords) > 0: # shapely closes the loop, so last point == first point
             coords = coords[:-1] 
        return coords

    # Check for empty exterior
    if final_poly.is_empty or not hasattr(final_poly, 'exterior') or final_poly.exterior is None:
         return current_points_np, current_edges_np, plane_edge_pids

    ext_coords_2d = extract_coords(final_poly.exterior)

    if len(ext_coords_2d) < 3:
         return current_points_np, current_edges_np, plane_edge_pids

    # Transform back to 3D
    # Inverse transform PCA: 2D -> 3D
    # centered + pt_2d * components_
    # PCA inverse_transform does this automatically
    final_points_3d = pca.inverse_transform(ext_coords_2d)

    final_points_list = final_points_3d.tolist()
    final_edges_list = []
    final_edge_pids = [] 

    N = len(final_points_list)
    for k in range(N):
        u = k
        v = (k + 1) % N
        final_edges_list.append([u, v])
        final_edge_pids.append(None) # PID info lost

    return np.array(final_points_list), np.array(final_edges_list), final_edge_pids


def project_point_to_line_np(x, p0, d):
    """
    x  : (3,)
    p0 : (3,)  line point
    d  : (3,)  unit direction
    """
    t = np.dot(d, x - p0)
    x_proj = p0 + t * d
    return x_proj

def intersect_three_planes(plane_parameters, i, j, k, eps=1e-9):
    """
    Compute the intersection of three planes.
    Plane form: ``a x + b y + c z + d = 0``.

    Returns:
        ndarray shape (3,): Intersection coordinates.
        None: If the system has no unique intersection.
    """
    n1 = plane_parameters[i, :3]
    d1 = plane_parameters[i, 3]
    n2 = plane_parameters[j, :3]
    d2 = plane_parameters[j, 3]
    n3 = plane_parameters[k, :3]
    d3 = plane_parameters[k, 3]

    A = np.stack([n1, n2, n3], axis=0)        # 3x3
    b = -np.array([d1, d2, d3], dtype=float)  # 3,

    detA = np.linalg.det(A)
    if abs(detA) < eps:

        return None

    x = np.linalg.solve(A, b)  # 3,
    return x

import itertools
def get_plane_triplets(all_pids):

    triplets = set(itertools.combinations(all_pids, 3))
    return triplets


def dist_to_line(p, s, e):

    se = e - s

    sp = p - s

    line_mag_sq = torch.sum(se**2, dim=1) + 1e-8

    t = torch.sum(sp * se, dim=1) / line_mag_sq

    projection = s + t.view(-1, 1) * se

    return torch.norm(p - projection, dim=1)
