
import time
from collections import defaultdict

import torch
from sklearn.decomposition import PCA
import numpy as np
from utils.general_utils import quaternion_to_matrix
import open3d as o3d
from scipy.spatial.transform import Rotation as R
import os
import pymeshlab as pml
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree, Delaunay
import random
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from multiprocessing import Pool
from shapely.geometry import Polygon, MultiPolygon, Point, MultiLineString, LineString
from shapely.ops import unary_union, polygonize
from utils.graphics_utils import project_to_image_coords, depth_to_world_coords, project_point_to_line_np
import cv2
import trimesh


class random_color(object):
    """Generate deterministic colors for different planes"""
    def __init__(self, color_num=5000):
        num_of_colors = color_num
        self.colors = ["#"+''.join([random.choice('0123456789ABCDEF') for i in range(6)])
             for j in range(num_of_colors)]

    def __call__(self, ret_n=10):
        assert len(self.colors) > ret_n
        ret_color = np.zeros([ret_n, 3])
        for i in range(ret_n):
            hex_color = self.colors[i][1:]
            ret_color[i] = np.array([int(hex_color[j:j + 2], 16) for j in (0, 2, 4)])
        ret_color[0] *= 0
        return ret_color

# just for initialization

def set_rotation_matrix_from_normal(normals, eps=1e-6):
    normals = normals / (torch.norm(normals, p=2, dim=-1, keepdim=True) + eps)

    basis_vector = torch.zeros_like(normals)
    basis_vector[:, 0] = 1


    x_close = torch.abs(normals[:, 0]) >= 0.99
    basis_vector[x_close] = torch.tensor([0, 1, 0], dtype=normals.dtype, device=normals.device)

    tangents = torch.cross(basis_vector, normals, dim=1)
    tangents_norm = torch.norm(tangents, p=2, dim=-1, keepdim=True)


    invalid_tangent = tangents_norm.squeeze(-1) < eps
    tangents[invalid_tangent] = torch.tensor([1, 0, 0], dtype=normals.dtype, device=normals.device)
    tangents = tangents / (torch.norm(tangents, p=2, dim=-1, keepdim=True) + eps)

    bitangents = torch.cross(normals, tangents, dim=1)
    bitangents = bitangents / (torch.norm(bitangents, p=2, dim=-1, keepdim=True) + eps)

    rotation_matrices = torch.stack([tangents, bitangents, normals], dim=-1)

    return rotation_matrices, tangents, bitangents


def fit_plane_ransac(points, threshold=0.01, max_iter=100):
    best_inliers = []
    best_plane = None
    avg_distance = 0.0
    N = points.shape[0]
    for _ in range(max_iter):

        sample = points[np.random.choice(N, 3, replace=False)]
        p1, p2, p3 = sample
        normal = np.cross(p2 - p1, p3 - p1)
        if np.linalg.norm(normal) < 1e-6:
            continue
        normal = normal / np.linalg.norm(normal)
        d = -normal.dot(p1)
        distances = np.abs(points.dot(normal) + d)
        inliers = np.where(distances < threshold)[0]
        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_plane = (normal, d)
            avg_distance = np.mean(distances)
    return best_plane, best_inliers, avg_distance


def project_points_to_plane_3d(points, plane):
    """
    Projects multiple 3D points onto a specified plane.

    Parameters:
    - points: torch.Tensor of shape (N, 3), representing the coordinates of N points.
    - plane: torch.Tensor of shape (4,), corresponding to the plane equation ax + by + cz + d = 0.

    Returns:
    - torch.Tensor of shape (N, 3), representing the coordinates of the projected points.
    """
    # Compute the squared norm of the plane's normal vector (a, b, c)
    norm_sq = torch.sum(plane[:3] ** 2)

    # Compute the signed distance from each point to the plane.
    # For each point (x, y, z), the distance is a*x + b*y + c*z + d.
    distances = torch.matmul(points, plane[:3]) + plane[3]

    # Compute the projection for each point.
    # We subtract (distance / norm_sq) scaled by the normal vector from each point.
    # The distances tensor is reshaped to (N, 1) to enable broadcasting.
    projected_points = points - (distances / norm_sq).unsqueeze(1) * plane[:3]

    return projected_points


# just for initialization


def save_vg_with_plane_idx(
        all_sampled_colors,
        all_points,
        all_normals,
        all_plane_idx,
        vis_path,
        vg_name = "planes.vg",
        plane_params = None
    ):
    """
    Write a VG file compatible with ``_read_vg()``.

    Parameters
    ----------
    all_sampled_colors : (N,3)  float32 / torch.Tensor
    all_points         : (N,3)  float32 / torch.Tensor
    all_normals        : (N,3)  float32 / torch.Tensor
    all_plane_idx      : (N,) int64 / torch.Tensor plane labels; -1 denotes background.
    vis_path           : Output directory.
    vg_name            : VG filename.
    plane_params       : (M,4)  float32 | None
        - **None**: fit every label with ``fit_and_project_to_plane``.
          This preserves the original fitting behavior.
        - **ndarray**: use the supplied plane parameters directly; M must cover
          all valid labels, with row *k* corresponding to label *k*.
          Remap labels before calling when they are not contiguous and zero-based.

    Notes
    -----
    Group fields are written in this order:
        type -> num_params -> parameters -> label -> color ->
        ``group_num_points``, ID rows, then ``num_children``.
    """

    to_np = lambda x: x.cpu().numpy() if torch.is_tensor(x) else x
    P   = to_np(all_points)          # (N,3)
    C   = to_np(all_sampled_colors)  # (N,3)
    N   = to_np(all_normals)         # (N,3)
    N   = -N
    pid = to_np(all_plane_idx)       # (N,)

    num_points = P.shape[0]
    assert C.shape[0] == N.shape[0] == pid.shape[0] == num_points


    label_to_indices = defaultdict(list)
    for i, label in enumerate(pid):
        if label != -1:
            label_to_indices[int(label)].append(i)


    label_to_plane = {}
    if plane_params is not None:

        plane_params = np.asarray(plane_params, dtype=np.float32)
        assert plane_params.ndim == 2 and plane_params.shape[1] == 4, \
            "`plane_params` must be an (M, 4) array"
        for lab in label_to_indices:
            assert lab < plane_params.shape[0], \
                f"plane_params.shape[0] ({plane_params.shape[0]}) does not cover label {lab}"
            label_to_plane[lab] = plane_params[lab]
    else:

        for lab, idx in label_to_indices.items():
            _, params = fit_and_project_to_plane(P[idx], N[idx])
            label_to_plane[lab] = np.asarray(params, dtype=np.float32)


    label_to_color = {lab: (random.randint(0, 255),
                            random.randint(0, 255),
                            random.randint(0, 255))
                      for lab in label_to_indices}


    os.makedirs(vis_path, exist_ok=True)
    vg_path = os.path.join(vis_path, vg_name)

    with open(vg_path, "w") as f:

        f.write(f"num_points: {num_points}\n")
        for x, y, z in P:
            f.write(f"{x:.6f} {y:.6f} {z:.6f}\n")


        f.write(f"num_colors: {num_points}\n")
        for r, g, b in C:
            f.write(f"{r:.6f} {g:.6f} {b:.6f}\n")


        f.write(f"num_normals: {num_points}\n")
        for nx, ny, nz in N:
            f.write(f"{nx:.6f} {ny:.6f} {nz:.6f}\n")


        f.write(f"num_groups: {len(label_to_indices)}\n")

        for lab, idx in label_to_indices.items():
            r, g, b     = label_to_color[lab]
            a, bb, c, d = label_to_plane[lab]

            f.write("group_type: 0\n")
            f.write("num_group_parameters: 4\n")
            f.write(f"group_parameters: {a:.6f} {bb:.6f} {c:.6f} {d:.6f}\n")
            f.write(f"group_label: segment_{lab}\n")
            f.write(f"group_color: {r} {g} {b}\n")
            f.write(f"group_num_points: {len(idx)}\n")
            f.write(" ".join(map(str, idx)) + "\n")
            f.write("num_children: 0\n")


def compute_d(points, weights, normal):
    """
    Compute the plane offset d that minimizes weighted point-to-plane distance.

    Args:
        points: ``(N, 3)`` torch tensor or NumPy point array.
        weights: ``(N,)`` torch tensor or NumPy weights.
        normal: ``(3,)`` or ``(1, 3)`` torch tensor or NumPy plane normal.

    Returns:
        d: Scalar fitted plane offset.
    """

    is_tensor = isinstance(points, torch.Tensor)

    if is_tensor:
        normal = normal.view(-1)
        dot_prod = torch.matmul(points, normal)
        numerator = torch.sum(weights * dot_prod)
        denominator = torch.sum(weights)
        d = -numerator / (denominator + 1e-8)
        return d
    else:
        points = np.asarray(points)
        weights = np.asarray(weights)
        normal = np.asarray(normal).reshape(-1)
        dot_prod = np.dot(points, normal)
        numerator = np.sum(weights * dot_prod)
        denominator = np.sum(weights)
        d = -numerator / (denominator + 1e-8)
        return d

def fit_and_project_to_plane(xyzs, xyz_normals):
    """
    Fit a plane and project all points onto it while preserving the input type.

    Args:
        xyzs: Point coordinates with shape ``(N, 3)``.
        xyz_normals: Point normals with shape ``(N, 3)``.

    Returns:
        projected_xyzs: Projected ``(N, 3)`` points with the input type.
        plane_params: Plane coefficients ``(a, b, c, d)`` with the input type.
    """
    is_tensor = isinstance(xyzs, torch.Tensor)

    if is_tensor:
        if xyzs.shape[0] < 3:
            raise ValueError("At least three points are required to fit a plane")
        device = xyzs.device
        centroid = xyzs.mean(dim=0, keepdim=True)  # (1, 3)
        centered = xyzs - centroid
        _, _, V = torch.svd(centered)
        normal = V[:, -1]  # (3,)
        normal = normal / torch.norm(normal)
        avg_vertex_normal = xyz_normals.mean(dim=0)
        if torch.dot(avg_vertex_normal, normal) < 0:
            normal = -normal
        d = -torch.dot(normal, centroid.squeeze(0))
        plane_params = torch.cat([normal, d.unsqueeze(0)], dim=0)  # (4,)


        distances = (xyzs @ normal) + d  # (N,)
        projected_xyzs = xyzs - distances.unsqueeze(1) * normal.unsqueeze(0)  # (N, 3)

        return projected_xyzs.to(device), plane_params.to(device)

    else:
        xyzs = np.asarray(xyzs)
        if xyzs.shape[0] < 3:
            raise ValueError("At least three points are required to fit a plane")
        centroid = np.mean(xyzs, axis=0, keepdims=True)
        centered = xyzs - centroid
        _, _, V = np.linalg.svd(centered)
        normal = V[-1, :]  # (3,)
        normal = normal / np.linalg.norm(normal)
        avg_vertex_normal = xyz_normals.mean(axis=0)
        if np.dot(avg_vertex_normal, normal) < 0:
            normal = -normal
        d = -np.dot(normal, centroid.squeeze(0))
        plane_params = np.append(normal, d)  # (4,)


        distances = xyzs @ normal + d  # (N,)
        projected_xyzs = xyzs - np.outer(distances, normal)  # (N, 3)

        return projected_xyzs, plane_params


def compute_alpha(uv_coords, k=3):
    """
    Estimate the alpha parameter from point density.
    Args:
        uv_coords: Point array with shape ``(N, 3)``.
        k: Number of nearest neighbors used for the estimate.
    Returns:
        alpha: Estimated alpha parameter.
    """

    uv_coords = (uv_coords.detach().cpu().numpy() if isinstance(uv_coords, torch.Tensor)
                    else np.asarray(uv_coords, dtype=np.float64))

    tree = cKDTree(uv_coords)
    k_actual = min(k + 1, len(uv_coords))
    dists, _ = tree.query(uv_coords, k=k_actual)
    if dists.ndim == 1 or dists.shape[1] <= 1:
        mean_dist = 0.0
    else:
        dists = dists[:, 1:]
        mean_dist = 5.0 * np.mean(dists)
    alpha = 1.0 / max(mean_dist, 1e-10)
    return alpha


def points3d_to_uv(points3d, normal):

    points3d_np = (points3d.detach().cpu().numpy() if isinstance(points3d, torch.Tensor)
                   else np.asarray(points3d, dtype=np.float64))
    normal_np = (normal.detach().cpu().numpy() if isinstance(normal, torch.Tensor)
                 else np.asarray(normal, dtype=np.float64))


    if len(points3d_np) < 3:
        return np.empty((0, 3), dtype=int), np.empty((0, 2)), np.empty((0,), dtype=int)


    normal_np = normal_np / np.linalg.norm(normal_np)


    tangent = np.array([1.0, 0.0, 0.0])
    if np.allclose(normal_np, tangent):
        tangent = np.array([0.0, 1.0, 0.0])
    tangent = np.cross(normal_np, tangent)
    tangent = tangent / np.linalg.norm(tangent)
    bitangent = np.cross(normal_np, tangent)


    uv_coords = np.column_stack([
        np.dot(points3d_np, tangent),
        np.dot(points3d_np, bitangent)
    ])
    return uv_coords

def alpha_shape_projected_plane(points3d, normal, alpha=None, k=3):
    """
    Build a local plane frame and alpha-shape triangulation from 3D points and a normal.
    Args:
        points3d: Point array with shape ``(N, 3)``.
        normal: Plane normal with shape ``(3,)``.
        alpha: Alpha-shape parameter, estimated from density when ``None``.
        k: Number of nearest neighbors used when ``alpha`` is ``None``.
    Returns:
        triangles: Local triangle indices with shape ``(M, 3)``.
        uv_coords: Projected UV coordinates with shape ``(N, 2)``.
        boundary_indices: Boundary-point indices.
    """
    uv_coords = points3d_to_uv(points3d, normal)


    if alpha is None:
        alpha = compute_alpha(uv_coords, k=k)

    filtered_triangles, boundary_indices = alpha_shape_triangulation_2d(uv_coords, alpha)
    print(f"Final result: {len(filtered_triangles)} triangles, {len(boundary_indices)} boundary points")
    return filtered_triangles, uv_coords, boundary_indices

def alpha_shape_triangulation_2d(uv_coords, alpha):
    """
    Compute an alpha-shape triangulation for 2D points.
    Args:
        uv_coords: Point array with shape ``(N, 2)``.
        alpha: Alpha-shape parameter.
    Returns:
        triangles: Local triangle indices with shape ``(M, 3)``.
        boundary_indices: Boundary-point indices.
    """
    uv_coords = uv_coords.detach().cpu().numpy() if isinstance(uv_coords, torch.Tensor) else np.asarray(uv_coords)

    tri = Delaunay(uv_coords)
    simplices = tri.simplices
    # triangle vertices
    p1 = uv_coords[simplices[:, 0]]
    p2 = uv_coords[simplices[:, 1]]
    p3 = uv_coords[simplices[:, 2]]
    # edges
    a = np.linalg.norm(p1 - p2, axis=1)
    b = np.linalg.norm(p2 - p3, axis=1)
    c = np.linalg.norm(p3 - p1, axis=1)
    # semiperimeter
    s = (a + b + c) / 2.0
    # area
    area = np.sqrt(np.maximum(s * (s - a) * (s - b) * (s - c), 0))
    # circumradius
    with np.errstate(divide='ignore', invalid='ignore'):
        R = a * b * c / (4.0 * area)
    mask = R < (1.0 / alpha)
    triangles = simplices[mask]

    # compute boundaries
    edge_count = defaultdict(int)
    for tri in triangles:
        edges = [
            tuple(sorted((tri[0], tri[1]))),
            tuple(sorted((tri[1], tri[2]))),
            tuple(sorted((tri[2], tri[0]))),
        ]
        for edge in edges:
            edge_count[edge] += 1

    # Boundary edges: edges that appear only once
    boundary_edges = [edge for edge, count in edge_count.items() if count == 1]
    boundary_vertices = set()
    for edge in boundary_edges:
        boundary_vertices.update(edge)

    boundary_indices = np.array(sorted(boundary_vertices), dtype=np.int32)
    return triangles, boundary_indices


# process each plane


# Module-level globals for worker processes
_global_points3d_cpu = None
_global_normals_cpu  = None
_global_idx_cpu      = None


def generate_all_plane_alpha_mesh(points3d, points3d_normals, plane_indices, alphas=None):
    """
    Generate alpha meshes for all planes and record stage timings.
    Args:
        points3d: ``(N, 3)`` points.
        points3d_normals: ``(N, 3)`` normals.
        plane_indices: ``(N, 1)`` plane indices.
        alphas: Per-plane alpha values, estimated automatically when ``None``.
    Returns:
        all_projected_points: All projected points.
        all_plane_params: All plane coefficients.
        triangle_indices: Triangle indices with shape ``(K, 3)``.
        plane_triangles_indices: Per-triangle plane indices.
        boundary_mask: Boundary-point mask.
    """
    t_global_start = time.perf_counter()
    print("Starting mesh generation...")

    all_triangles = []
    all_triangle_plane_ids = []
    all_boundary_pids = []
    num_planes = plane_indices.max().item() + 1
    all_projected_points = []
    all_plane_params = []
    all_points_plane_indices = []

    total_plane_time = 0
    total_proj_time = 0
    total_fit_time = 0
    total_tri_time = 0

    for i in tqdm(range(num_planes)):
        t_plane_start = time.perf_counter()
        mask = (plane_indices == i).view(-1)

        if mask.sum() > 10:
            t_fit_start = time.perf_counter()
            projected_points, plane_params = fit_and_project_to_plane(points3d[mask], points3d_normals[mask])
            t_fit_end = time.perf_counter()
            total_fit_time += t_fit_end - t_fit_start

            t_proj_start = time.perf_counter()
            normal = plane_params[:3]
            normal = normal / torch.norm(normal)
            avg_vertex_normal = points3d_normals[mask].mean(dim=0)
            if torch.dot(avg_vertex_normal, normal) < 0:
                normal = -normal
            t_proj_end = time.perf_counter()
            total_proj_time += t_proj_end - t_proj_start

            t_tri_start = time.perf_counter()
            triangles_local, uv_coords, boundary_local = alpha_shape_projected_plane(
                projected_points, normal, alpha=alphas[i] if alphas is not None else None
            )
            if triangles_local.shape[0] == 0:
                print(f"Alpha shape failed for plane {i}")
                triangles_local = torch.empty((0, 3), dtype=torch.long)
                boundary_local = torch.empty((0,), dtype=torch.long)


            base_idx = sum([pts.shape[0] for pts in all_projected_points])
            triangles_global = torch.as_tensor(triangles_local, dtype=torch.long) + base_idx
            boundary_global = torch.as_tensor(boundary_local, dtype=torch.long) + base_idx
            all_triangles.append(triangles_global)
            all_triangle_plane_ids.append(
                torch.full((triangles_global.shape[0],), i, dtype=torch.long, device=points3d.device)
            )
            all_boundary_pids.append(boundary_global)
            all_projected_points.append(projected_points)
            all_plane_params.append(plane_params)
            all_points_plane_indices.append(
                torch.full((projected_points.shape[0],), i, dtype=torch.long, device=points3d.device)
            )

            t_tri_end = time.perf_counter()
            total_tri_time += t_tri_end - t_tri_start

        t_plane_end = time.perf_counter()
        total_plane_time += t_plane_end - t_plane_start

    t_cat_start = time.perf_counter()
    all_projected_points = torch.cat(all_projected_points, dim=0)
    all_plane_params = torch.stack(all_plane_params, dim=0)
    all_points_plane_indices = torch.cat(all_points_plane_indices, dim=0)
    triangle_indices = torch.cat(all_triangles, dim=0)
    plane_triangles_indices = torch.cat(all_triangle_plane_ids, dim=0)
    all_boundary_pids = torch.cat(all_boundary_pids, dim=0)
    boundary_mask = torch.zeros(all_projected_points.shape[0], dtype=torch.bool, device="cuda")
    boundary_mask[all_boundary_pids] = True
    t_cat_end = time.perf_counter()

    t_global_end = time.perf_counter()


    print("\n========== Alpha mesh timing ==========")
    print(f"Total: {t_global_end - t_global_start:.4f}s")
    print(f"Plane iteration: {total_plane_time:.4f}s")
    print(f"  - Plane fitting and projection: {total_fit_time:.4f}s")
    print(f"  - Normal adjustment: {total_proj_time:.4f}s")
    print(f"  - Alpha-shape triangulation: {total_tri_time:.4f}s")
    print(f"Output concatenation: {t_cat_end - t_cat_start:.4f}s")
    print("=============================================\n")

    return all_projected_points, all_points_plane_indices, all_plane_params, triangle_indices, plane_triangles_indices, boundary_mask


def save_all_plane_alpha_mesh(points3d, indices, plane_indices=None, output_path=None):
    """
    Save alpha meshes for all planes as a PLY file.
    Args:
        points3d: Point array with shape ``(N, 3)``.
        indices: Triangle indices with shape ``(M, 3)``.
        plane_indices: ``(N, 1)`` plane indices.
        output_path: Destination path.
    """

    all_vertices = points3d.detach().cpu().numpy() if isinstance(points3d, torch.Tensor) else np.asarray(points3d, dtype=np.float64)
    all_triangles = indices.detach().cpu().numpy() if isinstance(indices, torch.Tensor) else np.asarray(indices, dtype=np.int32)

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(all_vertices)
    mesh.triangles = o3d.utility.Vector3iVector(all_triangles)


    if plane_indices is not None:

        pts_ins_assignment_np = plane_indices.detach().cpu().numpy() if isinstance(plane_indices, torch.Tensor) else np.asarray(plane_indices, dtype=np.int32)
        

        if pts_ins_assignment_np.ndim > 1:
            pts_ins_assignment_np = pts_ins_assignment_np.squeeze()
        

        max_plane_idx = np.unique(pts_ins_assignment_np).max().item()
        color_vis = random_color(max_plane_idx + 100)
        colorMap_vis = color_vis(max_plane_idx + 10)
        

        pts_color = colorMap_vis[pts_ins_assignment_np] / 255.
        mesh.vertex_colors = o3d.utility.Vector3dVector(pts_color)
    

    o3d.io.write_triangle_mesh(output_path, mesh)


from shapely.geometry import Polygon, LinearRing, LineString
from shapely.ops import unary_union

def project_to_plane(points):
    """Use PCA to project 3D points into a local 2D plane frame"""
    if len(points) < 3:
        # Handle empty or insufficient points case
        return np.zeros((len(points), 2)), np.eye(3)[:, :2], np.zeros(3)

    centroid = points.mean(axis=0)
    centered = points - centroid
    
    # Ensure at least 2D array for SVD
    if centered.ndim == 1:
        centered = centered.reshape(1, -1)

    try:
        # SVD on (N, 3) matrix
        # u: (N, N), s: (M), vh: (3, 3) where M = min(N, 3)
        # If N < 3, full_matrices=True (default) makes u (N, N)
        # vh is always (3, 3) as long as second dim is 3
        _, _, vh = np.linalg.svd(centered)
    except np.linalg.LinAlgError:
         # Fallback for degenerate cases
         return np.zeros((len(points), 2)), np.eye(3)[:, :2], centroid


    # vh shape is (3, 3) generally
    if vh.shape[0] >= 2:
        basis = vh[:2].T  # shape (3,2)
    else:
        # Fallback if vh too small (should not happen for (N, 3))
        basis = np.eye(3)[:, :2]

    points_2d = centered @ basis
    return points_2d, basis, centroid

def unproject_from_plane(points_2d, basis, centroid):
    """2D -> 3D"""
    return points_2d @ basis.T + centroid


def build_geometry_from_edges(pts, edges):
    lines = []
    for edge in edges:
        lines.append(pts[edge])

    mline = MultiLineString(lines)
    polys = list(polygonize(mline))
    return unary_union(polys)

def update_plane_boundary_multi_loop(plane_boundary_points,
                                     plane_boundary_edges,
                                     plane_boundary_pair_pids,
                                     filtered_points,
                                     filtered_edges,
                                     filtered_pair_pids,
                                     shrink=0.01):
    """
    Handle geometry unions containing disconnected loops, islands, or holes.
    """
    

    all_input_pts = np.vstack([plane_boundary_points, filtered_points])
    pts_2d, basis, centroid = project_to_plane(all_input_pts)

    old_n = len(plane_boundary_points)
    old_2d = pts_2d[:old_n]
    new_2d = pts_2d[old_n:]


    old_poly_geom = build_geometry_from_edges(old_2d, plane_boundary_edges)
    new_poly_geom = build_geometry_from_edges(new_2d, filtered_edges)
    

    if not new_poly_geom.is_empty:
        new_poly_geom = new_poly_geom.buffer(-shrink)


    try:
        union_result = unary_union([old_poly_geom, new_poly_geom])
    except Exception as e:
        print(f"Union error: {e}")
        return plane_boundary_points, plane_boundary_edges, plane_boundary_pair_pids


    final_points_2d = []
    final_edges = []
    current_idx_offset = 0


    geoms = union_result.geoms if hasattr(union_result, 'geoms') else [union_result]

    for poly in geoms:
        if poly.is_empty or not hasattr(poly, 'exterior'):
            continue
            

        rings = [poly.exterior] + list(poly.interiors)
        
        for ring in rings:
            coords = np.array(ring.coords[:-1])
            n_pts = len(coords)
            if n_pts < 3: continue
            
            final_points_2d.append(coords)
            

            indices = np.arange(n_pts) + current_idx_offset
            ring_edges = np.column_stack([indices, np.roll(indices, -1)])
            final_edges.append(ring_edges)
            
            current_idx_offset += n_pts

    if not final_points_2d:
        return np.empty((0,3)), np.empty((0,2)), np.array([])


    all_final_2d = np.vstack(final_points_2d)
    all_final_edges = np.vstack(final_edges)
    all_final_3d = unproject_from_plane(all_final_2d, basis, centroid)


    old_tree = cKDTree(old_2d)
    new_tree = cKDTree(new_2d)
    
    pair_pids_final = []
    match_threshold = shrink * 2
    
    for p in all_final_2d:
        dist_old, idx_old = old_tree.query(p)
        dist_new, idx_new = new_tree.query(p)
        
        if dist_old <= dist_new and dist_old < match_threshold:
            pair_pids_final.append(plane_boundary_pair_pids[idx_old])
        elif dist_new < match_threshold:
            pair_pids_final.append(filtered_pair_pids[idx_new])
        else:

            if dist_old < dist_new:
                pair_pids_final.append(plane_boundary_pair_pids[idx_old])
            else:
                pair_pids_final.append(filtered_pair_pids[idx_new])

    if has_any_self_intersection(all_final_3d, all_final_edges):
        print(f"has self-intersection.")
        all_final_3d, all_final_edges, _ = resolve_self_intersection(all_final_3d, all_final_edges, None)
        if has_any_self_intersection(all_final_3d, all_final_edges):
            print(f"Warning: still has self-intersection after resolution.")
            all_final_3d = plane_boundary_points
            all_final_edges = plane_boundary_edges
            pair_pids_final = plane_boundary_pair_pids
    
    return all_final_3d, all_final_edges, np.array(pair_pids_final)

def sample_points_area_multi_loop(plane_boundary_points, plane_boundary_edges, density=1000):
    pts_2d, basis, centroid = project_to_plane(plane_boundary_points)
    poly_geom = build_geometry_from_edges(pts_2d, plane_boundary_edges)
    
    area = poly_geom.area
    if area <= 0.0001:
        print("Warning: Polygon area too small for sampling.")
    num_samples = int(round(area * density))
    if num_samples == 0:
        return np.empty((0, 3))

    sampled_points_list = []
    min_x, min_y, max_x, max_y = poly_geom.bounds
    

    batch_size = max(num_samples, 100) 
    while len(sampled_points_list) < num_samples:

        random_pts = np.random.uniform(
            [min_x, min_y], [max_x, max_y], size=(batch_size, 2)
        )
        

        for pt_coords in random_pts:
            p = Point(pt_coords)
            if poly_geom.contains(p):
                sampled_points_list.append(pt_coords)
            
            if len(sampled_points_list) >= num_samples:
                break
                

    sampled_points_array = np.array(sampled_points_list[:num_samples])
    all_final_3d = unproject_from_plane(sampled_points_array, basis, centroid)
    return all_final_3d

def triangulate_multi_loop(plane_boundary_points, plane_boundary_edges, plane_normal=None):
    if len(plane_boundary_points) == 0:
        return np.empty((0, 3)), np.empty((0, 3))
        
    pts_2d, basis, centroid = project_to_plane(plane_boundary_points)
    poly_geom = build_geometry_from_edges(pts_2d, plane_boundary_edges)
    
    if poly_geom.is_empty:
        return np.empty((0, 3)), np.empty((0, 3))


    try:
        vertices_2d, faces = trimesh.creation.triangulate_polygon(poly_geom)
    except AttributeError:

        all_v = []
        all_f = []
        v_offset = 0
        

        subs = poly_geom.geoms if hasattr(poly_geom, 'geoms') else [poly_geom]
        
        for p in subs:
            if isinstance(p, Polygon):
                v, f = trimesh.creation.triangulate_polygon(p)
                if len(v) == 0 or len(f) == 0: continue
                all_v.append(v)
                all_f.append(f + v_offset)
                v_offset += len(v)
        
        if len(all_v) == 0:
             return np.empty((0, 3)), np.empty((0, 3))
             
        vertices_2d = np.vstack(all_v)
        faces = np.vstack(all_f)


    all_final_3d = unproject_from_plane(vertices_2d, basis, centroid)
    

    all_final_tris = faces

    # Ensure normal consistency if plane_normal is provided
    if plane_normal is not None and len(all_final_tris) > 0:
        # basis columns are U, V axes in 3D
        u, v = basis[:, 0], basis[:, 1]
        current_normal = np.cross(u, v)
        if np.dot(current_normal, plane_normal) < 0:
            # Flip winding order
            all_final_tris = all_final_tris[:, [0, 2, 1]]
    
    return all_final_3d, all_final_tris

def boundary_simplification(points, edges, error_threshold=0.05):
    """
    Simulate QEM-like simplification for boundaries (polylines/polygons).
    Iteratively removes vertices that contribute least to the shape 
    (i.e., vertices that are nearly collinear with neighbors or part of very short edges).
    
    Now supports multiple polygons and holes by analyzing edge connectivity.
    
    Args:
        points: (N, 3) 3D points of the boundary.
        edges: (M, 2) Edges indices.
        error_threshold: Threshold for simplification (distance to line segment).
    """
    if len(points) < 3 or len(edges) < 3:
        return points, edges

    # 1. Reconstruct loops from edges
    # Build adjacency map
    adj = {}
    for u, v in edges:
        if u not in adj: adj[u] = []
        if v not in adj: adj[v] = []
        adj[u].append(v)
        # Assuming directed edges for polygons? 
        # Usually boundary edges are directed cyclic graphs.
        # If undirected, handle accordingly, but typically for polygon boundaries we want directed loops.
    
    # If adj is empty or malformed, fallback or return
    if not adj:
        return points, edges

    visited = set()
    loops = []

    # Try to find all loops
    # Iterating over sorted keys ensures deterministic order
    for start_node in sorted(adj.keys()):
        if start_node in visited:
            continue
        
        # Traverse a loop
        curr = start_node
        path = []
        while curr not in visited:
            visited.add(curr)
            path.append(curr)
            if curr not in adj or not adj[curr]:
                break
            # Pick first neighbor (simple polygon assumption: 1 in, 1 out usually)
            # If multiple neighbors (non-manifold), heuristics needed. 
            # Here assuming simple loops.
            next_node = adj[curr][0]
            curr = next_node
            
            if curr == start_node:
                # Loop closed
                loops.append(path)
                break
            if curr in visited and curr != start_node:
                # Merged into another loop or processed segment?
                # For robust polygon boundaries, this usually shouldn't happen 
                # if edges form disjoint simple polygons.
                break
    
    if not loops:
        # Fallback to original logic if no loops found (e.g. open lines)
        return points, edges

    final_loop_points_indices = [] # List of loops, each loop is list of ORIGINAL indices
    
    # 2. Simplify each loop independently
    for loop_indices in loops:
        # Convert to local list of points/indices that we can modify
        # We work with the indices directly to keep track
        current_loop = list(loop_indices)
        
        while True:
            N = len(current_loop)
            if N <= 3: # Keep at least a triangle
                break

            min_error = float('inf')
            remove_idx_in_loop = -1
            
            # Find the vertex with minimum error to remove
            for i in range(N):
                # Indices in global 'points' array
                idx_prev = current_loop[(i - 1) % N]
                idx_curr = current_loop[i]
                idx_next = current_loop[(i + 1) % N]
                
                p_prev = points[idx_prev]
                p_curr = points[idx_curr]
                p_next = points[idx_next]
                
                vec_line = p_next - p_prev
                dist_sq = np.dot(vec_line, vec_line)
                
                if dist_sq < 1e-12:
                    # Extremely short base edge
                    err = np.linalg.norm(p_curr - p_prev)
                else:
                    # Distance from p_curr to line segment p_prev-p_next
                    # Projection
                    t = np.dot(p_curr - p_prev, vec_line) / dist_sq
                    # clamp t? For simplification, usually yes, we measure deviation from the segment
                    t = np.clip(t, 0.0, 1.0)
                    proj = p_prev + t * vec_line
                    err = np.linalg.norm(p_curr - proj)
                
                if err < min_error:
                    min_error = err
                    remove_idx_in_loop = i
            
            if min_error < error_threshold:
                # Remove the vertex from this loop
                current_loop.pop(remove_idx_in_loop)
            else:
                break
        
        final_loop_points_indices.append(current_loop)

    # 3. Reconstruct global points and edges
    new_points_list = []
    new_edges_list = []
    
    # Map original index to new index (0 to M-1)
    # Actually, we can just stack all points from all loops
    
    current_idx_offset = 0
    for loop in final_loop_points_indices:
        N = len(loop)
        if N < 3: continue
        
        # Add points
        for old_idx in loop:
            new_points_list.append(points[old_idx])
            
        # Add edges (0->1, 1->2, ..., N-1->0) relative to this loop's start
        for i in range(N):
            u = current_idx_offset + i
            v = current_idx_offset + ((i + 1) % N)
            new_edges_list.append([u, v])
            
        current_idx_offset += N

    if len(new_points_list) == 0:
         return np.empty((0, 3)), np.empty((0, 2), dtype=int)

    final_points = np.array(new_points_list)
    final_edges = np.array(new_edges_list)
    

    if has_any_self_intersection(final_points, final_edges):
        print(f"has self-intersection.")
        final_points, final_edges, _ = resolve_self_intersection(final_points, final_edges, None)
        if has_any_self_intersection(final_points, final_edges):
            print(f"Warning: still has self-intersection after resolution.")
    
    return final_points, final_edges

def filter_sharp_angles(plane_points, plane_edges, cos_threshold=0.9):
    """
    Iteratively filter sharp angle vertices.
    Supports multiple disconnected polygons/holes.
    """
    if len(plane_points) < 3 or len(plane_edges) < 3:
        return plane_points, plane_edges

    # 1. Reconstruct loops from edges
    adj = {}
    for u, v in plane_edges:
        if u not in adj: adj[u] = []
        if v not in adj: adj[v] = []
        adj[u].append(v)
    
    if not adj:
        return plane_points, plane_edges

    visited = set()
    loops = []

    # Find all loops
    for start_node in sorted(adj.keys()):
        if start_node in visited:
            continue
        
        curr = start_node
        path = []
        while curr not in visited:
            visited.add(curr)
            path.append(curr)
            if curr not in adj or not adj[curr]:
                break
            next_node = adj[curr][0]
            curr = next_node
            
            if curr == start_node:
                loops.append(path)
                break
            if curr in visited and curr != start_node:
                break
    
    if not loops:
        return plane_points, plane_edges

    final_loop_points = []
    
    # 2. Process each loop
    for loop_indices in loops:
        # Extract points for this loop
        current_loop_points = [plane_points[idx] for idx in loop_indices]
        
        # Iteratively remove sharp vertices
        while True:
            N = len(current_loop_points)
            if N <= 3: # Keep at least a triangle
                break
            
            max_cos = -2.0
            remove_idx = -1

            # Check angles at each vertex
            for k in range(N):
                p_prev = current_loop_points[(k - 1) % N]
                p_curr = current_loop_points[k]
                p_next = current_loop_points[(k + 1) % N]
                
                vec_k_prev = p_prev - p_curr
                vec_k_next = p_next - p_curr
                
                norm_prev = np.linalg.norm(vec_k_prev)
                norm_next = np.linalg.norm(vec_k_next)
                
                # Check degenerate edges (zero length)
                # If zero length edge, we should probably remove one of the points anyway
                if norm_prev < 1e-8 or norm_next < 1e-8:
                    remove_idx = k
                    max_cos = 2.0 # Force remove
                    break
                    
                # Cosine of the angle at p_curr
                cos_theta = np.dot(vec_k_prev, vec_k_next) / (norm_prev * norm_next + 1e-8)
                
                # We want to remove *sharp* angles.
                # Sharp angle means small internal angle? 
                # Wait, let's check the vector definition in original code.
                # Original: vec_k_prev = points[prev_k] - points[k] (curr->prev)
                #           vec_k_next = points[next_k] - points[k] (curr->next)
                # Dot product is (curr->prev) . (curr->next) = |a||b|cos(theta) where theta is the angle at vertex k inside the triangle/polygon corner
                # If angle is sharp (near 0), cos(theta) is near 1.
                # If angle is flat (180), cos(theta) is -1.
                # The original check: if cos_theta > cos_threshold (e.g. 0.9), remove it.
                # Yes, removing vertices with very sharp corners (high cosine, small angle).
                
                if cos_theta > cos_threshold and cos_theta > max_cos:
                    max_cos = cos_theta
                    remove_idx = k
            
            if remove_idx != -1:
                 # Remove the point with the sharpest angle
                current_loop_points.pop(remove_idx)
            else:
                break
        
        final_loop_points.append(current_loop_points)

    # 3. Reconstruct global points and edges
    new_points_list = []
    new_edges_list = []
    
    current_idx_offset = 0
    for loop_pts in final_loop_points:
        N = len(loop_pts)
        if N < 3: continue
        
        for pt in loop_pts:
            new_points_list.append(pt)
            
        for i in range(N):
            u = current_idx_offset + i
            v = current_idx_offset + ((i + 1) % N)
            new_edges_list.append([u, v])
            
        current_idx_offset += N
    
    if len(new_points_list) == 0:
         return np.empty((0, 3)), np.empty((0, 2), dtype=int)

    final_points = np.array(new_points_list)
    final_edges = np.array(new_edges_list)

    if has_any_self_intersection(final_points, final_edges):
        print(f"has self-intersection.")
        final_points, final_edges, _ = resolve_self_intersection(final_points, final_edges, None)
        if has_any_self_intersection(final_points, final_edges):
            print(f"Warning: still has self-intersection after resolution.")
    
    return final_points, final_edges

def compute_area_of_polygon(points, edges):
    if len(points) < 3 or len(edges) < 3:
        return 0.0
    pts_2d, basis, centroid = project_to_plane(points)
    poly_geom = build_geometry_from_edges(pts_2d, edges)
    
    area = poly_geom.area
    return area


def has_any_self_intersection(points, edges):
    """
    Detect self-intersections in a multi-loop edge system.
    
    Args:
        points: Coordinate array with shape ``(N, 2)`` or ``(N, 3)``.
        edges: Edge-index array with shape ``(M, 2)``.
    Returns:
        bool: Whether a self-intersection or topology error exists.
    """
    if len(edges) == 0:
        return False


    segments = [points[edge] for edge in edges]
    ml = MultiLineString(segments)


    if not ml.is_simple:
        return True


    try:


        polys = list(polygonize(ml))
        if not polys:

            return True
            
        for poly in polys:
            if not poly.is_valid:
                return True


        if len(unary_union(ml).geoms) > len(segments):

             return True

    except Exception:
        return True

    return False

def resolve_self_intersection(points, edges, pair_pids):
    """
    Rebuild topology by polygonizing edges to fix intersections, overlaps, and T-junctions.
    Args:
        points: Coordinate array with shape ``(N, 2)`` or ``(N, 3)``.
        edges: Edge-index array with shape ``(M, 2)``.
        pair_pids: Optional ``(N, 2)`` attribute array.
    """
    if len(edges) == 0:
        return points, edges, pair_pids


    segments = []
    for edge in edges:
        p0 = points[edge[0]]
        p1 = points[edge[1]]
        if np.linalg.norm(p0 - p1) > 1e-6:
             segments.append([p0, p1])
             
    if not segments:
         return points, edges, pair_pids
         
    ml = MultiLineString(segments)


    try:
        noded_lines = unary_union(ml)
    except Exception as e:
        # Fallback if unary_union fails
        print(f"Warning: unary_union failed with {e}")
        return points, edges, pair_pids


    polys = list(polygonize(noded_lines))
    if not polys:

        new_points, new_edges = _extract_from_geom(noded_lines)
        # Re-map PIDs for new points
        if pair_pids is not None and len(pair_pids) > 0:
            tree = cKDTree(points)
            _, dist_indices = tree.query(new_points, k=1)
            new_pair_pids = pair_pids[dist_indices]
        else:
            new_pair_pids = None
        return new_points, new_edges, new_pair_pids
        

    merged_poly = unary_union(polys)
    new_points, new_edges = _extract_from_geom(merged_poly)


    tree = cKDTree(points)
    _, dist_indices = tree.query(new_points, k=1)
    if pair_pids is not None and len(pair_pids) > 0:
        new_pair_pids = pair_pids[dist_indices]
    else:
        new_pair_pids = None

    return new_points, new_edges, new_pair_pids

def _extract_from_geom(geom):
    """
    Extract unique vertices and edge indices from Shapely geometry.
    """
    new_points = []
    new_edges = []
    point_map = {}

    def get_pt_idx(pt):

        key = tuple(np.round(pt, decimals=6))
        if key not in point_map:
            point_map[key] = len(new_points)
            new_points.append(pt)
        return point_map[key]


    if isinstance(geom, (Polygon,)):
        geoms = [geom]
    elif hasattr(geom, 'geoms'):
        geoms = geom.geoms
    else:

        geoms = [geom]

    for g in geoms:

        if hasattr(g, 'boundary'):
            boundary = g.boundary
        else:
            boundary = g
            

        if hasattr(boundary, 'geoms'):
            lines = boundary.geoms
        else:
            lines = [boundary]

        for line in lines:
            coords = np.array(line.coords)
            for i in range(len(coords) - 1):
                idx1 = get_pt_idx(coords[i])
                idx2 = get_pt_idx(coords[i+1])
                if idx1 != idx2:
                    new_edges.append([idx1, idx2])

    return np.array(new_points), np.array(new_edges)


def intersect_three_planes(p1, p2, p3):
    """
    Compute the intersection of three planes.
    Each plane is represented by four coefficients ``[A, B, C, D]``.
    """

    M = np.array([
        p1[:3],
        p2[:3],
        p3[:3]
    ])
    

    b = np.array([
        -p1[3],
        -p2[3],
        -p3[3]
    ])
    
    try:

        intersection = np.linalg.solve(M, b)
        return intersection
    except np.linalg.LinAlgError:

        return None

import cv2


def post_process_mesh(mesh, cluster_to_keep=1):
    """
    Post-process a mesh to filter out floaters and disconnected parts
    """
    import copy
    print("post processing the mesh to have {} clusterscluster_to_kep".format(cluster_to_keep))
    mesh_0 = copy.deepcopy(mesh)
    with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Debug) as cm:
            triangle_clusters, cluster_n_triangles, cluster_area = (mesh_0.cluster_connected_triangles())

    triangle_clusters = np.asarray(triangle_clusters)
    cluster_n_triangles = np.asarray(cluster_n_triangles)
    cluster_area = np.asarray(cluster_area)
    n_cluster = np.sort(cluster_n_triangles.copy())[-cluster_to_keep]
    n_cluster = max(n_cluster, 50) # filter meshes smaller than 50
    triangles_to_remove = cluster_n_triangles[triangle_clusters] < n_cluster
    mesh_0.remove_triangles_by_mask(triangles_to_remove)
    mesh_0.remove_unreferenced_vertices()
    mesh_0.remove_degenerate_triangles()
    print("num vertices raw {}".format(len(mesh.vertices)))
    print("num vertices post {}".format(len(mesh_0.vertices)))
    return mesh_0