import numpy as np
import torch
from plyfile import PlyData
import trimesh
from trimesh.creation import cylinder
from trimesh.transformations import rotation_matrix
from PIL import Image
import open3d as o3d
import os

# todo: use plane map interserction line to get a Brep-model for additional editting
def visualize_and_save_planes(xyz, normals, plane_indices, output_ply_path):

    from utils.plane_utils import generate_all_plane_alpha_mesh, save_all_plane_alpha_mesh

    is_tensor = torch.is_tensor(plane_indices)
    if not is_tensor:
        plane_indices = torch.from_numpy(plane_indices)
        xyz = torch.from_numpy(xyz)
        normals = torch.from_numpy(normals)

    # select large planes
    device = plane_indices.device
    plane_indices = plane_indices.squeeze(1)
    num_planes = torch.max(plane_indices).item() + 1
    counts = torch.bincount(plane_indices, minlength=num_planes).to(device)  # (P,)
    num_small_planes = (counts < 1).sum().item()
    large_plane_ids = torch.nonzero(counts >= 50, as_tuple=False).squeeze(1)  # (P',)
    print(f"Number of planes before merge: {num_planes}")
    print(f"Number of planes < 50 points: {num_small_planes}")

    mask = torch.isin(plane_indices, large_plane_ids)
    xyz = xyz[mask]
    normals = normals[mask]
    plane_indices = plane_indices[mask]

    all_projected_points, all_points_plane_indices, _, indices, plane_triangles_indices, boundary_mask = generate_all_plane_alpha_mesh(
        xyz, normals, plane_indices
    )
    save_all_plane_alpha_mesh(all_projected_points, indices, all_points_plane_indices, output_ply_path)

from skimage.draw import polygon
import cv2

def make_color_map(plane_ids):
    """Return BGR colors for a set of plane IDs"""
    np.random.seed(0)
    unique_ids = np.unique(plane_ids)
    colors = {pid: tuple((np.random.rand(3)*255).astype(np.uint8).tolist()) for pid in unique_ids if pid>=0}
    colors[-1] = (0,0,0)
    return colors

def make_color_map2(plane_ids):
    """
    Return BGR colors for a set of plane IDs.
      - For shape (N, 2): {(id0, id1): (B, G, R)}
    Colors are uint8 BGR triples; -1 and (-1, -1) always map to black.
    Reversed plane-ID pairs map to the same color.
    """
    arr = np.asarray(plane_ids)
    np.random.seed(0)

    # (N,2)
    pairs = arr.reshape(-1, 2)

    pairs_sorted = np.sort(pairs, axis=1)
    unique_pairs = np.unique(pairs_sorted, axis=0)

    colors = {}
    for p in unique_pairs:

        if np.any(p < 0):
            continue

        color = tuple((np.random.rand(3) * 255).astype(np.uint8).tolist())
        a, b = int(p[0]), int(p[1])

        colors[(a, b)] = color
        colors[(b, a)] = color

    colors[(-1, -1)] = (0, 0, 0)
    return colors


def make_color_array(N):
    """Generate N distinct non-black colors"""
    np.random.seed(0)
    colors = []
    for _ in range(N):
        while True:
            color = tuple((np.random.rand(3)*255).astype(np.uint8).tolist())
            if color != (0,0,0) and color not in colors:
                colors.append(color)
                break
    return np.array(colors)

import colorsys
def make_color_array2(N):
    """
    Generate N muted pastel colors suitable for paper figures.
    Keep the background light so overlaid line segments remain visible.
    """
    np.random.seed(0)
    colors = []

    golden_ratio_conjugate = 0.618033988749895
    hue = np.random.rand()

    for i in range(N):
        hue += golden_ratio_conjugate
        hue %= 1

        s = np.random.uniform(0.3, 0.5)
        l = np.random.uniform(0.7, 0.85)

        r, g, b = colorsys.hls_to_rgb(hue, l, s)
        colors.append([int(r * 255), int(g * 255), int(b * 255)])

    return np.array(colors)

def make_line_color_array(N):
    """
    Generate N dark, saturated, high-contrast colors.
    Use these over muted backgrounds to keep line segments visible.
    """
    np.random.seed(42)
    line_colors = []

    golden_ratio_conjugate = 0.618033988749895
    hue = np.random.rand() 

    for i in range(N):
        hue = (hue + golden_ratio_conjugate) % 1.0

        s = np.random.uniform(0.6, 0.95)
        l = np.random.uniform(0.2, 0.45)

        r, g, b = colorsys.hls_to_rgb(hue, l, s)
        line_colors.append([int(r * 255), int(g * 255), int(b * 255)])

    return np.array(line_colors)


def make_color_array3(N):

    PAPER_COLORS = [
        [0.5, 0.7, 0.95],
        [0.6, 0.9, 0.6],
        [0.95, 0.7, 0.6],
        [0.98, 0.85, 0.6],
        [0.85, 0.7, 0.9],
        [0.98, 0.95, 0.6],
        [0.6, 0.9, 0.9],
        [0.85, 0.75, 0.55],
        [0.98, 0.85, 0.9],

        [0.3, 0.6, 0.9],
        [0.4, 0.8, 0.5],
        [0.9, 0.5, 0.4],
        [0.95, 0.75, 0.4],
        [0.7, 0.5, 0.8],
        [0.95, 0.9, 0.4],
        [0.4, 0.8, 0.8],
        [0.7, 0.55, 0.35],
        [0.95, 0.7, 0.8],

        [0.2, 0.4, 0.8],
        [0.2, 0.7, 0.4],
        [0.8, 0.3, 0.3],
        [0.9, 0.6, 0.2],
        [0.6, 0.3, 0.7],
        [0.9, 0.8, 0.2],
        [0.2, 0.7, 0.7],
        [0.6, 0.4, 0.2],
        [0.9, 0.5, 0.7],

    ]

    OVERFLOW_COLORS = [
        [0.72, 0.72, 0.78], [0.78, 0.75, 0.70], [0.70, 0.78, 0.72],
        [0.80, 0.72, 0.75], [0.75, 0.78, 0.68], [0.68, 0.75, 0.80],
        [0.82, 0.78, 0.72], [0.72, 0.72, 0.82], [0.78, 0.82, 0.72],
        [0.75, 0.70, 0.78], [0.70, 0.80, 0.78], [0.80, 0.75, 0.68],
        [0.68, 0.78, 0.75], [0.78, 0.68, 0.72], [0.72, 0.80, 0.68],
        [0.82, 0.72, 0.68], [0.68, 0.72, 0.78], [0.75, 0.82, 0.78],
        [0.78, 0.72, 0.82], [0.72, 0.78, 0.82], [0.82, 0.78, 0.78],
        [0.65, 0.72, 0.72], [0.72, 0.65, 0.72], [0.72, 0.72, 0.65],
        [0.78, 0.78, 0.82], [0.82, 0.82, 0.75], [0.75, 0.82, 0.82],
        [0.80, 0.80, 0.70], [0.70, 0.70, 0.80], [0.80, 0.70, 0.80],
    ]

    colors = []
    for i in range(N):
        if i < len(PAPER_COLORS):
            colors.append(PAPER_COLORS[i])
        else:
            overflow_index = (i - len(PAPER_COLORS)) % len(OVERFLOW_COLORS)
            colors.append(OVERFLOW_COLORS[overflow_index])
    color_255 = (np.array(colors) * 255).astype(np.uint8)
    return color_255

import matplotlib.pyplot as plt

def save_tensor_as_image(tensor, file_path):
    cv2.imwrite(file_path, cv2.cvtColor(tensor.permute(1, 2, 0).cpu().numpy() * 255, cv2.COLOR_BGR2RGB))

def visualize_image_segments(image, segments, color=(0, 255, 0), thickness=5):
    """
    Draw 2D line segments on an image.
    Args:
        image: An ``(H, W, C)`` NumPy array or torch tensor.
        segments: An ``(M, 4)`` array or tensor of ``(x1, y1, x2, y2)`` rows.
                 A list of coordinate tuples is also accepted.
    """

    if torch.is_tensor(image):
        img_vis = image.detach().cpu().numpy().copy()
    else:
        img_vis = image.copy()

    if torch.is_tensor(segments):
        segments = segments.detach().cpu().numpy()
    else:
        segments = np.array(segments)

    H, W = img_vis.shape[:2]

    for seg in segments:
        x1, y1, x2, y2 = seg #(w,h)

        if not np.all(np.isfinite([x1, y1, x2, y2])):
            continue

        pt1 = (int(round(x1)), int(round(y1)))
        pt2 = (int(round(x2)), int(round(y2)))

        cv2.line(img_vis, pt1, pt2, color, thickness, cv2.LINE_AA)

    return img_vis

def export_points_as_spheres(points, colors=None, radius=0.05, resolution=10, output_path="output_model.ply"):
    """
    Convert 3D points to sphere meshes and save them as PLY.

    Args:
        points: NumPy array with shape ``(N, 3)``.
        colors: Optional ``(N, 3)`` NumPy array with values in ``[0, 1]``.
        radius: Sphere radius.
        resolution: Sphere resolution; higher values increase smoothness and file size.
        output_path: Destination PLY path.
    """

    combined_mesh = o3d.geometry.TriangleMesh()

    print(f"Converting {len(points)} points to spheres...")

    for i in range(len(points)):

        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=resolution)

        sphere.translate(points[i])

        if colors is not None:
            sphere.paint_uniform_color(colors[i])
        else:

            sphere.paint_uniform_color([0.2, 0.5, 0.8])

        combined_mesh += sphere

    o3d.io.write_triangle_mesh(output_path, combined_mesh)
    print(f"Saved mesh to {output_path}")


def cylinder_from_edge(p1, p2, radius=0.1, sections=32, color=None):
    """
    Create a colored cylinder mesh from a line segment.
    """
    p1, p2 = np.array(p1), np.array(p2)
    axis = p2 - p1
    height = np.linalg.norm(axis)
    if height < 1e-8:
        return None

    mesh = cylinder(radius=radius, height=height, sections=sections)

    z_axis = np.array([0, 0, 1.0])
    axis_n = axis / height
    rot = trimesh.geometry.align_vectors(z_axis, axis_n)
    if rot is not None:
        mesh.apply_transform(rot)

    mesh.apply_translation(p1 + axis * 0.5)

    if color is not None:
        mesh.visual.vertex_colors = np.tile(np.array(color, dtype=np.uint8), (len(mesh.vertices), 1))

    return mesh

def save_edges_as_cylinders(points, edges, path, edges_pids=None, thickness=0.03):
    if edges_pids is not None:
        pid_colors = make_color_map2(edges_pids)

    meshes = []
    for i, edge in enumerate(edges):
        p0 = points[edge[0]]
        p1 = points[edge[1]]
        thickness_use = thickness
        if edges_pids is None:
            color = [200, 200, 200, 255]
            thickness_use = thickness/2
        else:
            key = edges_pids[i]
            color = pid_colors[(key[0],key[1])] # 2-dim
            color = list(color) + [255]
            if key[0] == -1 and key[1] == -1:
                thickness_use = thickness/2
            else:
                thickness_use = thickness
        cyl_mesh = cylinder_from_edge(p0, p1, radius=thickness_use, color=color)

        if cyl_mesh is not None:
            meshes.append(cyl_mesh)

    scene_mesh = trimesh.util.concatenate(meshes)
    scene_mesh.export(path)
