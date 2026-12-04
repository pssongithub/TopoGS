import numpy as np
import torch
import cv2
import open3d as o3d
import matplotlib.pyplot as plt
import os
import math

from utils.plane_utils import *
from utils.graphics_utils import *
from utils.visualize_utils import make_color_array, make_color_array2, make_color_array3

from scipy.ndimage import distance_transform_edt
from scipy.ndimage import binary_dilation
from sklearn.cluster import MeanShift, estimate_bandwidth

from skimage import measure


def meanshift_normals_sklearn(normals, bandwidth=None, quantile=0.2, n_samples=500):
    """
    normals: ``(N, 3)`` NumPy array or torch tensor; tensors are converted automatically.
    bandwidth: Kernel bandwidth. Estimated automatically when ``None``.
    quantile: Quantile used by ``estimate_bandwidth``; smaller values produce more clusters.
    n_samples: Number of samples used to estimate the bandwidth.
    """
    if 'torch' in str(type(normals)):
        normals = normals.detach().cpu().numpy()
    normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-9)

    if bandwidth is None:
        bandwidth = estimate_bandwidth(normals, quantile=quantile, n_samples=min(n_samples, len(normals)))

    ms = MeanShift(bandwidth=bandwidth, bin_seeding=True, cluster_all=True)
    ms.fit(normals)
    labels = ms.labels_              # (N,)
    centers = ms.cluster_centers_
    centers = centers / (np.linalg.norm(centers, axis=1, keepdims=True) + 1e-9)
    return labels, centers, bandwidth


def get_components(new_mask):
    is_tensor = new_mask.dtype == torch.bool
    if is_tensor:
        device = new_mask.device
        new_mask = new_mask.cpu().numpy()

    new_mask = new_mask.astype(np.uint8)
    num_labels, new_label = cv2.connectedComponents(new_mask)
    new_sub_masks = labels_to_masks(new_label)
    if new_label.min() == 0:  # background pixels exist, skip the background mask
        new_sub_masks = new_sub_masks[1:]
    if is_tensor:
        new_sub_masks = torch.from_numpy(new_sub_masks).to(device=device)
    return new_sub_masks

def labels_to_masks(labels):
    """
    Convert a label map to a list of mask dictionaries.
    Args:
        labels: ``(H, W)`` int32 region labels.
    Returns:
        masks: (N,H,W)
    """
    is_tensor = labels.dtype == torch.int32 or labels.dtype == torch.int64
    if is_tensor:
        masks = []
        unique_labels = torch.unique(labels)
        for lab in unique_labels:
            if lab == -1:
                continue
            mask = (labels == lab)
            masks.append(mask)
        masks = torch.stack(masks, dim=0) if masks else torch.zeros((0, labels.shape[0], labels.shape[1]), dtype=torch.bool, device=labels.device)
    else:
        masks = []
        unique_labels = np.unique(labels)
        for lab in unique_labels:
            if lab == -1:
                continue
            mask = (labels == lab)
            masks.append(mask)
        masks = np.stack(masks, axis=0) if masks else np.zeros((0, labels.shape[0], labels.shape[1]), dtype=bool)
    return masks

def masks_to_label(masks):
    """
    Convert a list of mask dictionaries to a label map.
    Args:
        masks: (N,H,W)
    Returns:
        labels: ``(H, W)`` int32 region labels.
    """
    is_tensor = masks.dtype == torch.bool
    H, W = masks[0].shape
    if is_tensor:
        labels = torch.full((H, W), -1, dtype=torch.int32, device=masks.device)
        for i in range(len(masks)):
            labels[masks[i]] = i
    else:
        labels = np.full((H, W), -1, dtype=np.int32)
        for i in range(len(masks)):
            labels[masks[i]] = i
    return labels

def boundary_ratio(mask, connectivity=4):
    """
    mask: Binary ``(H, W)`` image with foreground values in ``{0, 1}`` or ``{0, 255}``.
    connectivity: Either 4 or 8; determines the erosion kernel.
    """
    m = (mask > 0).astype(np.uint8)
    if m.sum() == 0:
        return 0.0

    if connectivity == 4:
        kernel = np.array([[0,1,0],
                           [1,1,1],
                           [0,1,0]], dtype=np.uint8)
    else:
        kernel = np.ones((3,3), np.uint8)

    eroded = cv2.erode(m, kernel, iterations=1)
    boundary = m & (1 - eroded)
    ratio = boundary.sum() / m.sum()
    return float(ratio), boundary

def numpy_mask_iou(masks, iou_threshold=0.8):
    """
    masks: List of np.ndarray [H, W]
    scores: List or np.array of scores
    """
    keep = []
    # sorted by mask area descending

    indices = np.argsort([-mask.sum() for mask in masks])
    while len(indices) > 0:
        i = indices[0]
        keep.append(i)

        remaining_indices = indices[1:]
        if len(remaining_indices) == 0:
            break

        current_mask = masks[i]
        ious = []
        for idx in remaining_indices:
            intersection = np.logical_and(current_mask, masks[idx]).sum()
            overlap = intersection / (masks[idx].sum() + 1e-6)
            ious.append(overlap)

        ious = np.array(ious)
        indices = remaining_indices[ious <= iou_threshold]

    return keep

def split_overlapping_masks(mask_stack):
    """
    Split overlapping masks into disjoint masks.
    Args:
        sam_masks: Mask dictionaries containing a boolean (H, W) segmentation array.
    Returns:
        new_masks: Disjoint boolean masks with shape ``(N, H, W)``.
    """

    if isinstance(mask_stack, list):
        mask_stack = np.stack([m['segmentation'] for m in mask_stack], axis=0)  # (M, H, W)

    H, W = mask_stack.shape[1], mask_stack.shape[2]
    unique_id_map = np.zeros((H, W), dtype=np.int32)
    for idx in range(mask_stack.shape[0]):
        unique_id_map += (mask_stack[idx].astype(np.int32)) << idx

    unique_ids = np.unique(unique_id_map)
    unique_ids = unique_ids[unique_ids != 0]

    new_masks = []
    for uid in unique_ids:
        new_mask = (unique_id_map == uid).astype(np.uint8)
        new_sub_masks = get_components(new_mask)
        new_masks.append(new_sub_masks)
    new_masks = np.concatenate(new_masks, axis=0)  # (N, H, W)

    new_masks = sorted(new_masks, key=lambda x: x.sum(), reverse=True)
    return new_masks


def remove_small_masks(masks, area_thresh=5000, boundary_thresh=0.3):
    """
    Args: 
        masks: (N, H, W) bool mask
        area_thresh: Minimum region area.
        boundary_thresh: Maximum boundary ratio.
    return: (N, H, W) bool mask
    """
    updated_masks = []
    for new_sub_mask in masks:
        if new_sub_mask.sum() < area_thresh:
            continue
        if boundary_ratio(new_sub_mask, connectivity=4)[0] > boundary_thresh:
            continue
        updated_masks.append(new_sub_mask)
    updated_masks = np.stack(updated_masks, axis=0) 
    return updated_masks


def visualize_and_save_masks(final_mask, save_path="0.png"):
    """
    Visualize and save N masks using distinct colors.
    Args:
        final_mask (np.ndarray): (N, H, W) bool mask
        save_path: Destination image path.
    """
    N, H, W = final_mask.shape

    colored_mask = np.zeros((H, W, 3), dtype=np.uint8)
    final_label = np.full((H, W), -1, dtype=np.int32)

    colors = make_color_array3(N)  # (N, 3), range 0...255

    for i in range(N):
        mask = final_mask[i]  # (H, W)
        final_label[mask] = i
        for c in range(3):
            colored_mask[:, :, c] = np.where(mask, colors[i, c], colored_mask[:, :, c])

    plt.imsave(save_path, colored_mask)

    label_path = save_path.replace(".png", "_sam_label.npy")
    np.save(label_path, final_label)
    print(f"Saved plane-segment labels to {label_path}")


def fill_unassigned_pixels(labels, radius = 5, complete=True):
    """
    Args: labels: ``(H, W)`` int32 labels, where ``-1`` means unassigned.
    Returns: A completely assigned ``(H, W)`` int32 label map.
    """
    H, W = labels.shape
    filled = labels.copy()
    num_label = labels.max() + 1
    valid_mask = (labels != -1)
    invalid_mask = ~valid_mask
    if not np.any(valid_mask):
        raise ValueError("Cannot fill labels because no pixels are assigned.")
    if not np.any(invalid_mask):
        return filled

    dists, (ii, jj) = distance_transform_edt(invalid_mask, return_indices=True)

    close_invalid_mask = invalid_mask & (dists < radius)
    filled[close_invalid_mask] = labels[ii[close_invalid_mask], jj[close_invalid_mask]]

    if complete:
        invalid_mask = (filled == -1)
        new_masks = get_components(invalid_mask)
        for new_mask in new_masks:
            new_lab = num_label
            num_label += 1
            filled[new_mask] = new_lab

        if filled.min() == -1:
            raise ValueError("Label filling left unassigned pixels.")
    return filled

def merge_small_gaps(filled, small_thresh = 1000):

    invalid_mask = (filled == -1)
    new_masks = get_components(invalid_mask)
    for new_mask in new_masks:
        border = binary_dilation(new_mask, structure=np.ones((3, 3), dtype=bool)) & ~new_mask
        neighbor_labels = filled[border]
        if new_mask.sum() < small_thresh:
            neighbor_labels = neighbor_labels[neighbor_labels != -1]
            if len(neighbor_labels) > 0:
                unique_labels, counts = np.unique(neighbor_labels, return_counts=True)
                most_frequent_label = unique_labels[np.argmax(counts)]
                filled[new_mask] = most_frequent_label
                continue

    return filled


def merge_masks(masks, area_thresh=5000, boundary_thresh=0.3, connectivity=4):
    """
    Partition the input ``(N, H, W)`` masks into sets A and B:
      A contains small masks or masks with excessive boundary ratios.
      B contains the remaining masks.
    Merge each mask in A into the best matching mask in B.

    Args:
        masks: np.ndarray of shape (N, H, W), dtype=bool or {0,1}
        area_thresh: Minimum region area.
        boundary_thresh: Maximum boundary ratio.
        connectivity: Connectivity used to compute boundaries.

    Returns:
        merged_B_masks: Merged B masks with shape ``(M, H, W)``.
    """
    is_tensor = masks.dtype == torch.bool
    if is_tensor:
        masks = masks.cpu().numpy()

    if masks.ndim != 3:
        raise ValueError("masks must be (N, H, W)")
    N, H, W = masks.shape
    masks_bool = (masks != 0)

    areas = masks_bool.reshape(N, -1).sum(axis=1)
    brs = np.zeros((N,), dtype=float)
    for i in range(N):
        brs[i], _ = boundary_ratio(masks_bool[i], connectivity=connectivity)

    # A and B indices
    idxs_A = [i for i in range(N) if (areas[i] < area_thresh) or (brs[i] > boundary_thresh)]
    idxs_B = [i for i in range(N) if i not in idxs_A]
    all_small_masks = [masks_bool[i] for i in idxs_A]
    all_big_masks = {j: masks_bool[j].copy() for j in idxs_B}
    combined_label_map = np.full((H, W), -1, dtype=np.int32)
    for j in idxs_B:
        combined_label_map[all_big_masks[j]] = j

    if all_big_masks == {}:
        print("Warning: no large regions found; merging all small regions together.")
        merged_masks = np.any(masks_bool, axis=0, keepdims=True).astype(bool) # (1,H,W)
        if is_tensor:
            merged_masks = torch.from_numpy(merged_masks).to(device='cuda' if torch.cuda.is_available() else 'cpu', dtype=torch.bool)
        return merged_masks

    remaining_small_masks = all_small_masks
    while True:
        new_small_masks = []
        merged_any = False

        for small_mask in remaining_small_masks:
            border = binary_dilation(small_mask, structure=np.ones((3, 3), dtype=bool)) & ~small_mask
            neighbor_labels = combined_label_map[border]
            neighbor_labels = neighbor_labels[neighbor_labels >= 0]

            if len(neighbor_labels) > 0:

                best_label = np.bincount(neighbor_labels).argmax()
                all_big_masks[best_label] |= small_mask
                combined_label_map[small_mask] = best_label
                merged_any = True
            else:
                new_small_masks.append(small_mask)

        if not merged_any:
            break
        remaining_small_masks = new_small_masks

    if len(remaining_small_masks) > 0:

        print("Warning: some small regions could not be merged into a large region.")

    merged_masks = list(all_big_masks.values())
    merged_masks = np.stack(merged_masks, axis=0)

    if is_tensor:
        merged_masks = torch.from_numpy(merged_masks).to(device='cuda' if torch.cuda.is_available() else 'cpu', dtype=torch.bool)
    return merged_masks


def second_split_by_normal(masks, normal_image, bandwidth=0.5):
    """
    Subdivide each mask according to normal consistency.
    Args:
        masks: (N,H,W) bool mask
        normal_image: Float32 normal map with shape ``(H, W, 3)``.
    Returns:
        final_masks: (M,H,W) bool mask
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = torch.float32
    is_tensor = masks.dtype == torch.bool
    is_normal_tensor = normal_image.dtype == torch.float32
    normal_image_torch = normal_image
    if not is_normal_tensor:
        normal_image_torch = torch.from_numpy(normal_image).to(device=device, dtype=dtype)

    H, W = normal_image.shape[0], normal_image.shape[1]
    final_masks = [m for m in masks]
    M = 1
    min_cluster_size = 5000
    for i, mask in enumerate(masks):
        if is_tensor:
            mask_torch = mask
        else:
            mask_torch = torch.from_numpy(mask).to(device=device, dtype=torch.bool)

        proj_uvs = torch.nonzero(mask_torch, as_tuple=False)  # (N,2) long
        h = proj_uvs[:, 0].long()
        w = proj_uvs[:, 1].long()
        N = h.numel()

        proj_normals = normal_image_torch[h, w]             # (N,3)

        G_h = (H + M - 1) // M
        G_w = (W + M - 1) // M
        P   = G_h * G_w
        ph = (h // M).clamp(max=G_h - 1)
        pw = (w // M).clamp(max=G_w - 1)
        pidx = ph * G_w + pw

        # -----------------------------

        # -----------------------------
        ones    = torch.ones((N, 1), device=device, dtype=proj_normals.dtype)
        sum_n   = torch.zeros((P, 3), device=device, dtype=proj_normals.dtype)
        count   = torch.zeros((P, 1), device=device, dtype=proj_normals.dtype)
        sum_n.index_add_(0, pidx, proj_normals)
        count.index_add_(0, pidx, ones)
        valid_patch = (count.squeeze(1) > 0)
        count_safe  = count.clamp_min(1.0)
        mean_n      = sum_n / count_safe
        mean_n      = mean_n / (mean_n.norm(dim=1, keepdim=True) + 1e-8)
        mean_n      = mean_n[valid_patch]

        normals_np = mean_n.cpu().numpy()
        labels = np.full((normals_np.shape[0],), -1, dtype=np.int32)
        if normals_np.shape[0] >= 10:
            labels, _, _ = meanshift_normals_sklearn(normals_np, bandwidth=bandwidth)

        # patch label to pixel labels
        patch_labels = torch.full((P,), -1, dtype=torch.int32, device=device)
        patch_labels[valid_patch] = torch.from_numpy(labels).to(device=device, dtype=torch.int32)
        labels = patch_labels[pidx]  # (N,)

        K = int(labels.max().item()) + 1
        plane_masks = []
        for k in range(K):
            idxs = torch.nonzero(labels == k, as_tuple=False).squeeze(1)  # (Nk,)
            hs = h[idxs]
            ws = w[idxs]
            new_mask = torch.zeros((H, W), dtype=torch.bool, device=device)
            new_mask[hs, ws] = True
            new_masks = get_components(new_mask)
            plane_masks.extend(new_masks)
        if len(plane_masks) == 0:
            raise ValueError("Normal-based subdivision produced no planar regions.")
        plane_masks = torch.stack(plane_masks, dim=0)  # (K,H,W)

        merged_masks = plane_masks

        merged_masks = sorted(merged_masks, key=lambda x: x.sum().item(), reverse=True)

        for m_id, sub_mask in enumerate(merged_masks):
            if m_id == 0:
                if is_tensor:
                    final_masks[i] = sub_mask
                else:
                    final_masks[i] = sub_mask.cpu().numpy()
            else:
                if is_tensor:
                    final_masks.append(sub_mask)
                else:
                    final_masks.append(sub_mask.cpu().numpy())
    if is_tensor:
        final_masks = torch.stack(final_masks, dim=0)  # (M,H,W)
        final_masks = final_masks.cpu().numpy()
    else:
        final_masks = np.stack(final_masks, axis=0)  # (M,H,W)
    return final_masks


def extract_ordered_boundary(mask: np.ndarray):
    """
    Extract ordered boundary points from a binary mask.
    Return only the largest external contour when multiple components or holes exist.
    Args:
        mask: Binary image whose foreground is ``True`` or ``1``.
    Returns:
        np.ndarray: Ordered ``(N, 2)`` boundary coordinates in ``(row, col)`` order.
    """

    is_tensor = mask.dtype == torch.bool
    if is_tensor:
        mask = mask.cpu().numpy()
    mask_uint8 = (mask * 255).astype(np.uint8)

    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    sorted_contours = sorted(contours, key=lambda x: len(x), reverse=True) # from biggest to smallest
    boundary = sorted_contours[0].squeeze()
    boundary = boundary[:, ::-1].copy()  # (N, 2), (w,h) -> (h,w)
    return boundary  # (N, 2), (h, w)

def extract_all_ordered_boundaries(mask: np.ndarray):
    """
    Extract all ordered boundaries, including disconnected components and holes.

    Returns:
        points: All boundary points as ``(N, 2)`` ``(row, col)`` coordinates.
        edges: ``(M, 2)`` indices into ``points``.
    """

    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()

    mask_uint8 = (mask.astype(np.uint8) * 255)

    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    all_points = []
    all_edges = []
    current_offset = 0

    for cnt in contours:

        pts = cnt.squeeze(axis=1)

        if pts.ndim < 2 or len(pts) < 3:
            continue

        pts_hw = pts[:, ::-1]

        all_points.append(pts_hw)

        n_pts = len(pts_hw)
        indices = np.arange(n_pts) + current_offset

        loop_edges = np.column_stack([indices, np.roll(indices, -1)])

        all_edges.append(loop_edges)
        current_offset += n_pts

    if not all_points:
        return np.empty((0, 2)), np.empty((0, 2))

    final_points = np.vstack(all_points)
    final_edges = np.vstack(all_edges)

    return final_points, final_edges

def extract_all_ordered_boundaries_simple(mask: np.ndarray):
    """
    Extract all ordered boundaries, including disconnected components and holes.

    Returns:
        points: All boundary points as ``(N, 2)`` ``(row, col)`` coordinates.
        edges: ``(M, 2)`` indices into ``points``.
    """

    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()

    mask_uint8 = (mask.astype(np.uint8) * 255)

    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    all_points = []
    all_edges = []
    current_offset = 0

    for cnt in contours:

        epsilon = 0.005 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)

        pts = approx.squeeze(axis=1)

        if pts.ndim < 2 or len(pts) < 3:
            continue

        pts_hw = pts[:, ::-1]

        all_points.append(pts_hw)

        n_pts = len(pts_hw)
        indices = np.arange(n_pts) + current_offset

        loop_edges = np.column_stack([indices, np.roll(indices, -1)])

        all_edges.append(loop_edges)
        current_offset += n_pts

    if not all_points:
        return np.empty((0, 2)), np.empty((0, 2))

    final_points = np.vstack(all_points)
    final_edges = np.vstack(all_edges)

    return final_points, final_edges
