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
import math
from PIL import Image
from typing import NamedTuple
from scene.pgsr_colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
import numpy as np
import json
from scene.gaussian_model import BasicPointCloud

class CameraInfo(NamedTuple):
    uid: int
    global_id: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    depth_params: dict
    image_path: str
    image_name: str
    depth_path: str
    width: int
    height: int
    fx: float
    fy: float
    xys: list = []
    points3d_list: list = []
    cx: float = None
    cy: float = None

class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str

def getNerfppNorm(cam_info):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1

    translate = -center

    return {"translate": translate, "radius": radius}

def readColmapCameras(cam_extrinsics, cam_intrinsics, depths_params, images_folder, depths_folder):
    cam_infos = []
    for idx, key in enumerate(cam_extrinsics):
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"

        image_path = os.path.join(images_folder, os.path.basename(extr.name))
        image_name = os.path.basename(image_path).split(".")[0]

        n_remove = len(extr.name.split('.')[-1]) + 1
        depth_params = None
        if depths_params is not None:
            try:
                depth_params = depths_params[extr.name[:-n_remove]]
            except:
                print("\n", key, "not found in depths_params")

        depth_path = os.path.join(depths_folder, f"{extr.name[:-n_remove]}.png") if depths_folder != "" else ""

        cam_info = CameraInfo(uid=uid, global_id=idx, R=R, T=T, FovY=FovY, FovX=FovX, depth_params=depth_params,
                              image_path=image_path, image_name=image_name, depth_path=depth_path,
                              width=width, height=height, fx=focal_length_x, fy=focal_length_y,
                              xys=extr.xys, points3d_list=extr.point3D_ids)
        cam_infos.append(cam_info)
    sys.stdout.write('\n')
    return cam_infos

def readScannetppSceneInfo_IPH(path, images, eval):
    """
    Read ScanNet++ iPhone camera poses from COLMAP format.

    Args:
        path: Path to the scene root directory (e.g., /path/to/scene_id)
        images: Not used for ScanNet++
        eval: Whether to use train/test split
    """
    # ScanNet++ iPhone structure: path/iphone/colmap/
    iphone_dir = os.path.join(path, "iphone")
    colmap_dir = os.path.join(iphone_dir, "colmap")
    rgb_dir = os.path.join(iphone_dir, "rgb")
    
    # Check if this is a valid ScanNet++ iPhone scene
    if not os.path.exists(colmap_dir):
        raise FileNotFoundError(f"ScanNet++ iPhone colmap directory not found at {colmap_dir}")
    
    # Read COLMAP camera files
    cameras_intrinsic_file = os.path.join(colmap_dir, "cameras.txt")
    cameras_extrinsic_file = os.path.join(colmap_dir, "images.txt")
    
    if not os.path.exists(cameras_intrinsic_file):
        raise FileNotFoundError(f"COLMAP cameras.txt not found at {cameras_intrinsic_file}")
    if not os.path.exists(cameras_extrinsic_file):
        raise FileNotFoundError(f"COLMAP images.txt not found at {cameras_extrinsic_file}")
    
    # Read intrinsics and extrinsics
    cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)
    cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
    
    # Get camera intrinsic parameters (assuming single camera model)
    camera = next(iter(cam_intrinsics.values()))
    width = camera.width
    height = camera.height
    
    # Parse camera parameters based on model type
    if camera.model == "SIMPLE_PINHOLE":
        fx = fy = camera.params[0]
        cx = camera.params[1]
        cy = camera.params[2]
    elif camera.model == "PINHOLE":
        fx = camera.params[0]
        fy = camera.params[1]
        cx = camera.params[2]
        cy = camera.params[3]
    elif camera.model == "OPENCV":
        # OPENCV model: fx, fy, cx, cy, k1, k2, p1, p2
        fx, fy, cx, cy = camera.params[:4]
    else:
        raise ValueError(f"Unsupported COLMAP camera model: {camera.model}")
    
    # Compute FOV
    FovX = focal2fov(fx, width)
    FovY = focal2fov(fy, height)
    
    # Process all camera poses
    cam_infos = []
    for idx, (img_id, img_meta) in enumerate(sorted(cam_extrinsics.items())):
        # Get rotation and translation from quaternion
        q = img_meta.qvec
        t = img_meta.tvec
        r = qvec2rotmat(q)
        
        # Build camera-to-world matrix
        c2w = np.eye(4)
        c2w[:3, :3] = r
        c2w[:3, 3] = t
        c2w = np.linalg.inv(c2w)  # COLMAP stores world-to-camera, we need camera-to-world
        
        # Convert to the format used in the project
        # Match the format used in readColmapCameras (line 105)
        w2c = np.linalg.inv(c2w)
        R = np.transpose(w2c[:3, :3])
        T = w2c[:3, 3]
        
        # Image path and name
        image_filename = img_meta.name
        image_path = os.path.join(rgb_dir, image_filename)
        image_name = os.path.basename(image_filename).split(".")[0]
        
        cam_info = CameraInfo(
            uid=idx,
            global_id=idx,
            R=R,
            T=T,
            FovY=FovY,
            FovX=FovX,
            depth_params=None,
            image_path=image_path,
            image_name=image_name,
            depth_path="",
            width=width,
            height=height,
            fx=fx,
            fy=fy,
            xys=img_meta.xys,
            points3d_list=img_meta.point3D_ids,
            cx=cx,
            cy=cy
        )
        cam_infos.append(cam_info)
    
    # Sort by image name
    cam_infos = sorted(cam_infos, key=lambda x: x.image_name)
    

    step = math.ceil(len(cam_infos) / 200)
    cam_infos = cam_infos[::step]
    print(f"Downsampled iPhone images: selected {len(cam_infos)} images from total (every {step} frame)")
    
    # Split train/test
    if eval:
        # Use every 8th image for testing
        train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % 8 != 0]
        test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % 8 == 0]
    else:
        # Use all for training
        train_cam_infos = cam_infos
        test_cam_infos = []
    
    # Get normalization
    nerf_normalization = getNerfppNorm(train_cam_infos)

    # No point cloud is loaded: gaussian initialization comes entirely from the
    # plane sam_mask/ (see initialize_plane_anchored_gaussians),
    # so the COLMAP points3D are not needed.
    scene_info = SceneInfo(
        point_cloud=None,
        train_cameras=train_cam_infos,
        test_cameras=test_cam_infos,
        nerf_normalization=nerf_normalization,
        ply_path=None
    )

    return scene_info


sceneLoadTypeCallbacks = {
    "ScanNetPP_IPH": readScannetppSceneInfo_IPH
}