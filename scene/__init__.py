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
import json
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.gaussian_model import GaussianModel
from arguments import ModelParams
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON


def searchForMaxIteration(folder):
    saved_iters = [int(fname.split("_")[-1]) for fname in os.listdir(folder)]
    return max(saved_iters)


class Scene:

    gaussians : GaussianModel

    def __init__(self, args : ModelParams, gaussians : GaussianModel, load_iteration=None, shuffle=True, 
                 resolution_scales=[1.0], camera_only=False, path=None):
        """
        :param path: sub-directory under the loaded point_cloud/iteration_* folder.
        """
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians
        self.source_path = args.source_path

        if load_iteration is not None:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        self.train_cameras = {}
        self.test_cameras = {}

        if os.path.exists(os.path.join(args.source_path, "iphone")):
            print("Found iphone/colmap folder, assuming ScanNet++ iPhone data set!")
            scene_info = sceneLoadTypeCallbacks["ScanNetPP_IPH"](args.source_path, args.images, args.eval)
        else:
            assert False, "Could not recognize scene type!"

        if not self.loaded_iter:
            json_cams = []
            camlist = []
            if scene_info.test_cameras:
                camlist.extend(scene_info.test_cameras)
            if scene_info.train_cameras:
                camlist.extend(scene_info.train_cameras)
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))
            with open(os.path.join(self.model_path, "cameras.json"), 'w') as file:
                json.dump(json_cams, file)

        self.cameras_extent = scene_info.nerf_normalization["radius"]
        print(f"cameras_extent {self.cameras_extent}")

        for resolution_scale in resolution_scales:
            print("Loading Training Cameras")
            self.train_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.train_cameras, resolution_scale, args)
            print("Loading Test Cameras")
            self.test_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.test_cameras, resolution_scale, args)

            print("computing nearest_id")
            print("Using ScanNet++ nearest view strategy (sequential frames)")
            # For ScanNet++ iPhone, we use sequential frames to find nearest views
            json_cams = []
            cameras = self.train_cameras[resolution_scale]
            num_cams = len(cameras)
            for id, cur_cam in enumerate(cameras):
                json_d = {'ref_name' : cur_cam.image_name, 'nearest_name': []}

                # Next camera (process cyclically)
                other_id_next = (id + 1) % num_cams
                other_cam_next = cameras[other_id_next]
                cur_cam.nearest_id.append(other_id_next)
                cur_cam.nearest_names.append(other_cam_next.image_name)
                json_d["nearest_name"].append(other_cam_next.image_name)

                # Prev camera (process cyclically)
                other_id_prev = (id - 1) % num_cams
                other_cam_prev = cameras[other_id_prev]
                cur_cam.nearest_id.append(other_id_prev)
                cur_cam.nearest_names.append(other_cam_prev.image_name)
                json_d["nearest_name"].append(other_cam_prev.image_name)

                json_cams.append(json_d)

            with open(os.path.join(self.model_path, "multi_view.json"), 'w') as file:
                json.dump(json_cams, file, indent=4)

        image_to_camera_mapping = dict()
        for i, cam in enumerate(self.getTrainCameras()):
            image_to_camera_mapping[os.path.basename(cam.image_path)] = cam
        self.gaussians.image_to_camera_mapping = image_to_camera_mapping
        self.gaussians.cameras = self.getTrainCameras()

        if camera_only:
            return
        elif self.loaded_iter is not None:
            self.load_from_iter(self.loaded_iter, self.cameras_extent, args.sample_scale, path=path)
        else:
            # Plane initialization reads <source_path>/<init_planes_path>/sam_mask/.
            init_dir = os.path.join(args.source_path, args.init_planes_path)
            if os.path.isdir(os.path.join(init_dir, "sam_mask")):
                self.gaussians.initialize_plane_anchored_gaussians(
                    init_dir,
                    self.cameras_extent,
                    args.sample_scale,
                    save_planes_path=self.model_path)
            else:
                print(f"[Scene] plane init dir not found: {os.path.join(init_dir, 'sam_mask')} "
                      f"(set --init_planes_path); skipping plane initialization")

    def save(self, iteration, mask=None):
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(point_cloud_path)
        self.gaussians.save_plane_map(point_cloud_path)

    def load_from_iter(self, iteration, spatial_lr_scale, sample_scale, path=None):
        if path is not None:
            point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration), path)
        else:
            point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.sample_scale = sample_scale
        self.gaussians.spatial_lr_scale = spatial_lr_scale
        self.gaussians.load_ply(point_cloud_path)
        self.gaussians.load_plane_map(point_cloud_path)
        self.gaussians.training_setup(self.gaussians.training_args)
        self.gaussians.compute_topology_pairs()

    def getTrainCameras(self, scale=1.0):
        return self.train_cameras[scale]

    def getTestCameras(self, scale=1.0):
        return self.test_cameras[scale]
