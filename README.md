# TopoGS: Planar Reconstruction via Topology-Aware 3D Gaussian Splatting

**Shanshan Pan, Jiale Chen, Yilin Liu, Hui Huang**

[arXiv](https://arxiv.org/abs/2607.16838)

![TopoGS motivation: comparison of planar reconstruction and topology with existing methods](docs/motivation.png)

This repository contains the code for **TopoGS: Planar Reconstruction via Topology-Aware 3D Gaussian Splatting**, developed at the Visual Computing Research Center, Shenzhen University. TopoGS is based on PGSR and extends it with planar geometry and topology optimization.

TopoGS jointly optimizes planar geometry and plane-to-plane topology in a 3D Gaussian Splatting framework. Given calibrated RGB images of one scene, the pipeline predicts monocular depth and normals, initializes planes, trains the model, and exports a connected planar mesh.

## Requirements

The code was tested on:

- Ubuntu 22.04
- Python 3.11
- CUDA 12.1
- PyTorch 2.4.1
- NVIDIA RTX 4090 with 24 GB memory

Clone the repository with its submodules:

~~~bash
git clone --recursive https://github.com/pssongithub/TopoGS.git
cd TopoGS
~~~

Install the system OpenGL library on Ubuntu:

~~~bash
sudo apt-get install libopengl0
~~~

Create the Conda environment and install the Python dependencies:

~~~bash
bash install.sh
conda activate TopoGS
~~~

If the repository was cloned without submodules, initialize them before installation:

~~~bash
git submodule update --init --recursive
~~~

### Model weights

Download the SAM ViT-H checkpoint:

~~~bash
mkdir -p scripts/sam/checkpoint
wget -O scripts/sam/checkpoint/sam_vit_h_4b8939.pth \
  https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
~~~

The Metric3D ViT-Large checkpoint is downloaded automatically on its first run and cached by PyTorch.

## Input scene

ScanNet++ data is not distributed with this repository. Users must request access from the official ScanNet++ website and prepare one scene locally according to its terms of use.

The pipeline expects the following directory structure:

~~~text
<scene>/
└── iphone/
    ├── rgb/
    │   ├── frame_000000.jpg
    │   ├── frame_000010.jpg
    │   └── ...
    ├── intrinsic/
    │   └── intrinsic_depth.txt
    └── colmap/
        ├── cameras.txt
        └── images.txt
~~~

Input requirements:

- RGB images must be 640 x 480.
- cameras.txt and images.txt must use the COLMAP text format.
- The current implementation expects one shared camera.
- intrinsic_depth.txt must contain a 3 x 3 intrinsic matrix, or a 4 x 4 matrix whose upper-left 3 x 3 block is the intrinsic matrix.
- The intrinsic parameters must already be scaled for the 640 x 480 images and must match cameras.txt.
- Every image referenced by images.txt must exist under iphone/rgb.
- Image basenames must contain a numeric frame index.

Only frames registered in images.txt are processed. The training loader sorts registered views by image name and samples them at a fixed stride, retaining at most 200 views. Extra images in iphone/rgb are ignored.

Check a prepared scene before running the GPU pipeline:

~~~bash
python scripts/validate_scene.py -s /path/to/scene
~~~

The scene directory must be writable because Metric3D and plane initialization store their results inside it.

## Run one scene

Set the input and output paths:

~~~bash
export SCENE=/path/to/scene
export OUTPUT=/path/to/output
mkdir -p "$OUTPUT"
~~~

### 1. Estimate depth and normals

~~~bash
CUDA_VISIBLE_DEVICES=0 python scripts/initialization/metric3d/run_metric3d.py \
  --scene_path "$SCENE"
~~~

This creates:

~~~text
<scene>/metric3d/
├── depth/
│   ├── <frame>.npy
│   └── <frame>.png
└── normal/
    ├── <frame>.npy
    └── <frame>.png
~~~

Metric3D processes only the frames listed in iphone/colmap/images.txt by default. Pass --all_images only if every RGB frame should be processed.

### 2. Initialize planes

~~~bash
CUDA_VISIBLE_DEVICES=0 python scripts/initialization/initialize_plane.py \
  -s "$SCENE"
~~~

This step uses SAM masks, Metric3D depth and normals, mean-shift normal clustering, and RANSAC plane fitting. The initialization results are saved to:

~~~text
<scene>/init_planes/
└── sam_mask/
    ├── all_plane_params.npy
    ├── <frame>_sam_label.npy
    └── <frame>_plane_label.npy
~~~

Rerunning this step replaces the existing init_planes directory.

### 3. Train

~~~bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  -s "$SCENE" \
  -m "$OUTPUT"
~~~

No configuration file is required. The ScanNet++ settings are the built-in defaults:

- 6000 training iterations;
- geometry depth and normal losses enabled from iteration 0;
- topology projection loss enabled from iteration 4000;
- plane initialization loaded from <scene>/init_planes/sam_mask.

Advanced options remain available through python train.py --help.

The main checkpoints are written to:

~~~text
<output>/point_cloud/iteration_<N>/
~~~

~~~text
iteration_<N>/
├── point_cloud.ply
└── plane_maps/
    ├── plane_params.npy
    └── <frame>_plane_map.npy
~~~

### 4. Render and assemble the planar mesh

~~~bash
CUDA_VISIBLE_DEVICES=0 python render.py \
  -m "$OUTPUT"
~~~

The final connected planar mesh is:

~~~text
<output>/point_cloud/iteration_6000/planar_mesh_assembled.ply
~~~

The unassembled per-plane mesh is saved as `planar_mesh_unassembled.ply`.

## Troubleshooting

- Missing SAM checkpoint: verify scripts/sam/checkpoint/sam_vit_h_4b8939.pth.
- Missing depth or normal: rerun the Metric3D step and then scripts/validate_scene.py.
- Camera or image-size error: make sure cameras.txt, intrinsic_depth.txt, and the 640 x 480 RGB images use the same calibration.
- CUDA extension build error: verify that the installed CUDA toolkit is compatible with PyTorch and reinstall requirements.txt.
- Open3D or pymeshlab import error: install the system package libopengl0.

## Data notice

This repository does not include or redistribute ScanNet++ scenes. Access and use of ScanNet++ remain subject to the official [ScanNet++ terms of use](https://kaldir.vc.in.tum.de/scannetpp/static/scannetpp-terms-of-use.pdf).

## Acknowledgements

TopoGS is developed on top of [PGSR](https://github.com/zju3dv/PGSR), which builds on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting). We also acknowledge [PlanarSplatting](https://github.com/ant-research/PlanarSplatting), [Metric3D](https://github.com/YvanYin/Metric3D), and [Segment Anything](https://github.com/facebookresearch/segment-anything).

## License

For **non-commercial research and evaluation** under the PGSR and 3D Gaussian Splatting terms. See [LICENSE.md](LICENSE.md). Model weights and datasets remain subject to their own terms.

## Citation

If you use TopoGS in your research, please cite:

~~~bibtex
@inproceedings{pan2026topogs,
  title     = {{TopoGS}: Planar Reconstruction via Topology-Aware {3D} Gaussian Splatting},
  author    = {Shanshan Pan and Jiale Chen and Yilin Liu and Hui Huang},
  booktitle = {Computer Vision -- {ECCV} 2026},
  series    = {Lecture Notes in Computer Science},
  volume    = {17033},
  pages     = {153--169},
  publisher = {Springer, Cham},
  year      = {2026},
  doi       = {10.1007/978-3-032-37167-6_9},
  url       = {https://doi.org/10.1007/978-3-032-37167-6_9}
}
~~~
