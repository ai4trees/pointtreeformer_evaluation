# Evaluation code for PointTreeFormer

Evaluation and ablation code for [PointTreeFormer](https://github.com/ai4trees/pointtreeformer), a model for instance segmentation of trees in point clouds. The repository contains a small Python package with reusable evaluation utilities and the Jupyter notebooks used to run the individual experiments.

## Installation

Python 3.11 or newer is required. The installation requires the following steps:

1. Install a [PyTorch](https://pytorch.org/get-started/locally/) version compatible with your operating system and CUDA setup.
2. Install versions of [torch-cluster](https://github.com/rusty1s/pytorch_cluster) and [torch-scatter](https://github.com/rusty1s/pytorch_scatter) that are compatible with your PyTorch version.
3. Install a version of [spconv](https://github.com/traveller59/spconv) that is compatible with your PyTorch and CUDA versions.
4. Clone the [pointtreeformer](https://github.com/ai4trees/pointtreeformer) repository and install it in editable mode by running the following command in its root directory:

   ```bash
   python -m pip install -e .
   ```

   The package contains a C++ extension that is compiled during installation. This requires a GCC- or Clang-compatible C++ compiler with OpenMP support.

5. Clone this repository and run the following command in its root directory:

   ```bash
   python -m pip install -e .
   ```

   To also install the development dependencies (code formatting), use `python -m pip install -e ".[dev]"` instead.

