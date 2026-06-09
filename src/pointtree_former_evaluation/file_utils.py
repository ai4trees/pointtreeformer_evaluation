"""Utilities for locating inputs and outputs used by the ablation studies."""

__all__ = [
    "tile_grid_index",
    "get_tile_paths",
    "get_full_resolution_tile_path",
    "load_tile_centers",
    "get_scene_point_cloud_path",
    "merged_output_path",
    "safe_path_name",
    "save_merged_point_cloud",
]

from pathlib import Path

import numpy as np
from pointtorch import PointCloud, read
from pointtorch.io import PointCloudReader


def tile_grid_index(tile_path: Path) -> tuple[int, int]:
    """Return the integer grid index encoded in a tile filename."""

    tile_name = tile_path.stem.removeprefix("tile_")
    tile_id = tile_name.split("_", maxsplit=2)[:2]
    return int(tile_id[0]), int(tile_id[1])


def get_tile_paths(folder: Path) -> list[Path]:
    """
    Return all tile files in a folder sorted by their encoded tile IDs.

    Args:
        folder: Directory containing tile point cloud files.

    Returns:
        Sorted list of tile file paths whose filename stem contains :code:`"tile_"` and whose file suffix is
        supported by :class:`pointtorch.io.PointCloudReader`.
    """

    reader = PointCloudReader()
    supported_suffixes = {f".{suffix}" for suffix in reader.supported_file_formats()}

    return sorted(
        [
            file_path
            for file_path in folder.iterdir()
            if file_path.is_file()
            and file_path.suffix in supported_suffixes
            and "tile_" in file_path.stem
            and "tile_full_" not in file_path.stem
        ],
        key=tile_grid_index,
    )


def get_full_resolution_tile_path(tile_path: Path) -> Path:
    """Return the companion full-resolution tile path for a downsampled tile file."""

    return tile_path.with_name(tile_path.name.replace("tile_", "tile_full_", 1))


def load_tile_centers(tile_paths: list[Path]) -> dict[Path, np.ndarray]:
    """
    Load the saved XY center coordinate for each tile.

    Args:
        tile_paths: Tile file paths whose companion center files should be loaded.

    Returns:
        Dictionary mapping each tile path to a NumPy array of shape :math:`(2)` containing the tile center in
        :math:`(x, y)` order.

    Raises:
        ValueError: If the expected center file for a tile does not exist.
    """

    tile_centers = {}
    for tile_path in tile_paths:
        center_path = tile_path.with_name(tile_path.name.replace("tile_", "center_", 1))
        if not center_path.exists():
            raise ValueError(f"Cannot find tile center for {tile_path}.")
        center_point_cloud = read(center_path)[["x", "y"]]
        tile_centers[tile_path] = center_point_cloud[["x", "y"]].to_numpy(dtype=np.float64).reshape(2)
    return tile_centers


def get_scene_point_cloud_path(tile_subfolder: Path, scene_point_cloud_folder: Path, target_suffix: str) -> Path:
    """
    Retrieves the path of the untiled scene-level point cloud corresponding to a tile subfolder.

    Args:
        tile_subfolder: Subfolder containing the tiles for one scene-level point cloud.
        scene_point_cloud_folder: Folder containing untiled scene-level point clouds.
        target_file_suffix: Preferred file suffix for target point-cloud files, including the leading dot.

    Returns:
        Path to the matching untiled full point cloud.

    Raises:
        FileNotFoundError: If no unique matching scene point cloud can be found.
    """

    scene_point_cloud_path = scene_point_cloud_folder / f"{tile_subfolder.stem}{target_suffix}"
    if scene_point_cloud_path.exists():
        return scene_point_cloud_path

    matches = list(scene_point_cloud_folder.glob(f"{tile_subfolder.stem}.*"))
    if len(matches) == 1:
        return matches[0]

    raise FileNotFoundError(
        f"Could not find a unique scene point cloud for {tile_subfolder.name} in {scene_point_cloud_folder}."
    )


def safe_path_name(value: str) -> str:
    """Convert an arbitrary identifier into a filesystem-safe path component."""

    return "".join(char if char.isalnum() or char in "-_" else "_" for char in value)


def merged_output_path(
    *,
    merged_output_folder: Path,
    tile_input_name: str,
    config_name: str,
    point_cloud_id: str,
    merged_output_format: str,
) -> Path:
    """
    Build the output path for one merged full-point-cloud prediction.

    Args:
        merged_output_folder: Root folder containing all merged outputs.
        tile_input_name: Name of the tile-input configuration.
        config_name: Name of the tile-merger configuration.
        point_cloud_id: Identifier of the full point cloud.
        merged_output_format: File extension used for merged outputs, without a leading dot.

    Returns:
        Path where the merged output should be stored.
    """

    return (
        merged_output_folder
        / _safe_path_name(tile_input_name)
        / _safe_path_name(config_name)
        / f"{point_cloud_id}.{merged_output_format}"
    )


def save_merged_point_cloud(
    scene_point_cloud: PointCloud, instance_labels: np.ndarray, is_in_overlap: np.ndarray, output_path: Path
) -> None:
    """
    Save a scene-level point cloud with merged instance predictions and a boolean mask indicating overlapping areas
    between tiles that were used for instance merging.

    Args:
        scene_point_cloud: Scene-level point cloud used as the output template.
        instance_labels: Merged instance label for each point in the scene point cloud.
        is_in_overlap: Boolean mask indicating whether each point lies in any tile overlap region.
        output_path: Output path where the merged point cloud should be written.
    """

    output_path.parent.mkdir(exist_ok=True, parents=True)
    merged_point_cloud = scene_point_cloud.copy()
    merged_point_cloud["instance_segmentation_prediction"] = instance_labels
    merged_point_cloud["is_in_overlap"] = is_in_overlap.astype(np.uint8)
    merged_point_cloud["is_in_downsampled"] = is_in_overlap.astype(np.uint8)
    merged_point_cloud.to(output_path)
