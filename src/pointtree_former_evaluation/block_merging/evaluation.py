"""Evaluation helpers for merging tiled predictions back into scene-level point clouds."""

from __future__ import annotations

__all__ = [
    "aggregate_metric_rows",
    "build_input_configs",
    "compute_metrics_from_merged_outputs",
    "evaluate_tile_merging_sweep",
    "merge_tiles_for_scene_point_cloud",
]

import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from typing import Any, Iterable, Literal, Optional, Union

import numpy as np
import pandas as pd
from pointtorch import PointCloud, read
from pointtorch.operations.numpy import make_labels_consecutive
from pointtorch.operations.torch import knn_search
from pointtorch_dev.models.tile_mergers import (
    DefaultTileMerger,
    ForAiNetOverlapBasedTileMerger,
    OverlapBasedTileMerger,
)
from scipy.spatial import KDTree
import torch

from pointtree_former_evaluation.file_utils import (
    safe_path_name,
    get_full_resolution_tile_path,
    get_scene_point_cloud_path,
    get_tile_paths,
    load_tile_centers,
    merged_output_path,
    save_merged_point_cloud,
)
from ..metrics import (
    create_metrics,
    downsample_metric_inputs,
    filter_target_instances,
    metric_columns as evaluation_metric_columns,
    select_target_instance_ids_by_size,
)
from .tile_mergers import create_tile_merger


def _print_progress(message: str) -> None:
    """Print a short progress message for long-running sweep steps."""

    print(f"[block-merging] {message}", flush=True)


def _metrics_cache_name(
    stem: str,
    metrics_voxel_size: Optional[float],
    min_tree_height: Optional[float],
    min_tree_width: Optional[float],
) -> str:
    """Build a metrics cache filename stem that is unique for the voxel-size setting."""

    suffixes: list[str] = []
    if metrics_voxel_size is None:
        pass
    else:
        voxel_size_str = str(int(metrics_voxel_size * 100))
        suffixes.append(f"voxel_size_{voxel_size_str}_cm")
    if min_tree_height is not None:
        min_tree_height_str = str(int(min_tree_height))
        suffixes.append(f"tree_height_{min_tree_height_str}_m")
    if min_tree_width is not None:
        min_tree_width_str = str(int(min_tree_width))
        suffixes.append(f"tree_width_{min_tree_width_str}_m")

    if not suffixes:
        return stem
    return f"{stem}_{'_'.join(suffixes)}"


def _unique_tile_input_names(paths: list[Path]) -> list[str]:
    """Create minimal unique names from a list of tile-input folder paths."""

    path_parts = [path.parts for path in paths]
    max_depth = max(len(parts) for parts in path_parts)

    for suffix_length in range(1, max_depth + 1):
        candidate_names = ["/".join(parts[-suffix_length:]) for parts in path_parts]
        if len(candidate_names) == len(set(candidate_names)):
            return candidate_names

    return [str(path) for path in paths]


def build_input_configs(
    tile_input_folders: Iterable[Union[str, Path]],
    tile_width: float,
    tile_stride: float,
) -> list[dict[str, Any]]:
    """
    Create tile-input configuration dictionaries from folder paths.

    Args:
        tile_input_folders: Iterable of folders containing per-scene tile subfolders.
        tile_width: Tile width shared by all input folders.
        tile_stride: Tile stride shared by all input folders.

    Returns:
        List of dictionaries containing at least :code:`"name"` and :code:`"tile_input_folder"`. The shared
        :code:`tile_width` and :code:`tile_stride` are added to every configuration as well.
    """

    paths = [Path(tile_input_folder) for tile_input_folder in tile_input_folders]
    names = _unique_tile_input_names(paths)

    input_configs = [{"name": name, "tile_input_folder": path} for name, path in zip(names, paths)]
    for input_config in input_configs:
        input_config["tile_width"] = tile_width
        input_config["tile_stride"] = tile_stride

    return input_configs


def _overlap_only_metric_columns() -> tuple[str, ...]:
    """Return the overlap-only metric column names."""

    return tuple(f"overlap_only_{metric_name}" for metric_name in evaluation_metric_columns())


def _normalize_target_labels(
    labels: np.ndarray,
    *,
    invalid_instance_id: int,
    unlabeled_instance_id: Optional[int] = None,
) -> np.ndarray:
    """Normalize target labels to consecutive instance IDs while preserving invalid and unlabeled labels."""

    valid_mask = labels != invalid_instance_id
    if unlabeled_instance_id is not None:
        valid_mask = np.logical_and(valid_mask, labels != unlabeled_instance_id)

    target_labels = labels.astype(np.int64, copy=True)
    target_labels[valid_mask] = make_labels_consecutive(labels[valid_mask], start_id=0).astype(np.int64)
    target_labels[labels == invalid_instance_id] = invalid_instance_id
    if unlabeled_instance_id is not None:
        target_labels[labels == unlabeled_instance_id] = unlabeled_instance_id

    return target_labels


def _neighbor_presence_per_tile(
    tile_centers: dict[Path, np.ndarray],
    *,
    tile_stride: float,
) -> dict[Path, dict[str, bool]]:
    """Infer whether each tile has left/right/bottom/top neighbors from tile center coordinates."""

    if not tile_centers:
        return {}

    tolerance = max(abs(tile_stride) * 1e-4, 1e-4)
    neighbor_presence = {}

    for tile_path, tile_center in tile_centers.items():
        center_deltas = [
            other_tile_center - tile_center
            for other_tile_path, other_tile_center in tile_centers.items()
            if other_tile_path != tile_path
        ]
        if len(center_deltas) == 0:
            neighbor_presence[tile_path] = {
                "left": False,
                "right": False,
                "bottom": False,
                "top": False,
            }
            continue
        center_deltas = np.vstack(center_deltas)

        same_row = np.isclose(center_deltas[:, 1], 0.0, atol=tolerance)
        same_column = np.isclose(center_deltas[:, 0], 0.0, atol=tolerance)
        neighbor_presence[tile_path] = {
            "left": np.any(np.logical_and(same_row, np.isclose(center_deltas[:, 0], -tile_stride, atol=tolerance))),
            "right": np.any(np.logical_and(same_row, np.isclose(center_deltas[:, 0], tile_stride, atol=tolerance))),
            "bottom": np.any(
                np.logical_and(same_column, np.isclose(center_deltas[:, 1], -tile_stride, atol=tolerance))
            ),
            "top": np.any(np.logical_and(same_column, np.isclose(center_deltas[:, 1], tile_stride, atol=tolerance))),
        }

    return neighbor_presence


def tile_overlap_mask(
    tile: Any,
    *,
    tile_center: np.ndarray,
    neighbor_presence: dict[str, bool],
    tile_width: float,
    tile_stride: float,
) -> np.ndarray:
    """Remove overlap flags on tile borders that do not have a neighboring tile."""

    tile_is_in_overlap = tile["is_in_overlap"].to_numpy(dtype=bool)
    if not tile_is_in_overlap.any():
        return tile_is_in_overlap

    overlap_radius = tile_stride - tile_width / 2
    local_xy = tile[["x", "y"]].to_numpy(dtype=np.float64) - tile_center.reshape(1, 2)

    side_masks = []
    if neighbor_presence["left"]:
        side_masks.append(local_xy[:, 0] <= -overlap_radius)
    if neighbor_presence["right"]:
        side_masks.append(local_xy[:, 0] >= overlap_radius)
    if neighbor_presence["bottom"]:
        side_masks.append(local_xy[:, 1] <= -overlap_radius)
    if neighbor_presence["top"]:
        side_masks.append(local_xy[:, 1] >= overlap_radius)

    if not side_masks:
        return np.zeros_like(tile_is_in_overlap, dtype=bool)

    has_neighboring_side_overlap = np.logical_or.reduce(side_masks)
    return np.logical_and(tile_is_in_overlap, has_neighboring_side_overlap)


def crop_tile_to_width(
    tile: PointCloud,
    *,
    tile_center: np.ndarray,
    tile_width: float,
) -> PointCloud:
    """Crop a tile to a centered square with the requested width."""

    crop_radius = tile_width / 2
    local_xy = np.abs(tile[["x", "y"]].to_numpy(dtype=np.float64) - tile_center.reshape(1, 2))
    crop_mask = np.logical_and(local_xy[:, 0] <= crop_radius, local_xy[:, 1] <= crop_radius)
    return tile.loc[crop_mask].copy()


def tile_buffer_mask(
    tile: PointCloud,
    *,
    tile_center: np.ndarray,
    tile_width: float,
    buffer_width: float,
) -> np.ndarray:
    """Compute the tile buffer mask from tile geometry and the requested buffer width."""

    if buffer_width <= 0:
        return np.zeros(len(tile), dtype=bool)

    local_xy = np.abs(tile.xyz()[:, :2] - tile_center.reshape(1, 2))
    buffer_radius = tile_width / 2 - buffer_width

    return (local_xy >= buffer_radius).any(axis=-1)


def filter_small_instances(
    instance_ids: np.ndarray,
    *,
    minimum_instance_size: Optional[int],
    invalid_instance_id: int,
) -> np.ndarray:
    """Set predicted instances below the minimum size to the invalid instance ID."""

    if minimum_instance_size is None or minimum_instance_size <= 1:
        return instance_ids

    valid_mask = instance_ids != invalid_instance_id
    if not valid_mask.any():
        return instance_ids

    instance_labels, instance_counts = np.unique(instance_ids[valid_mask], return_counts=True)
    small_instance_labels = instance_labels[instance_counts < minimum_instance_size]
    if len(small_instance_labels) == 0:
        return instance_ids

    filtered_instance_ids = instance_ids.copy()
    filtered_instance_ids[np.isin(filtered_instance_ids, small_instance_labels)] = invalid_instance_id
    return filtered_instance_ids


def upsample_instance_predictions(
    scene_point_cloud: PointCloud,
    *,
    downsampled_instance_ids: np.ndarray,
    has_prediction: np.ndarray,
    invalid_instance_id: int,
    method: Literal["voxel_index", "knn"] = "knn",
) -> np.ndarray:
    """Upsample downsampled instance predictions to the full-resolution scene point cloud."""

    is_in_downsampled = scene_point_cloud["is_in_downsampled"].to_numpy(dtype=bool)
    representative_indices = np.flatnonzero(is_in_downsampled)
    xyz = scene_point_cloud.xyz()

    if method == "voxel_index":
        voxel_index = scene_point_cloud["voxel_index"].to_numpy(dtype=np.int64)
        representative_voxel_indices = voxel_index[representative_indices]

        if len(downsampled_instance_ids) != len(representative_indices):
            raise ValueError(
                "The number of downsampled predictions does not match the scene point cloud representatives."
            )

        num_voxels = int(voxel_index.max()) + 1 if len(voxel_index) > 0 else 0
        representative_index_per_voxel = np.full(num_voxels, fill_value=-1, dtype=np.int64)
        representative_index_per_voxel[representative_voxel_indices[has_prediction]] = np.flatnonzero(has_prediction)

        filled_instance_ids = downsampled_instance_ids.copy()
        predicted_positions = np.flatnonzero(has_prediction)
        missing_positions = np.flatnonzero(~has_prediction)

        assert len(predicted_positions) > 0

        if len(missing_positions) > 0:
            neighbor_indices, _ = knn_search(
                torch.from_numpy(xyz[representative_indices[predicted_positions]]).to(torch.float32),
                torch.from_numpy(xyz[representative_indices[missing_positions]]).to(torch.float32),
                torch.zeros(len(predicted_positions), dtype=torch.long),
                torch.zeros(len(missing_positions), dtype=torch.long),
                torch.tensor([len(predicted_positions)], dtype=torch.long),
                torch.tensor([len(missing_positions)], dtype=torch.long),
                k=1,
            )
            representative_index_per_voxel[representative_voxel_indices[missing_positions]] = predicted_positions[
                neighbor_indices.flatten().cpu().numpy()
            ]

        if np.any(representative_index_per_voxel == -1):
            raise RuntimeError("Failed to determine representative labels for all voxels.")

        return filled_instance_ids[representative_index_per_voxel[voxel_index]]

    predicted_indices = representative_indices[has_prediction]
    non_predicted_mask = np.ones(len(scene_point_cloud), dtype=bool)
    non_predicted_mask[predicted_indices] = False
    non_predicted_indices = np.flatnonzero(non_predicted_mask)

    kd_tree = KDTree(xyz[predicted_indices])

    _, neighbor_indices = kd_tree.query(xyz[non_predicted_indices], k=1)

    full_instance_ids = np.full(len(scene_point_cloud), fill_value=invalid_instance_id, dtype=np.int64)

    full_instance_ids[predicted_indices] = downsampled_instance_ids[has_prediction]
    full_instance_ids[non_predicted_indices] = downsampled_instance_ids[has_prediction][neighbor_indices]

    return full_instance_ids


def merge_tiles_for_scene_point_cloud(
    *,
    tile_folder: Path,
    merger: DefaultTileMerger | OverlapBasedTileMerger | ForAiNetOverlapBasedTileMerger,
    scene_point_cloud_folder: Path,
    target_file_suffix: str,
    scene_point_cloud_instance_target_column: str,
    instance_prediction_column: str,
    tile_instance_target_column: str,
    tile_indices_column: str,
    full_resolution_tile_indices_column: str,
    tile_width: float,
    tile_stride: float,
    crop_tiles_to_width: bool = False,
    buffer_width: Optional[float] = None,
    minimum_instance_size: Optional[int] = None,
    invalid_instance_id: int,
    scene_point_cloud_invalid_instance_id: int = 0,
    scene_point_cloud_unlabeled_instance_id: Optional[int] = None,
    intermediate_results_dir: Optional[Union[str, Path]] = None,
) -> tuple[np.ndarray, Any, np.ndarray]:
    """
    Merge the tiles for one scene-level point cloud into one instance prediction.

    Args:
        tile_folder: Folder containing the input tiles for one scene-level point cloud.
        merger: Tile merger.
        scene_point_cloud_folder: Folder containing the corresponding untiled scene-level point clouds.
        target_file_suffix: Preferred suffix of target point cloud files.
        scene_point_cloud_instance_target_column: Instance target column in the scene-level target point cloud.
        instance_prediction_column: Prediction column to read from each tile.
        tile_instance_target_column: Optional tile-level target column that is forwarded to the merger when present.
        tile_indices_column: Column containing the original point indices of each tile point in the scene-level point
            cloud.
        full_resolution_tile_indices_column: Column containing the original point indices of each full-resolution tile
            point in the scene-level point cloud.
        tile_width: Width of one tile in the scene coordinate system.
        tile_stride: Stride between adjacent tile centers in the scene coordinate system.
        crop_tiles_to_width: If :code:`True`, crop each input tile to a centered square with the requested
            :code:`tile_width` before merging.
        buffer_width: Optional buffer width used to recompute :code:`is_in_buffer` and :code:`is_in_center` from the
            tile geometry. If :code:`crop_tiles_to_width` is enabled, :code:`buffer_width` must also be provided and
            is computed from the cropped tiles. Otherwise, if :code:`None`, the stored tile columns are used as-is.
        minimum_instance_size: Optional minimum number of points an instance must contain in the downsampled merged
            point cloud. Smaller instances are reassigned to :code:`invalid_instance_id` before metrics are computed.
        invalid_instance_id: Instance ID used for points without a merged prediction.
        scene_point_cloud_invalid_instance_id: Instance ID in the scene-level target point cloud that should be treated
            as invalid while normalizing target labels.
        scene_point_cloud_unlabeled_instance_id: Optional unlabeled instance ID in the scene-level target point cloud
            that should be preserved while normalizing target labels.

    Returns:
        Tuple containing:
        1. The merged predicted instance IDs for the scene-level point cloud.
        2. The loaded scene-level point cloud object used as the output template.
        3. Boolean mask indicating which full-cloud points lie in any tile overlap region.
    """
    if intermediate_results_dir is not None:
        intermediate_results_dir = intermediate_results_dir
        intermediate_results_dir.mkdir(exist_ok=True, parents=True)

    if crop_tiles_to_width and buffer_width is None:
        raise ValueError("'buffer_width' must be specified when 'crop_tiles_to_width' is enabled.")

    scene_point_cloud_path = get_scene_point_cloud_path(tile_folder, scene_point_cloud_folder, target_file_suffix)
    scene_point_cloud = read(
        scene_point_cloud_path,
        columns=["x", "y", "z", "is_in_downsampled", "voxel_index", scene_point_cloud_instance_target_column],
    )
    scene_point_cloud[scene_point_cloud_instance_target_column] = _normalize_target_labels(
        scene_point_cloud[scene_point_cloud_instance_target_column].to_numpy(),
        invalid_instance_id=scene_point_cloud_invalid_instance_id,
        unlabeled_instance_id=scene_point_cloud_unlabeled_instance_id,
    )

    selected_scene_point_indices = np.flatnonzero(scene_point_cloud["is_in_downsampled"].to_numpy(dtype=bool))

    selected_scene_point_lookup = np.full(len(scene_point_cloud), fill_value=-1, dtype=np.int64)
    selected_scene_point_lookup[selected_scene_point_indices] = np.arange(
        len(selected_scene_point_indices), dtype=np.int64
    )

    merged_instance_ids = np.full(len(selected_scene_point_indices), fill_value=invalid_instance_id, dtype=np.int64)
    has_prediction = np.zeros(len(selected_scene_point_indices), dtype=bool)
    is_in_overlap = np.zeros(len(scene_point_cloud), dtype=bool)
    extra_state_arrays = {
        key: np.zeros(len(selected_scene_point_indices), dtype=np.float32) for key in merger.additional_state_arrays()
    }
    extra_state_dicts: dict[str, dict[str, Any]] = {key: {} for key in merger.additional_state_dicts()}
    tile_paths = get_tile_paths(tile_folder)
    tile_centers = load_tile_centers(tile_paths)
    neighbor_presence_per_tile = _neighbor_presence_per_tile(tile_centers, tile_stride=tile_stride)

    for idx, tile_path in enumerate(tile_paths):
        tile = read(tile_path)
        full_resolution_tile = read(get_full_resolution_tile_path(tile_path))
        if crop_tiles_to_width:
            tile = crop_tile_to_width(tile, tile_center=tile_centers[tile_path], tile_width=tile_width)
            if len(tile) == 0:
                continue
            full_resolution_tile = crop_tile_to_width(
                full_resolution_tile,
                tile_center=tile_centers[tile_path],
                tile_width=tile_width,
            )

        point_indices = tile[tile_indices_column].to_numpy(dtype=np.int64)
        point_indices = selected_scene_point_lookup[point_indices]

        tile_instance_predictions = tile[instance_prediction_column].to_numpy(dtype=np.int64)
        tile_metric_is_in_overlap = tile_overlap_mask(
            full_resolution_tile,
            tile_center=tile_centers[tile_path],
            neighbor_presence=neighbor_presence_per_tile[tile_path],
            tile_width=tile_width,
            tile_stride=tile_stride,
        )

        full_resolution_point_indices = full_resolution_tile[full_resolution_tile_indices_column].to_numpy(
            dtype=np.int64
        )
        is_in_overlap[full_resolution_point_indices] = np.logical_or(
            is_in_overlap[full_resolution_point_indices],
            tile_metric_is_in_overlap,
        )
        tile_dict = {
            "instance_segmentation": tile_instance_predictions,
            "indices": point_indices,
            "is_in_overlap": np.logical_and(
                tile["is_in_overlap"].to_numpy(dtype=bool),
                has_prediction[point_indices],
            ),
        }
        if tile_instance_target_column in tile.columns:
            tile_dict[tile_instance_target_column] = tile[tile_instance_target_column].to_numpy(dtype=np.int64)

        if buffer_width is not None:
            tile_buffer = tile_buffer_mask(
                tile,
                tile_center=tile_centers[tile_path],
                tile_width=tile_width,
                buffer_width=buffer_width,
            )
            tile_dict["is_in_buffer"] = tile_buffer
            if "is_in_center" not in tile.columns:
                tile_dict["is_in_center"] = np.logical_not(tile_dict["is_in_buffer"])
            else:
                tile_dict["is_in_center"] = tile["is_in_center"].to_numpy(dtype=bool)
        else:
            if "is_in_center" in tile.columns:
                tile_dict["is_in_center"] = tile["is_in_center"].to_numpy(dtype=bool)
            if "is_in_buffer" in tile.columns:
                tile_dict["is_in_buffer"] = tile["is_in_buffer"].to_numpy(dtype=bool)
            if "is_in_center" not in tile_dict and "is_in_buffer" in tile_dict:
                tile_dict["is_in_center"] = np.logical_not(tile_dict["is_in_buffer"])

        for key in merger.additional_state_arrays():
            if key in tile.columns:
                tile_dict[key] = tile[key].to_numpy()

        tile_point_cloud = tile.copy()

        for key in ["is_in_center", "is_in_buffer", "is_in_overlap"]:
            tile_point_cloud[key] = tile_dict[key]

        if intermediate_results_dir is not None:
            intermediate_results_dir = Path(intermediate_results_dir)

            tile_point_cloud.to(intermediate_results_dir / f"tile_{idx}.ply")

        merger.merge_tiles(
            "instance_segmentation",
            merged_instance_ids,
            tile_dict,
            extra_state_arrays=extra_state_arrays,
            extra_state_dicts=extra_state_dicts,
        )
        has_prediction[point_indices] = True

        if intermediate_results_dir is not None:
            merged_point_cloud = scene_point_cloud.iloc[selected_scene_point_indices[has_prediction]].copy()
            merged_point_cloud["instance_id_prediction"] = merged_instance_ids[has_prediction]
            merged_point_cloud.to(intermediate_results_dir / f"merged_{idx}.ply")

    merged_instance_ids = filter_small_instances(
        merged_instance_ids,
        minimum_instance_size=minimum_instance_size,
        invalid_instance_id=invalid_instance_id,
    )
    full_resolution_prediction = upsample_instance_predictions(
        scene_point_cloud,
        downsampled_instance_ids=merged_instance_ids,
        has_prediction=has_prediction,
        invalid_instance_id=invalid_instance_id,
    )

    return full_resolution_prediction, scene_point_cloud, is_in_overlap, merged_instance_ids


def _get_instances_in_overlap(
    prediction: np.ndarray,
    target: np.ndarray,
    is_in_overlap: Optional[np.ndarray],
    invalid_instance_id: int,
    unlabeled_instance_id: Optional[int],
) -> tuple[np.ndarray, np.ndarray, Optional[int]]:
    """Retrieves instances that have at least one point in the overlap region."""

    if is_in_overlap is None:
        return prediction, target, unlabeled_instance_id

    overlap_unlabeled_instance_id = invalid_instance_id - 1 if unlabeled_instance_id is None else unlabeled_instance_id

    prediction_filtered = prediction.copy()
    target_filtered = target.copy()

    valid_target_overlap_mask = np.logical_and(is_in_overlap, target != invalid_instance_id)
    if unlabeled_instance_id is not None:
        valid_target_overlap_mask = np.logical_and(valid_target_overlap_mask, target != unlabeled_instance_id)
    valid_prediction_overlap_mask = np.logical_and(is_in_overlap, prediction != invalid_instance_id)

    overlap_target_instance_ids = np.unique(target[valid_target_overlap_mask])
    overlap_prediction_instance_ids = np.unique(prediction[valid_prediction_overlap_mask])

    target_keep_mask = np.isin(target, overlap_target_instance_ids)
    prediction_keep_mask = np.isin(prediction, overlap_prediction_instance_ids)

    target_filtered[~target_keep_mask] = overlap_unlabeled_instance_id
    prediction_filtered[~prediction_keep_mask] = invalid_instance_id

    return prediction_filtered, target_filtered, overlap_unlabeled_instance_id


def _initialize_metric_worker() -> None:
    """Reduce worker oversubscription that can destabilize process pools on Windows."""

    torch.set_num_threads(1)
    if hasattr(torch, "set_num_interop_threads"):
        torch.set_num_interop_threads(1)


def _load_target_and_prediction(
    prediction_path: Union[str, Path],
    scene_point_cloud_folder: Union[str, Path],
    target_file_suffix: str,
    prediction_column: str,
    scene_point_cloud_instance_target_column: str,
    scene_point_cloud_invalid_instance_id: int,
    scene_point_cloud_unlabeled_instance_id: Optional[int],
) -> tuple[str, np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]:
    """Load one merged prediction together with the corresponding target."""

    prediction_path = Path(prediction_path)
    scene_point_cloud_folder = Path(scene_point_cloud_folder)
    point_cloud_id = prediction_path.stem
    target_path = get_scene_point_cloud_path(
        Path(point_cloud_id),
        scene_point_cloud_folder=scene_point_cloud_folder,
        target_suffix=target_file_suffix,
    )
    target_point_cloud = read(target_path, columns=["x", "y", "z", scene_point_cloud_instance_target_column])
    target = _normalize_target_labels(
        target_point_cloud[scene_point_cloud_instance_target_column].to_numpy(),
        invalid_instance_id=scene_point_cloud_invalid_instance_id,
        unlabeled_instance_id=scene_point_cloud_unlabeled_instance_id,
    )

    prediction_point_cloud = read(prediction_path, columns=[prediction_column, "is_in_overlap"])
    is_in_overlap = prediction_point_cloud["is_in_overlap"].to_numpy(dtype=bool)
    prediction = prediction_point_cloud[prediction_column].to_numpy(dtype=np.int64)

    if len(target) != len(prediction):
        raise ValueError(
            f"Target and prediction length differ for {point_cloud_id}: {len(target)} != {len(prediction)}"
        )

    return point_cloud_id, target, prediction, is_in_overlap, target_point_cloud.xyz()


def _compute_prediction_group_metrics(
    tile_input_name: str,
    config_name: str,
    prediction_paths: list[Union[str, Path]],
    per_file_cache_path: Union[str, Path],
    total_cache_path: Union[str, Path],
    scene_point_cloud_folder: Union[str, Path],
    target_file_suffix: str,
    scene_point_cloud_instance_target_column: str,
    prediction_column: str,
    invalid_instance_id: int,
    unlabeled_instance_id: Optional[int],
    detection_metric_matching_method: str,
    segmentation_metric_matching_method: str,
    metrics_voxel_size: Optional[float] = None,
    min_tree_height: Optional[float] = None,
    min_tree_width: Optional[float] = None,
    scene_point_cloud_invalid_instance_id: int = 0,
    scene_point_cloud_unlabeled_instance_id: Optional[int] = None,
) -> dict[str, Any]:
    """Compute per-file rows and one global summary for a tile-input/config group."""

    per_file_cache_path = Path(per_file_cache_path)
    total_cache_path = Path(total_cache_path)
    group_name = f"{tile_input_name} / {config_name}"
    if per_file_cache_path.exists() and total_cache_path.exists():
        _print_progress(f"Metrics cache hit for {group_name}.")
        return {
            "per_file_metrics": pd.read_csv(per_file_cache_path),
            "total_metrics": pd.read_csv(total_cache_path),
        }

    _print_progress(f"Computing metrics for {group_name} ({len(prediction_paths)} scene point clouds).")
    total_metrics = create_metrics(
        invalid_instance_id=invalid_instance_id,
        unlabeled_instance_id=unlabeled_instance_id,
        detection_metric_matching_method=detection_metric_matching_method,
        segmentation_metric_matching_method=segmentation_metric_matching_method,
    )
    overlap_unlabeled_instance_id = (
        unlabeled_instance_id if unlabeled_instance_id is not None else invalid_instance_id - 1
    )
    overlap_total_metrics = create_metrics(
        invalid_instance_id=invalid_instance_id,
        unlabeled_instance_id=overlap_unlabeled_instance_id,
        detection_metric_matching_method=detection_metric_matching_method,
        segmentation_metric_matching_method=segmentation_metric_matching_method,
        prefix="overlap_only_",
    )
    compute_large_tree_only_metrics = min_tree_height is not None or min_tree_width is not None
    large_tree_only_total_metrics = None
    if compute_large_tree_only_metrics:
        large_tree_only_total_metrics = create_metrics(
            invalid_instance_id=invalid_instance_id,
            unlabeled_instance_id=unlabeled_instance_id,
            detection_metric_matching_method=detection_metric_matching_method,
            segmentation_metric_matching_method=segmentation_metric_matching_method,
            prefix="large_trees_only_",
        )

    per_file_metrics: list[dict[str, Any]] = []

    for prediction_path in prediction_paths:
        point_cloud_id, target, prediction, is_in_overlap, xyz = _load_target_and_prediction(
            prediction_path=prediction_path,
            scene_point_cloud_folder=scene_point_cloud_folder,
            target_file_suffix=target_file_suffix,
            scene_point_cloud_instance_target_column=scene_point_cloud_instance_target_column,
            prediction_column=prediction_column,
            scene_point_cloud_invalid_instance_id=scene_point_cloud_invalid_instance_id,
            scene_point_cloud_unlabeled_instance_id=scene_point_cloud_unlabeled_instance_id,
        )
        large_tree_instance_ids = select_target_instance_ids_by_size(
            xyz,
            target,
            invalid_instance_id=invalid_instance_id,
            unlabeled_instance_id=unlabeled_instance_id,
            min_tree_height=min_tree_height,
            min_tree_width=min_tree_width,
        )
        prediction, target, is_in_overlap = downsample_metric_inputs(
            xyz,
            prediction,
            target,
            is_in_overlap,
            metrics_voxel_size=metrics_voxel_size,
        )
        large_tree_only_target = filter_target_instances(
            target,
            large_tree_instance_ids,
            invalid_instance_id=invalid_instance_id,
            unlabeled_instance_id=unlabeled_instance_id,
        )

        file_metric_collection = create_metrics(
            invalid_instance_id=invalid_instance_id,
            unlabeled_instance_id=unlabeled_instance_id,
            detection_metric_matching_method=detection_metric_matching_method,
            segmentation_metric_matching_method=segmentation_metric_matching_method,
        )
        file_metric_collection.update(torch.from_numpy(prediction), torch.from_numpy(target), reduce=True)
        file_metrics = {
            metric_name: float(metric_value.item())
            for metric_name, metric_value in file_metric_collection.compute().items()
        }
        total_metrics.update(torch.from_numpy(prediction), torch.from_numpy(target), reduce=True)
        large_tree_only_file_metrics: dict[str, float] = {}
        if large_tree_only_total_metrics is not None:
            large_tree_only_file_metric_collection = create_metrics(
                invalid_instance_id=invalid_instance_id,
                unlabeled_instance_id=unlabeled_instance_id,
                detection_metric_matching_method=detection_metric_matching_method,
                segmentation_metric_matching_method=segmentation_metric_matching_method,
                prefix="large_tree_only_",
            )
            large_tree_only_file_metric_collection.update(
                torch.from_numpy(prediction),
                torch.from_numpy(large_tree_only_target),
                reduce=True,
            )
            large_tree_only_file_metrics = {
                metric_name: float(metric_value.item())
                for metric_name, metric_value in large_tree_only_file_metric_collection.compute().items()
            }
            large_tree_only_total_metrics.update(
                torch.from_numpy(prediction),
                torch.from_numpy(large_tree_only_target),
                reduce=True,
            )

        overlap_prediction, overlap_target, overlap_unlabeled_instance_id = _get_instances_in_overlap(
            prediction,
            target,
            is_in_overlap,
            invalid_instance_id,
            unlabeled_instance_id,
        )
        overlap_file_metric_collection = create_metrics(
            invalid_instance_id=invalid_instance_id,
            unlabeled_instance_id=overlap_unlabeled_instance_id,
            detection_metric_matching_method=detection_metric_matching_method,
            segmentation_metric_matching_method=segmentation_metric_matching_method,
            prefix="overlap_only_",
        )
        overlap_file_metric_collection.update(
            torch.from_numpy(overlap_prediction), torch.from_numpy(overlap_target), reduce=True
        )
        overlap_file_metrics = {
            metric_name: float(metric_value.item())
            for metric_name, metric_value in overlap_file_metric_collection.compute().items()
        }
        overlap_total_metrics.update(
            torch.from_numpy(overlap_prediction), torch.from_numpy(overlap_target), reduce=True
        )

        per_file_metric_row = {
            "tile_input_name": tile_input_name,
            "config_name": config_name,
            "point_cloud": point_cloud_id,
        }
        per_file_metric_row.update(file_metrics)
        per_file_metric_row.update(large_tree_only_file_metrics)
        per_file_metric_row.update(overlap_file_metrics)
        per_file_metrics.append(per_file_metric_row)

    total_metric_row: dict[str, Any] = {
        "tile_input_name": tile_input_name,
        "config_name": config_name,
    }
    total_metric_row.update(
        {metric_name: float(metric_value.item()) for metric_name, metric_value in total_metrics.compute().items()}
    )
    total_metric_row.update(
        {
            metric_name: float(metric_value.item())
            for metric_name, metric_value in overlap_total_metrics.compute().items()
        }
    )
    if large_tree_only_total_metrics is not None:
        total_metric_row.update(
            {
                metric_name: float(metric_value.item())
                for metric_name, metric_value in large_tree_only_total_metrics.compute().items()
            }
        )

    per_file_metrics_df = pd.DataFrame(per_file_metrics)
    total_metrics_df = pd.DataFrame([total_metric_row])
    per_file_cache_path.parent.mkdir(exist_ok=True, parents=True)
    per_file_metrics_df.to_csv(per_file_cache_path, index=False)
    total_metrics_df.to_csv(total_cache_path, index=False)
    _print_progress(f"Finished metrics for {group_name}.")

    return {
        "per_file_metrics": per_file_metrics_df,
        "total_metrics": total_metrics_df,
    }


def aggregate_metric_rows(
    per_file_metrics: pd.DataFrame,
    *,
    group_columns: list[str],
    metric_columns: Optional[Iterable[str]] = None,
    statistic_suffixes: Optional[dict[str, str]] = None,
) -> pd.DataFrame:
    """Aggregate metric rows into mean/std summaries."""

    metric_columns = list(
        metric_columns or [column for column in evaluation_metric_columns() if column in per_file_metrics.columns]
    )
    if not metric_columns:
        return per_file_metrics[group_columns].drop_duplicates().reset_index(drop=True)

    statistic_suffixes = statistic_suffixes or {"mean": "mean", "std": "std"}
    aggregation = {}
    for metric_name in metric_columns:
        for statistic, suffix in statistic_suffixes.items():
            aggregation[f"{metric_name}_{suffix}"] = pd.NamedAgg(column=metric_name, aggfunc=statistic)

    return per_file_metrics.groupby(group_columns, dropna=False).agg(**aggregation).reset_index()


def compute_metrics_from_merged_outputs(
    *,
    merged_output_folder: Union[str, Path],
    scene_point_cloud_folder: Union[str, Path],
    input_configs: Iterable[dict[str, Any]],
    config_names: Optional[Iterable[str]] = None,
    merged_output_format: str = "laz",
    target_file_suffix: str = ".ply",
    scene_point_cloud_instance_target_column: str = "treeID",
    prediction_column: str = "instance_segmentation_prediction",
    invalid_instance_id: int = -1,
    unlabeled_instance_id: Optional[int] = None,
    scene_point_cloud_invalid_instance_id: int = 0,
    scene_point_cloud_unlabeled_instance_id: Optional[int] = None,
    detection_metric_matching_method: str = "panoptic_segmentation",
    segmentation_metric_matching_method: str = "for_ai_net_coverage",
    metrics_voxel_size: Optional[float] = None,
    min_tree_height: Optional[float] = None,
    min_tree_width: Optional[float] = None,
    num_parallel_runs: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Recompute metrics from saved merged outputs without rerunning tile merging.

    Args:
        merged_output_folder: Folder containing saved merged outputs organized by tile input name and config name.
        scene_point_cloud_folder: Folder containing the untiled scene-level point clouds.
        input_configs: Input configurations restricting which tile-input folders and scene point clouds are
            considered during metric computation.
        config_names: Optional configuration names restricting which merged-output subfolders are considered.
        merged_output_format: File extension of saved merged outputs.
        target_file_suffix: Preferred suffix of target point cloud files.
        scene_point_cloud_instance_target_column: Instance target column in the target point clouds.
        prediction_column: Prediction column in the merged output files.
        invalid_instance_id: Instance ID used for invalid or missing predictions.
        unlabeled_instance_id: Optional target instance ID that should be excluded from evaluation.
        scene_point_cloud_invalid_instance_id: Instance ID in the scene-level target point clouds that should be
            preserved as invalid during label normalization.
        scene_point_cloud_unlabeled_instance_id: Optional unlabeled instance ID in the scene-level target point
            clouds that should be preserved during label normalization.
        detection_metric_matching_method: Matching strategy for the detection metrics.
        segmentation_metric_matching_method: Matching strategy for the segmentation metrics.
        metrics_voxel_size: Optional voxel size used to downsample predictions and targets before metric computation.
        min_tree_height: Optional minimum tree height used for additional target-filtered metrics.
        min_tree_width: Optional minimum tree width used for additional target-filtered metrics.
        num_parallel_runs: Number of worker processes or threads used while recomputing per-file metrics.

    Returns:
        Tuple containing:
        1. Per-file metric rows.
        2. Per-tile-input/config summary DataFrame.
        3. Per-config summary DataFrame.
    """

    merged_output_folder = Path(merged_output_folder)
    scene_point_cloud_folder = Path(scene_point_cloud_folder)
    if num_parallel_runs < 1:
        raise ValueError(f"'num_parallel_runs' must be at least 1: {num_parallel_runs}.")

    relevant_inputs = [safe_path_name(input_config["name"]) for input_config in input_configs]
    relevant_configs = None if config_names is None else {safe_path_name(config_name) for config_name in config_names}

    metric_jobs = []

    for tile_input_dir in sorted([path for path in merged_output_folder.iterdir() if path.is_dir()]):
        if tile_input_dir.name not in relevant_inputs:
            continue

        for group_output_dir in sorted([path for path in tile_input_dir.iterdir() if path.is_dir()]):
            if relevant_configs is not None and group_output_dir.name not in relevant_configs:
                continue
            prediction_paths = sorted(group_output_dir.glob(f"*.{merged_output_format}"))
            if prediction_paths:
                metric_jobs.append(
                    {
                        "tile_input_name": tile_input_dir.name,
                        "config_name": group_output_dir.name,
                        "prediction_paths": prediction_paths,
                        "per_file_cache_path": group_output_dir
                        / f"{_metrics_cache_name('metrics_per_file', metrics_voxel_size, min_tree_height, min_tree_width)}.csv",
                        "total_cache_path": group_output_dir
                        / f"{_metrics_cache_name('metrics_total', metrics_voxel_size, min_tree_height, min_tree_width)}.csv",
                        "scene_point_cloud_folder": scene_point_cloud_folder,
                        "target_file_suffix": target_file_suffix,
                        "scene_point_cloud_instance_target_column": scene_point_cloud_instance_target_column,
                        "prediction_column": prediction_column,
                        "invalid_instance_id": invalid_instance_id,
                        "unlabeled_instance_id": unlabeled_instance_id,
                        "detection_metric_matching_method": detection_metric_matching_method,
                        "segmentation_metric_matching_method": segmentation_metric_matching_method,
                        "metrics_voxel_size": metrics_voxel_size,
                        "min_tree_height": min_tree_height,
                        "min_tree_width": min_tree_width,
                        "scene_point_cloud_invalid_instance_id": scene_point_cloud_invalid_instance_id,
                        "scene_point_cloud_unlabeled_instance_id": scene_point_cloud_unlabeled_instance_id,
                    }
                )

    if not metric_jobs:
        _print_progress("No merged outputs found for metric computation.")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    _print_progress(
        f"Computing metrics for {len(metric_jobs)} tile-input/config groups with {num_parallel_runs} worker(s)."
    )

    job_argument_order = (
        "tile_input_name",
        "config_name",
        "prediction_paths",
        "per_file_cache_path",
        "total_cache_path",
        "scene_point_cloud_folder",
        "target_file_suffix",
        "scene_point_cloud_instance_target_column",
        "prediction_column",
        "invalid_instance_id",
        "unlabeled_instance_id",
        "detection_metric_matching_method",
        "segmentation_metric_matching_method",
        "metrics_voxel_size",
        "min_tree_height",
        "min_tree_width",
        "scene_point_cloud_invalid_instance_id",
        "scene_point_cloud_unlabeled_instance_id",
    )
    metric_job_args = [tuple(job[key] for key in job_argument_order) for job in metric_jobs]

    if num_parallel_runs == 1:
        metric_results = [_compute_prediction_group_metrics(*job_args) for job_args in metric_job_args]
    else:
        with mp.get_context("spawn").Pool(
            processes=num_parallel_runs,
            initializer=_initialize_metric_worker,
        ) as pool:
            metric_results = pool.starmap(_compute_prediction_group_metrics, metric_job_args)

    # separate metrics for each input folder
    per_file_metrics = pd.concat([result["per_file_metrics"] for result in metric_results], ignore_index=True)
    per_input_metrics = pd.concat([result["total_metrics"] for result in metric_results], ignore_index=True)

    assert len(per_input_metrics) == len(metric_job_args)
    # aggregate metrics across inputs
    overall_metrics = aggregate_metric_rows(
        per_input_metrics,
        group_columns=["config_name"],
        metric_columns=[
            column
            for column in [
                *evaluation_metric_columns(),
                *_overlap_only_metric_columns(),
                *(f"large_trees_only_{metric_name}" for metric_name in evaluation_metric_columns()),
            ]
            if column in per_input_metrics.columns
        ],
        statistic_suffixes={"mean": "avg", "std": "std"},
    )

    _print_progress("Finished metric aggregation.")

    return per_file_metrics, per_input_metrics, overall_metrics


def evaluate_tile_merging_sweep(
    *,
    tile_input_folders: Iterable[Union[str, Path]],
    tile_width: float,
    tile_stride: float,
    crop_tiles_to_width: bool = False,
    tile_merger_configurations: list[dict[str, Any]],
    scene_point_cloud_folder: Union[str, Path],
    merged_output_folder: Union[str, Path],
    metrics_output_folder: Optional[Union[str, Path]] = None,
    downsampled_output_folder: Optional[Union[str, Path]] = None,
    merged_output_format: str = "laz",
    target_file_suffix: str = ".ply",
    instance_prediction_column: str = "instance_segmentation",
    tile_instance_target_column: str = "instance_segmentation_target",
    tile_indices_column: str = "indices",
    full_resolution_tile_indices_column: str = "point_indices",
    buffer_width: Optional[float] = None,
    scene_point_cloud_instance_target_column: str = "treeID",
    invalid_instance_id: int = -1,
    unlabeled_instance_id: Optional[int] = None,
    scene_point_cloud_invalid_instance_id: int = 0,
    scene_point_cloud_unlabeled_instance_id: Optional[int] = None,
    detection_metric_matching_method: str = "panoptic_segmentation",
    segmentation_metric_matching_method: str = "for_ai_net_coverage",
    metrics_voxel_size: Optional[float] = None,
    min_tree_height: Optional[float] = None,
    min_tree_width: Optional[float] = None,
    recompute_metrics_only: bool = False,
    num_parallel_runs: int = 16,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Evaluate multiple tile-merger configurations across one or more tile-input folders.

    Args:
        tile_input_folders: Folders containing per-scene tile subfolders. The sweep builds input configurations
            internally from these paths.
        tile_width: Tile width shared by all tile-input folders.
        tile_stride: Tile stride shared by all tile-input folders.
        crop_tiles_to_width: If :code:`True`, every input tile is cropped to a centered square with
            :code:`tile_width` before merging, and :code:`buffer_width` must also be specified.
        tile_merger_configurations: Tile-merger configurations passed to :func:`create_tile_merger`.
        scene_point_cloud_folder: Folder containing the untiled scene-level point clouds.
        merged_output_folder: Folder where merged outputs are stored or written.
        metrics_output_folder: Optional folder where the resulting metric CSV files are written.
        downsampled_output_folder: Optional folder for the merged prediction on the downsampled points
            (:code:`<point cloud>_downsampled.ply`) and the per-tile intermediate results. It uses the same
            :code:`<tile input>/<config>` structure as :code:`merged_output_folder`. If :code:`None`, neither is
            written.
        merged_output_format: File extension used for saved merged outputs.
        target_file_suffix: Preferred suffix of target point cloud files.
        instance_prediction_column: Prediction column to read from tile files before merging.
        tile_instance_target_column: Optional tile-level target column forwarded to the merger when present.
        tile_indices_column: Column containing original point indices for tile points.
        full_resolution_tile_indices_column: Column containing original point indices for points in the companion
            full-resolution :code:`tile_full_*` files.
        buffer_width: Optional buffer width used to recompute :code:`is_in_buffer` for each tile during merging. This
            is required when :code:`crop_tiles_to_width` is enabled and is then computed from the cropped tiles.
        scene_point_cloud_instance_target_column: Instance target column in the scene-level target point clouds.
        invalid_instance_id: Instance ID used for invalid or missing predictions.
        unlabeled_instance_id: Optional target instance ID that should be excluded from evaluation.
        scene_point_cloud_invalid_instance_id: Instance ID in the scene-level target point clouds that should be
            preserved as invalid during label normalization.
        scene_point_cloud_unlabeled_instance_id: Optional unlabeled instance ID in the scene-level target point
            clouds that should be preserved during label normalization.
        detection_metric_matching_method: Matching strategy for the detection metrics.
        segmentation_metric_matching_method: Matching strategy for the segmentation metrics.
        metrics_voxel_size: Optional voxel size used to downsample predictions and targets before metric computation.
        min_tree_height: Optional minimum tree height used for additional target-filtered metrics.
        min_tree_width: Optional minimum tree width used for additional target-filtered metrics.
        recompute_metrics_only: If :code:`True`, skip tile merging and recompute metrics from existing merged outputs.
        num_parallel_runs: Number of workers used for tile merging and metric recomputation.

    Returns:
        Tuple containing:
        1. Per-file metrics.
        2. Per-input/config summary DataFrame.
        3. Per-config summary DataFrame.
    """

    merged_output_folder = Path(merged_output_folder)
    if downsampled_output_folder is not None:
        downsampled_output_folder = Path(downsampled_output_folder)
    scene_point_cloud_folder = Path(scene_point_cloud_folder)
    input_configs = build_input_configs(tile_input_folders, tile_width=tile_width, tile_stride=tile_stride)

    if num_parallel_runs < 1:
        raise ValueError(f"'num_parallel_runs' must be at least 1: {num_parallel_runs}.")
    if crop_tiles_to_width and buffer_width is None:
        raise ValueError("'buffer_width' must be specified when 'crop_tiles_to_width' is enabled.")

    if not recompute_metrics_only:
        merge_tasks: list[dict[str, Any]] = []
        for input_config in input_configs:
            tile_input_name = input_config["name"]
            tile_input_folder = Path(input_config["tile_input_folder"])

            tile_folders = sorted(path for path in tile_input_folder.iterdir() if path.is_dir())
            for tile_merger_config in tile_merger_configurations:
                missing_tile_folders = [
                    tile_folder
                    for tile_folder in tile_folders
                    if not merged_output_path(
                        merged_output_folder=merged_output_folder,
                        tile_input_name=tile_input_name,
                        config_name=tile_merger_config["name"],
                        point_cloud_id=tile_folder.stem,
                        merged_output_format=merged_output_format,
                    ).exists()
                ]
                if missing_tile_folders:
                    merge_tasks.append(
                        {
                            "tile_input_name": tile_input_name,
                            "tile_folders": missing_tile_folders,
                            "tile_merger_config": tile_merger_config,
                            "tile_width": input_config["tile_width"],
                            "tile_stride": input_config["tile_stride"],
                        }
                    )

        if merge_tasks:
            total_missing_outputs = sum(len(task["tile_folders"]) for task in merge_tasks)
            _print_progress(
                f"Merging {total_missing_outputs} scene point clouds across {len(merge_tasks)} "
                f"tile-input/config groups with {num_parallel_runs} worker(s)."
            )
        else:
            _print_progress("All merged outputs already exist. Skipping tile merging.")

        merge_progress_lock = Lock()
        completed_merge_tasks = 0

        def run_merge_task(task: dict[str, Any]) -> None:
            nonlocal completed_merge_tasks
            merger = create_tile_merger(config=task["tile_merger_config"], invalid_instance_id=invalid_instance_id)
            config_name = task["tile_merger_config"]["name"]
            group_name = f"{task['tile_input_name']} / {config_name}"
            _print_progress(f"Starting merge for {group_name} ({len(task['tile_folders'])} scene point clouds).")

            for tile_folder in task["tile_folders"]:
                output_path = merged_output_path(
                    merged_output_folder=merged_output_folder,
                    tile_input_name=task["tile_input_name"],
                    config_name=config_name,
                    point_cloud_id=tile_folder.stem,
                    merged_output_format=merged_output_format,
                )
                if output_path.exists():
                    continue

                downsampled_scene_output_path = None
                intermediate_results_dir = None
                if downsampled_output_folder is not None:
                    downsampled_scene_output_path = merged_output_path(
                        merged_output_folder=downsampled_output_folder,
                        tile_input_name=task["tile_input_name"],
                        config_name=config_name,
                        point_cloud_id=tile_folder.stem,
                        merged_output_format=merged_output_format,
                    )
                    intermediate_results_dir = (
                        downsampled_scene_output_path.parent / downsampled_scene_output_path.stem
                    )

                prediction, scene_point_cloud, is_in_overlap, downsampled_prediction = (
                    merge_tiles_for_scene_point_cloud(
                        tile_folder=tile_folder,
                        merger=merger,
                        scene_point_cloud_folder=scene_point_cloud_folder,
                        target_file_suffix=target_file_suffix,
                        scene_point_cloud_instance_target_column=scene_point_cloud_instance_target_column,
                        instance_prediction_column=instance_prediction_column,
                        tile_instance_target_column=tile_instance_target_column,
                        tile_indices_column=tile_indices_column,
                        full_resolution_tile_indices_column=full_resolution_tile_indices_column,
                        tile_width=task["tile_width"],
                        crop_tiles_to_width=crop_tiles_to_width,
                        tile_stride=task["tile_stride"],
                        buffer_width=buffer_width,
                        minimum_instance_size=task["tile_merger_config"].get("minimum_instance_size"),
                        invalid_instance_id=invalid_instance_id,
                        scene_point_cloud_invalid_instance_id=scene_point_cloud_invalid_instance_id,
                        scene_point_cloud_unlabeled_instance_id=scene_point_cloud_unlabeled_instance_id,
                        intermediate_results_dir=intermediate_results_dir,
                    )
                )
                save_merged_point_cloud(scene_point_cloud, prediction, is_in_overlap, output_path)
                if downsampled_scene_output_path is not None:
                    is_in_downsampled = scene_point_cloud["is_in_downsampled"].to_numpy()
                    save_merged_point_cloud(
                        scene_point_cloud[is_in_downsampled],
                        downsampled_prediction,
                        np.ones(len(downsampled_prediction), dtype=bool),
                        downsampled_scene_output_path.parent / f"{downsampled_scene_output_path.stem}_downsampled.ply",
                    )

            with merge_progress_lock:
                completed_merge_tasks += 1
                _print_progress(f"Finished merge for {group_name} ({completed_merge_tasks}/{len(merge_tasks)} groups).")

        if num_parallel_runs == 1:
            for task in merge_tasks:
                run_merge_task(task)
        else:
            with ThreadPoolExecutor(max_workers=num_parallel_runs) as executor:
                list(executor.map(run_merge_task, merge_tasks))

    _print_progress("Starting metric computation from merged outputs.")
    per_file_metrics, per_input_metrics, overall_metrics = compute_metrics_from_merged_outputs(
        merged_output_folder=merged_output_folder,
        scene_point_cloud_folder=scene_point_cloud_folder,
        input_configs=input_configs,
        config_names=[config["name"] for config in tile_merger_configurations],
        merged_output_format=merged_output_format,
        target_file_suffix=target_file_suffix,
        scene_point_cloud_instance_target_column=scene_point_cloud_instance_target_column,
        prediction_column="instance_segmentation_prediction",
        invalid_instance_id=invalid_instance_id,
        unlabeled_instance_id=unlabeled_instance_id,
        scene_point_cloud_invalid_instance_id=scene_point_cloud_invalid_instance_id,
        scene_point_cloud_unlabeled_instance_id=scene_point_cloud_unlabeled_instance_id,
        detection_metric_matching_method=detection_metric_matching_method,
        segmentation_metric_matching_method=segmentation_metric_matching_method,
        metrics_voxel_size=metrics_voxel_size,
        min_tree_height=min_tree_height,
        min_tree_width=min_tree_width,
        num_parallel_runs=1,  #  num_parallel_runs,
    )

    if metrics_output_folder is not None:
        metrics_output_folder = Path(metrics_output_folder)
        metrics_output_folder.mkdir(exist_ok=True, parents=True)
        per_file_metrics.to_csv(metrics_output_folder / "tile_merging_metrics_per_file.csv", index=False)
        per_input_metrics.to_csv(metrics_output_folder / "tile_merging_metrics_per_tile_input.csv", index=False)
        overall_metrics.to_csv(metrics_output_folder / "tile_merging_metrics.csv", index=False)
        _print_progress(f"Saved metric tables to {metrics_output_folder}.")

    return per_file_metrics, per_input_metrics, overall_metrics
