__all__ = ["evaluate_mask_resolution", "resolve_instance_masks"]

from pathlib import Path
from typing import Any, cast, Literal

import numpy as np
import pandas as pd
from pointtorch import PointCloud, read
from pointtorch.io import PointCloudReader
import torch

from pointtree_former_evaluation.file_utils import get_full_resolution_tile_path
from pointtree_former_evaluation.metrics import create_metrics, downsample_metric_inputs, metric_columns


def resolve_instance_masks(
    point_cloud: PointCloud,
    invalid_instance_id: int = -1,
    mask_write_resolution: Literal["point_probability", "prefer_higher_score"] = "prefer_higher_score",
    skip_fragment_threshold: float | None = None,
) -> np.ndarray:
    """Resolves overlapping instance mask predictions into one instance id per point.

    The input point cloud is expected to contain one boolean mask column and one probability column per predicted
    instance. Instance columns must follow the naming convention ``instance_{raw_id}_{score}`` /
    ``instance_{raw_id}_{score}_prob`` so the function can recover the instance ID and score.

    If ``mask_write_resolution`` is ``"prefer_higher_score"``, proposals are processed from highest to lowest score and
    only fill points that are still unassigned. If it is ``"point_probability"``, an instance proposal can overwrite
    previously assigned points when its per-point probability is larger than the currently stored probability.

    Args:
        point_cloud: Point cloud containing per-instance mask and probability columns.
        invalid_instance_id: Instance id used for points that remain unassigned.
        mask_write_resolution: Strategy used to resolve conflicts between overlapping masks.
        skip_fragment_threshold: If set, skip proposals that lose more than this fraction of their points
            after resolving overlaps.

    Returns:
        Array of resolved instance ids with one entry per point.
    """
    instance_ids = np.full(len(point_cloud), fill_value=invalid_instance_id, dtype=np.int64)

    unique_instance_ids = np.unique(
        [
            column.split("instance_", maxsplit=1)[1].split("_", maxsplit=1)[0]
            for column in point_cloud.columns
            if column.startswith("instance_")
            and column not in ["instance_segmentation", "instance_segmentation_target", "instance_probabilities"]
        ]
    )
    instance_scores = np.zeros(len(unique_instance_ids), dtype=np.float64)
    instance_masks = np.zeros((len(unique_instance_ids), len(point_cloud)), dtype=bool)
    instance_mask_probabilities = np.zeros((len(unique_instance_ids), len(point_cloud)), dtype=np.float64)

    for instance_idx, instance_id in enumerate(unique_instance_ids):
        instance_mask_column = None
        instance_mask_prob_column = None
        for column in point_cloud.columns:
            if not column.startswith("instance") or column in [
                "instance_segmentation",
                "instance_segmentation_target",
                "instance_probabilities",
            ]:
                continue
            if column.startswith(f"instance_{instance_id}_") and "prob" not in column:
                instance_mask_column = column
            if column.startswith(f"instance_{instance_id}_") and "prob" in column:
                instance_mask_prob_column = column
            if instance_mask_column is not None and instance_mask_prob_column is not None:
                break

        assert instance_mask_column is not None
        assert instance_mask_prob_column is not None
        instance_score = float(instance_mask_column.removeprefix(f"instance_{instance_id}_").split("_", maxsplit=1)[0])

        instance_scores[instance_idx] = instance_score
        instance_masks[instance_idx] = point_cloud[instance_mask_column].to_numpy(dtype=bool)
        instance_mask_probabilities[instance_idx] = point_cloud[instance_mask_prob_column].to_numpy(dtype=np.float64)

    best_instance_probabilities = None
    instance_point_probabilities = None
    if mask_write_resolution == "point_probability":
        best_instance_probabilities = np.full(len(point_cloud), fill_value=-1.0, dtype=np.float64)

    min_remaining_fragment_fraction = None if skip_fragment_threshold is None else 1 - skip_fragment_threshold

    instance_sizes = np.zeros(len(instance_scores), dtype=np.float64)
    for instance_idx in reversed(np.argsort(instance_scores, stable=True)):
        instance_id = invalid_instance_id + 1 + instance_idx
        instance_mask = instance_masks[instance_idx]
        instance_proposal = np.flatnonzero(instance_mask)

        if best_instance_probabilities is not None:
            instance_point_probabilities = instance_mask_probabilities[instance_idx][instance_mask]

        if mask_write_resolution == "point_probability":
            instance_point_probabilities = cast(np.ndarray, instance_point_probabilities)
            best_instance_probabilities = cast(np.ndarray, best_instance_probabilities)
            update_mask = instance_point_probabilities > best_instance_probabilities[instance_proposal]
            instance_sizes[instance_idx] = len(instance_proposal)
            update_indices = instance_proposal[update_mask]
            instance_ids[update_indices] = instance_id
            best_instance_probabilities[update_indices] = cast(np.ndarray, instance_point_probabilities)[update_mask]
        else:
            update_mask = instance_ids[instance_proposal] == invalid_instance_id
            if (
                min_remaining_fragment_fraction is not None
                and update_mask.sum() < len(instance_proposal) * min_remaining_fragment_fraction
            ):
                continue
            instance_ids[instance_proposal[update_mask]] = instance_id

    if mask_write_resolution == "point_probability" and skip_fragment_threshold is not None:
        remaining_instance_sizes = np.bincount(
            instance_ids[instance_ids != invalid_instance_id], minlength=len(instance_scores)
        )

        discard_instance_mask = remaining_instance_sizes < instance_sizes * (1 - skip_fragment_threshold)
        discard_point_mask = np.isin(
            instance_ids, np.arange(len(instance_scores))[discard_instance_mask] + invalid_instance_id + 1
        )

        instance_ids[discard_point_mask] = invalid_instance_id

    return instance_ids


def _compute_metrics_for_tile(
    xyz: np.ndarray,
    instance_segmentation_prediction: np.ndarray,
    instance_segmentation_target: np.ndarray,
    *,
    invalid_instance_id: int,
    unlabeled_instance_id: int | None,
    detection_metric_matching_method: str,
    segmentation_metric_matching_method: str,
    count_fp_if_matched_with_fn: bool,
    metrics_voxel_size: float | None,
) -> dict[str, float]:
    """Compute instance segmentation metrics for a single tile.

    Args:
        xyz: Point coordinates corresponding to the metric inputs.
        instance_segmentation_prediction: Predicted instance ID for each tile point.
        instance_segmentation_target: Ground-truth instance ID for each tile point.
        invalid_instance_id: Instance ID used to mark invalid target points.
        unlabeled_instance_id: Optional instance ID used to mark unlabeled target points.
        detection_metric_matching_method: Matching strategy used for instance detection metrics.
        segmentation_metric_matching_method: Matching strategy used for instance segmentation metrics.
        count_fp_if_matched_with_fn: Whether to count false positives that are matched with false
            negatives.
        metrics_voxel_size: Optional voxel size used to downsample points before metric computation.

    Returns:
        Mapping from metric name to scalar metric value.
    """
    instance_segmentation_prediction, instance_segmentation_target = downsample_metric_inputs(
        xyz,
        instance_segmentation_prediction,
        instance_segmentation_target,
        metrics_voxel_size=metrics_voxel_size,
    )

    metric_collection = create_metrics(
        invalid_instance_id=invalid_instance_id,
        unlabeled_instance_id=unlabeled_instance_id,
        detection_metric_matching_method=detection_metric_matching_method,
        segmentation_metric_matching_method=segmentation_metric_matching_method,
        count_fp_if_matched_with_fn=count_fp_if_matched_with_fn,
    )
    metric_collection.update(
        torch.from_numpy(instance_segmentation_prediction),
        torch.from_numpy(instance_segmentation_target),
        reduce=True,
    )
    return {
        metric_name: float(metric_value.item()) for metric_name, metric_value in metric_collection.compute().items()
    }


def select_instance_ids_by_coverage(
    full_tile_target: np.ndarray,
    scene_instance_segmentation_target: np.ndarray,
    *,
    min_instance_tile_coverage: float,
    invalid_instance_id: int,
    unlabeled_instance_id: int | None = None,
) -> tuple[np.ndarray, dict[int, float]]:
    """Select target instance ids whose tile coverage meets a minimum threshold.

    Tile coverage of an instance is computed as the fraction of its total points that appear in the full-resolution
    tile.

    Args:
        full_tile_target: Instance IDs for the full-resolution points contained in the tile.
        scene_instance_segmentation_target: Instance IDs for the full-resolution scene point cloud.
        min_instance_tile_coverage: Minimum coverage required for an instance to be selected.
        invalid_instance_id: Instance ID assigned to points not belonging to any instance.
        unlabeled_instance_id: Optional instance ID assigned to unlabeled points.

    Returns:
        A tuple containing the selected instance IDs and the tile coverage by instance ID for all valid instances
        present in the tile.
    """

    valid_scene_mask = scene_instance_segmentation_target != invalid_instance_id
    valid_tile_mask = full_tile_target != invalid_instance_id
    if unlabeled_instance_id is not None:
        valid_scene_mask &= scene_instance_segmentation_target != unlabeled_instance_id
        valid_tile_mask &= full_tile_target != unlabeled_instance_id

    scene_instance_ids, scene_instance_counts = np.unique(
        scene_instance_segmentation_target[valid_scene_mask], return_counts=True
    )
    tile_instance_ids, tile_instance_counts = np.unique(full_tile_target[valid_tile_mask], return_counts=True)

    scene_count_by_instance = {
        int(instance_id): int(instance_count)
        for instance_id, instance_count in zip(scene_instance_ids, scene_instance_counts)
    }
    coverage_by_instance = {
        int(instance_id): int(tile_instance_count) / scene_count_by_instance[int(instance_id)]
        for instance_id, tile_instance_count in zip(tile_instance_ids, tile_instance_counts)
        if int(instance_id) in scene_count_by_instance and scene_count_by_instance[int(instance_id)] > 0
    }

    assert all([coverage >= 0 and coverage <= 1 for coverage in coverage_by_instance.values()])

    selected_instance_ids = np.array(
        [
            instance_id
            for instance_id, coverage in coverage_by_instance.items()
            if coverage >= min_instance_tile_coverage
        ],
        dtype=np.int64,
    )
    return selected_instance_ids, coverage_by_instance


def compute_tile_metrics(
    tile_point_cloud: PointCloud,
    scene_point_cloud: PointCloud,
    full_resolution_tile_point_cloud: PointCloud,
    *,
    target_column: str = "instance_segmentation_target",
    scene_target_column: str = "instance_id",
    tile_indices_column: str = "point_indices",
    invalid_instance_id: int = -1,
    unlabeled_instance_id: int | None = None,
    detection_metric_matching_method: str = "panoptic_segmentation",
    segmentation_metric_matching_method: str = "for_ai_net_coverage",
    count_fp_if_matched_with_fn: bool = False,
    mask_write_resolution: Literal["point_probability", "prefer_higher_score"] = "prefer_higher_score",
    skip_fragment_threshold: float | None = None,
    min_instance_tile_coverage: float | None = None,
    metrics_voxel_size: float | None = None,
) -> tuple[dict[str, float], dict[str, float | int]]:
    """Resolve tile instance masks and compute evaluation metrics for one tile.

    Predicted per-instance mask columns in the tile point cloud are first converted into one instance ID per point. The
    resolved prediction is then evaluated against the tile target labels. If ``min_instance_tile_coverage`` is provided,
    the function also computes metrics on the subset of target instances whose full-scene coverage inside the tile
    reaches that threshold.

    Args:
        tile_point_cloud: Downsampled tile point cloud containing predicted instance masks and tile-level target
            labels.
        scene_point_cloud: Scene-level point cloud containing full-resolution target instance ids.
        full_resolution_tile_point_cloud: Full-resolution tile point cloud used to determine how much of each instance
            is covered by the tile.
        target_column: Column containing tile-level target instance IDs.
        scene_target_column: Column containing scene-level target instance IDs.
        tile_indices_column: Column mapping full-resolution tile points to point indices in the
            scence-level point cloud.
        invalid_instance_id: Instance ID assigned to points not belonging to any instance.
        unlabeled_instance_id: Optional instance ID assigned to unlabeled points.
        detection_metric_matching_method: Matching strategy used for instance detection metrics.
        segmentation_metric_matching_method: Matching strategy used for instance segmentation metrics.
        count_fp_if_matched_with_fn: Whether to count false positives matched with false negatives.
        mask_write_resolution: Strategy used to resolve overlapping predicted masks.
        skip_fragment_threshold: If set, skip proposals that lose more than this fraction of their points
            after resolving overlaps.
        min_instance_tile_coverage: Minimum coverage required for an instance to be included in the metrics.
        metrics_voxel_size: Optional voxel size used to downsample points before metric computation.

    Returns:
        Tuple containing the computed metrics and additional per-tile summary information.
    """

    instance_segmentation_prediction = resolve_instance_masks(
        tile_point_cloud,
        invalid_instance_id=invalid_instance_id,
        mask_write_resolution=mask_write_resolution,
        skip_fragment_threshold=skip_fragment_threshold,
    )
    instance_segmentation_target = tile_point_cloud[target_column].to_numpy(dtype=np.int64)
    scene_instance_segmentation_target = scene_point_cloud[scene_target_column].to_numpy(dtype=np.int64)
    tile_xyz = tile_point_cloud.xyz()

    metrics = _compute_metrics_for_tile(
        tile_xyz,
        instance_segmentation_prediction,
        instance_segmentation_target,
        invalid_instance_id=invalid_instance_id,
        unlabeled_instance_id=unlabeled_instance_id,
        detection_metric_matching_method=detection_metric_matching_method,
        segmentation_metric_matching_method=segmentation_metric_matching_method,
        count_fp_if_matched_with_fn=count_fp_if_matched_with_fn,
        metrics_voxel_size=metrics_voxel_size,
    )

    extra_info: dict[str, float | int] = {
        "coverage_threshold": float("nan") if min_instance_tile_coverage is None else min_instance_tile_coverage,
        "num_target_instances_contained_only": 0,
        "num_points_contained_only": 0,
        "mean_target_coverage": float("nan"),
    }

    if min_instance_tile_coverage is not None:
        point_indices = full_resolution_tile_point_cloud[tile_indices_column].to_numpy(dtype=np.int64)
        full_tile_target = scene_instance_segmentation_target[point_indices]
        selected_instance_ids, coverage_by_instance = select_instance_ids_by_coverage(
            full_tile_target,
            scene_instance_segmentation_target,
            invalid_instance_id=invalid_instance_id,
            unlabeled_instance_id=unlabeled_instance_id,
            min_instance_tile_coverage=min_instance_tile_coverage,
        )

        contained_target_mask = np.isin(instance_segmentation_target, selected_instance_ids)
        contained_metrics = _compute_metrics_for_tile(
            tile_xyz[contained_target_mask],
            instance_segmentation_prediction[contained_target_mask],
            instance_segmentation_target[contained_target_mask],
            invalid_instance_id=invalid_instance_id,
            unlabeled_instance_id=unlabeled_instance_id,
            detection_metric_matching_method=detection_metric_matching_method,
            segmentation_metric_matching_method=segmentation_metric_matching_method,
            count_fp_if_matched_with_fn=count_fp_if_matched_with_fn,
            metrics_voxel_size=metrics_voxel_size,
        )
        for metric_name, metric_value in contained_metrics.items():
            metrics[f"contained_only_{metric_name}"] = metric_value

        extra_info["num_target_instances_contained_only"] = int(len(selected_instance_ids))
        extra_info["num_points_contained_only"] = int(contained_target_mask.sum())
        if coverage_by_instance:
            extra_info["mean_target_coverage"] = float(np.mean(list(coverage_by_instance.values())))

    return metrics, extra_info


def _iter_tile_inputs(
    instance_proposals_folder: Path,
    scene_point_cloud_folder: Path,
    tile_folder: Path,
    scene_point_cloud_suffix: str = ".h5",
) -> list[tuple[PointCloud, Path, Path, str]]:
    """Collect scene point clouds and corresponding tile file paths for mask-resolution evaluation.

    The function expects ``instance_proposals_folder`` and ``tile_folder``
    to contain one subfolder per scene.

    Args:
        instance_proposals_folder: Root folder containing per-scene subfolders with
            downsampled tile predictions.
        scene_point_cloud_folder: Folder containing scene-level point clouds.
        tile_folder: Root folder containing per-scene subfolders with
            full-resolution tiles.
        scene_point_cloud_suffix: File suffix used for scene-level point clouds.

    Returns:
        List of tuples containing the loaded scene point cloud, the downsampled tile path, the
        corresponding full-resolution tile path, and the path of the instance proposal folder.
    """

    reader = PointCloudReader()
    supported_file_formats = set(reader.supported_file_formats())

    inputs: list[tuple[PointCloud, Path, Path, str]] = []
    for subfolder in sorted(instance_proposals_folder.iterdir()):
        if not subfolder.is_dir():
            continue

        scene_point_cloud = read((scene_point_cloud_folder / subfolder.stem).with_suffix(scene_point_cloud_suffix))
        for file in sorted(subfolder.iterdir()):
            if file.suffix.removeprefix(".") not in supported_file_formats:
                continue
            if not file.name.startswith("tile_") or file.name.startswith("tile_full_"):
                continue

            full_resolution_tile_path = get_full_resolution_tile_path(tile_folder / subfolder.name / file.name)
            inputs.append((scene_point_cloud, file, full_resolution_tile_path, str(instance_proposals_folder)))

    return inputs


def evaluate_mask_resolution(
    instance_proposals_folders: list[Path],
    scene_point_cloud_folder: Path,
    tile_folders: list[Path],
    settings: list[dict[str, Any]],
    *,
    target_column: str = "instance_segmentation_target",
    scene_target_column: str = "instance_id",
    tile_indices_column: str = "point_indices",
    invalid_instance_id: int = -1,
    unlabeled_instance_id: int | None = None,
    detection_metric_matching_method: str = "panoptic_segmentation",
    segmentation_metric_matching_method: str = "for_ai_net_coverage",
    count_fp_if_matched_with_fn: bool = False,
    min_instance_tile_coverage: float | None = None,
    metrics_voxel_size: float | None = None,
    scene_point_cloud_suffix: str = ".h5",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate multiple mask-resolution settings across a collection of tiles.

    Args:
        instance_proposals_folder: List of root folders, containing per-scene subfolders with
            downsampled tile predictions.
        scene_point_cloud_folder: Folder containing scene-level point clouds.
        tile_folder: List of root folders, containing per-scene subfolders with full-resolution tiles.
        settings: Mask-resolution configurations passed through to :func:`compute_tile_metrics`. Each
            setting is expected to include ``mask_write_resolution`` and ``skip_fragment_threshold``.
        target_column: Column containing tile-level target instance ids.
        scene_target_column: Column containing scene-level target instance ids.
        tile_indices_column: Column mapping full-resolution tile points to the scene-level target array.
        invalid_instance_id: Invalid instance id used during mask resolution and metric
            evaluation.
        unlabeled_instance_id: Optional instance id representing unlabeled target points.
        detection_metric_matching_method: Matching strategy used for detection metrics.
        segmentation_metric_matching_method: Matching strategy used for segmentation metrics.
        count_fp_if_matched_with_fn: Whether to count false positives matched with false
            negatives.
        min_instance_tile_coverage: Optional minimum scene-to-tile coverage used for the
            contained-instance subset metrics.
        metrics_voxel_size: Optional voxel size used to downsample points before metric computation.
        scene_point_cloud_suffix: File suffix used for scene-level point clouds.

    Returns:
        Tuple containing the per-tile metric DataFrame and the aggregated metric summary by
        configuration, where summary statistics are computed across folders.
    """
    rows: list[dict[str, float | int | str]] = []
    if len(instance_proposals_folders) != len(tile_folders):
        raise ValueError("instance_proposals_folder and tile_folder must contain the same number of folders.")

    tile_inputs: list[tuple[PointCloud, Path, Path, str]] = []
    for proposals_folder, full_resolution_tile_folder in zip(instance_proposals_folders, tile_folders):
        tile_inputs.extend(
            _iter_tile_inputs(
                proposals_folder,
                scene_point_cloud_folder,
                full_resolution_tile_folder,
                scene_point_cloud_suffix=scene_point_cloud_suffix,
            )
        )

    for setting in settings:
        for scene_point_cloud, tile_path, full_resolution_tile_path, folder_label in tile_inputs:
            print(tile_path)
            tile_point_cloud = read(tile_path)
            full_resolution_tile_point_cloud = read(full_resolution_tile_path)

            metrics, extra_info = compute_tile_metrics(
                tile_point_cloud,
                scene_point_cloud=scene_point_cloud,
                full_resolution_tile_point_cloud=full_resolution_tile_point_cloud,
                target_column=target_column,
                scene_target_column=scene_target_column,
                tile_indices_column=tile_indices_column,
                invalid_instance_id=invalid_instance_id,
                unlabeled_instance_id=unlabeled_instance_id,
                detection_metric_matching_method=detection_metric_matching_method,
                segmentation_metric_matching_method=segmentation_metric_matching_method,
                count_fp_if_matched_with_fn=count_fp_if_matched_with_fn,
                min_instance_tile_coverage=min_instance_tile_coverage,
                metrics_voxel_size=metrics_voxel_size,
                **setting,
            )

            row: dict[str, float | int | str] = {
                "folder": folder_label,
                "scene": tile_path.parent.stem,
                "tile": tile_path.stem,
                "config": f"{setting['mask_write_resolution']}_{setting['skip_fragment_threshold']}",
            }
            row.update(extra_info)
            row.update(metrics)
            rows.append(row)

    tile_metrics_df = pd.DataFrame(rows)
    tile_metrics_df = tile_metrics_df.sort_values(["config", "folder", "scene", "tile"]).reset_index(drop=True)

    base_metric_columns = list(metric_columns())
    tile_metric_columns = [
        column
        for column in tile_metrics_df.columns
        if any(column == metric_name or column.endswith(f"_{metric_name}") for metric_name in base_metric_columns)
    ]
    folder_metrics_df = tile_metrics_df.groupby(["config", "folder"], as_index=False)[tile_metric_columns].mean()
    tile_metrics_summary = folder_metrics_df.groupby("config")[tile_metric_columns].agg(["mean", "std"])
    tile_metrics_summary.columns = [f"{column}_{stat}" for column, stat in tile_metrics_summary.columns]
    tile_metrics_summary = tile_metrics_summary.reset_index()
    thresholds = [
        float(config_name.split("_")[-1]) if config_name.split("_")[-1] != "None" else 1.0
        for config_name in tile_metrics_summary["config"].tolist()
    ]
    tile_metrics_summary.insert(1, "threshold", thresholds)

    return tile_metrics_df, tile_metrics_summary
