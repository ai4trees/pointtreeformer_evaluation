"""Metric helpers for block-merging instance-segmentation evaluation."""

__all__ = [
    "create_metrics",
    "compute_folder_metrics",
    "downsample_metric_inputs",
    "filter_target_instances",
    "metric_columns",
    "select_target_instance_ids_by_size",
]


from pathlib import Path
from typing import Optional

import numpy as np
from pointtorch import read
from pointtorch.operations.numpy import voxel_downsampling
import torch

from pointtorch_dev.metrics.instance_segmentation import (
    InstanceDetectionF1Score,
    InstanceDetectionPrecision,
    InstanceDetectionRecall,
    InstanceSegmentationMeanIoU,
    InstanceSegmentationMeanPrecision,
    InstanceSegmentationMeanRecall,
)
from torchmetrics import MetricCollection


def metric_columns() -> tuple[str, ...]:
    """Return the metric names used for instance-segmentation evaluation."""

    return (
        "instance_detection_f1_score",
        "instance_detection_precision",
        "instance_detection_recall",
        "instance_segmentation_m_iou",
        "instance_segmentation_m_precision",
        "instance_segmentation_m_recall",
    )


def downsample_metric_inputs(
    xyz: np.ndarray,
    *arrays: np.ndarray,
    metrics_voxel_size: Optional[float],
) -> tuple[np.ndarray, ...]:
    """Downsample metric inputs."""

    if metrics_voxel_size is None:
        return arrays
    if metrics_voxel_size <= 0:
        raise ValueError("'metrics_voxel_size' must be larger than 0.")

    _, downsampling_indices, _ = voxel_downsampling(
        xyz,
        metrics_voxel_size,
        point_aggregation="nearest_neighbor",
    )
    return tuple(array[downsampling_indices] for array in arrays)


def select_target_instance_ids_by_size(
    xyz: np.ndarray,
    target: np.ndarray,
    *,
    invalid_instance_id: int,
    unlabeled_instance_id: Optional[int] = None,
    min_tree_height: Optional[float] = None,
    min_tree_width: Optional[float] = None,
) -> np.ndarray:
    """Select target instance IDs whose height and width satisfy the requested minimum thresholds."""

    if min_tree_height is not None and min_tree_height < 0:
        raise ValueError("'min_tree_height' must be non-negative or None.")
    if min_tree_width is not None and min_tree_width < 0:
        raise ValueError("'min_tree_width' must be non-negative or None.")

    valid_mask = target != invalid_instance_id
    if unlabeled_instance_id is not None:
        valid_mask = np.logical_and(valid_mask, target != unlabeled_instance_id)

    if min_tree_height is None and min_tree_width is None:
        return np.unique(target[valid_mask])

    selected_instance_ids: list[int] = []
    for instance_id in np.unique(target[valid_mask]):
        instance_xyz = xyz[target == instance_id]

        height = float(instance_xyz[:, 2].max() - instance_xyz[:, 2].min())
        xy = instance_xyz[:, :2]
        width = float((xy.max(axis=0) - xy.min(axis=0)).max())

        if min_tree_height is not None and height < min_tree_height:
            continue
        if min_tree_width is not None and width < min_tree_width:
            continue

        selected_instance_ids.append(int(instance_id))

    return np.asarray(selected_instance_ids, dtype=np.int64)


def filter_target_instances(
    target: np.ndarray,
    selected_instance_ids: np.ndarray,
    *,
    invalid_instance_id: int,
    unlabeled_instance_id: Optional[int] = None,
) -> np.ndarray:
    """Set all valid target instances outside ``selected_instance_ids`` to ``invalid_instance_id``."""

    filtered_target = target.copy()
    valid_mask = filtered_target != invalid_instance_id
    if unlabeled_instance_id is not None:
        valid_mask = np.logical_and(valid_mask, filtered_target != unlabeled_instance_id)

    keep_mask = np.isin(filtered_target, selected_instance_ids)
    filtered_target[np.logical_and(valid_mask, ~keep_mask)] = invalid_instance_id

    return filtered_target


def _read_prediction(prediction_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read prediction labels and coordinates from a merged point cloud."""

    try:
        prediction_point_cloud = read(
            prediction_path,
            columns=["x", "y", "z", "instance_id", "instance_segmentation_prediction"],
        )
        target = prediction_point_cloud["instance_id"].to_numpy(dtype=np.int64)
        prediction = prediction_point_cloud["instance_segmentation_prediction"].to_numpy(dtype=np.int64)
    except KeyError:
        prediction_point_cloud = read(
            prediction_path,
            columns=["x", "y", "z", "instance_id", "instance_id_prediction"],
        )
        target = prediction_point_cloud["instance_id"].to_numpy(dtype=np.int64)
        prediction = prediction_point_cloud["instance_id_prediction"].to_numpy(dtype=np.int64)

    return prediction_point_cloud.xyz(), target, prediction


def compute_folder_metrics(
    merged_point_cloud_folder: Path,
    invalid_instance_id: int,
    unlabeled_instance_id: Optional[int] = None,
    detection_metric_matching_method: str = "panoptic_segmentation",
    segmentation_metric_matching_method: str = "for_ai_net_coverage",
    count_fp_if_matched_with_fn: bool = False,
    min_tree_height: Optional[float] = None,
    min_tree_width: Optional[float] = None,
    metrics_voxel_size: Optional[float] = None,
) -> dict[str, float]:
    """Compute global instance detection and segmentation metrics for one merged-point-cloud folder."""

    metric_collection = create_metrics(
        invalid_instance_id=invalid_instance_id,
        unlabeled_instance_id=unlabeled_instance_id,
        detection_metric_matching_method=detection_metric_matching_method,
        segmentation_metric_matching_method=segmentation_metric_matching_method,
        count_fp_if_matched_with_fn=count_fp_if_matched_with_fn,
    )
    compute_large_tree_metrics = False

    large_tree_metric_collection = None
    if min_tree_height is not None and min_tree_width is not None:
        compute_large_tree_metrics = True
        large_tree_metric_collection = create_metrics(
            invalid_instance_id=invalid_instance_id,
            unlabeled_instance_id=unlabeled_instance_id,
            detection_metric_matching_method=detection_metric_matching_method,
            segmentation_metric_matching_method=segmentation_metric_matching_method,
            count_fp_if_matched_with_fn=count_fp_if_matched_with_fn,
            prefix="large_trees_only_",
        )

    prediction_paths = sorted(path for path in merged_point_cloud_folder.iterdir() if path.is_file())
    if len(prediction_paths) == 0:
        raise ValueError(f"No merged point clouds found in {merged_point_cloud_folder}.")

    for prediction_path in prediction_paths:
        xyz, target, prediction = _read_prediction(prediction_path)

        large_tree_instance_ids = None
        if compute_large_tree_metrics:
            large_tree_instance_ids = select_target_instance_ids_by_size(
                xyz,
                target,
                invalid_instance_id=invalid_instance_id,
                unlabeled_instance_id=unlabeled_instance_id,
                min_tree_height=min_tree_height,
                min_tree_width=min_tree_width,
            )

        if metrics_voxel_size is not None:
            prediction, target = downsample_metric_inputs(
                xyz,
                prediction,
                target,
                metrics_voxel_size=metrics_voxel_size,
            )
        metric_collection.update(torch.from_numpy(prediction), torch.from_numpy(target), reduce=True)

        if compute_large_tree_metrics:
            large_tree_target = filter_target_instances(
                target,
                large_tree_instance_ids,
                invalid_instance_id=invalid_instance_id,
                unlabeled_instance_id=unlabeled_instance_id,
            )
            large_tree_metric_collection.update(
                torch.from_numpy(prediction),
                torch.from_numpy(large_tree_target),
                reduce=True,
            )

    metrics = {
        metric_name: float(metric_value.item()) for metric_name, metric_value in metric_collection.compute().items()
    }
    if compute_large_tree_metrics:
        metrics.update(
            {
                metric_name: float(metric_value.item())
                for metric_name, metric_value in large_tree_metric_collection.compute().items()
            }
        )
    return metrics


def create_metrics(
    *,
    invalid_instance_id: int,
    unlabeled_instance_id: Optional[int],
    detection_metric_matching_method: str,
    segmentation_metric_matching_method: str,
    count_fp_if_matched_with_fn: bool = False,
    prefix: str = "",
) -> MetricCollection:
    """
    Create the instance-segmentation metrics used during block-merging evaluation.

    Args:
        invalid_instance_id: Instance ID used for invalid or missing predictions.
        unlabeled_instance_id: Optional target instance ID that should be ignored during evaluation.
        detection_metric_matching_method: Matching strategy used for instance detection metrics.
        segmentation_metric_matching_method: Matching strategy used for instance segmentation metrics.
        count_fp_if_matched_with_fn: Whether false positives matched to false negatives should still be counted as
            false positives in the detection metrics.
        prefix: Optional prefix added to every metric name in the returned collection.

    Returns:
        Metric collection containing all initialized evaluation metrics.
    """

    return MetricCollection(
        {
            "instance_detection_f1_score": InstanceDetectionF1Score(
                invalid_instance_id=invalid_instance_id,
                unlabeled_instance_id=unlabeled_instance_id,
                matching_method=detection_metric_matching_method,
                count_fp_if_matched_with_fn=count_fp_if_matched_with_fn,
                average="global",
            ),
            "instance_detection_precision": InstanceDetectionPrecision(
                invalid_instance_id=invalid_instance_id,
                unlabeled_instance_id=unlabeled_instance_id,
                matching_method=detection_metric_matching_method,
                count_fp_if_matched_with_fn=count_fp_if_matched_with_fn,
                average="global",
            ),
            "instance_detection_recall": InstanceDetectionRecall(
                invalid_instance_id=invalid_instance_id,
                unlabeled_instance_id=unlabeled_instance_id,
                matching_method=detection_metric_matching_method,
                count_fp_if_matched_with_fn=count_fp_if_matched_with_fn,
                average="global",
            ),
            "instance_segmentation_m_iou": InstanceSegmentationMeanIoU(
                invalid_instance_id=invalid_instance_id,
                unlabeled_instance_id=unlabeled_instance_id,
                matching_method=segmentation_metric_matching_method,
                average="global",
            ),
            "instance_segmentation_m_precision": InstanceSegmentationMeanPrecision(
                invalid_instance_id=invalid_instance_id,
                unlabeled_instance_id=unlabeled_instance_id,
                matching_method=segmentation_metric_matching_method,
                average="global",
            ),
            "instance_segmentation_m_recall": InstanceSegmentationMeanRecall(
                invalid_instance_id=invalid_instance_id,
                unlabeled_instance_id=unlabeled_instance_id,
                matching_method=segmentation_metric_matching_method,
                average="global",
            ),
        },
        prefix=prefix,
        compute_groups=[
            ["instance_detection_f1_score", "instance_detection_precision", "instance_detection_recall"],
            ["instance_segmentation_m_iou", "instance_segmentation_m_precision", "instance_segmentation_m_recall"],
        ],
    )
