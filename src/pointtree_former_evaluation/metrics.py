"""Metric helpers for block-merging instance-segmentation evaluation."""

__all__ = ["create_metrics", "downsample_metric_inputs", "metric_columns"]


from typing import Optional

import numpy as np
from pointtorch.operations.numpy import voxel_downsampling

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
