"""Helpers for analyzing TreeMix outputs across tiled point-cloud batches."""

from __future__ import annotations

__all__ = [
    "as_numpy",
    "build_switch_confusion_matrix",
    "collect_tree_mix_metrics",
    "configure_tree_mix_generated_columns",
    # "find_paired_swapped_tiles",
    # "find_swapped_tiles",
    "get_inserted_instance_metrics",
    "get_instance_overlap_metrics",
    "instrument_loader_generated_columns",
    "instrument_tree_mix_metadata",
    "instrument_tree_mixer_sources",
    "nearest_distances",
    "split_loader_batch",
    "summarize_tree_mix_metrics",
]

from functools import wraps
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from pointtorch import PointCloud
import pointtorch_dev.dataloading._variable_point_cloud_loader as variable_point_cloud_loader_module
from pointtorch_dev.dataloading import PanopticSegmentationLoader
from pointtorch_dev.transforms import TreeMixer
from scipy.spatial import KDTree
import torch

from pointtree_former_evaluation.utils import as_numpy


_ORIGINAL_WORKER_INIT_FN = variable_point_cloud_loader_module.worker_init_fn


def nearest_distances(points: np.ndarray, reference_points: np.ndarray) -> np.ndarray:
    """Return nearest-neighbor distances from ``points`` to ``reference_points``."""

    return KDTree(reference_points).query(points, k=1, workers=-1)[0]


def split_loader_batch(batch: dict[str, Any]) -> list[dict[str, Any]]:
    """Split a loader batch into per-tile dictionaries."""

    points = as_numpy(batch["points"])
    batch_indices = as_numpy(batch["batch_indices"]).astype(np.int64)
    point_cloud_sizes = as_numpy(batch["point_cloud_sizes"]).astype(np.int64)

    tiles: list[dict[str, Any]] = []
    for batch_idx in range(len(point_cloud_sizes)):
        batch_item_mask = batch_indices == batch_idx
        tile: dict[str, Any] = {}
        for key, value in batch.items():
            if key in {"batch_indices", "point_cloud_sizes"}:
                continue
            if key.startswith("batch_indices") or key.startswith("point_cloud_sizes"):
                continue
            if isinstance(value, list):
                tile[key] = value[batch_idx]
                continue

            value_np = as_numpy(value)
            if len(value_np) == len(points):
                tile[key] = value_np[batch_item_mask]
            elif len(value_np) == len(point_cloud_sizes):
                tile[key] = value_np[batch_idx]
            else:
                tile[key] = value_np
        tiles.append(tile)
    return tiles


def get_instance_overlap_metrics(
    tile: dict[str, Any],
    *,
    invalid_instance_id: int,
    unlabeled_instance_id: Optional[int],
    max_dist_overlap: float,
) -> list[dict[str, Any]]:
    """Compute overlap diagnostics for every inserted instance in one tile."""

    points = as_numpy(tile["points"])
    instance_ids = as_numpy(tile["instance_segmentation_target"]).astype(np.int64)
    is_swapped = as_numpy(tile["instance_is_swapped"]).astype(bool)

    inserted_instance_ids = np.unique(instance_ids[is_swapped])
    inserted_instance_ids = inserted_instance_ids[inserted_instance_ids != invalid_instance_id]
    if unlabeled_instance_id is not None:
        inserted_instance_ids = inserted_instance_ids[inserted_instance_ids != unlabeled_instance_id]

    rows: list[dict[str, Any]] = []
    for instance_id in inserted_instance_ids:
        inserted_mask = instance_ids == instance_id
        inserted_points = points[inserted_mask]
        if len(inserted_points) == 0:
            continue

        context_mask = instance_ids != instance_id
        distances = nearest_distances(inserted_points, points[context_mask])

        rows.append(
            {
                "inserted_instance_id": int(instance_id),
                "inserted_points": int(len(inserted_points)),
                "overlap_percentage": float(np.nanmean(distances < max_dist_overlap)) if len(distances) else np.nan,
                "distance_mean": float(np.nanmean(distances)) if len(distances) else np.nan,
            }
        )
    return rows


def get_inserted_instance_metrics(
    tile: dict[str, Any],
    *,
    invalid_instance_id: int,
    unlabeled_instance_id: Optional[int],
    max_dist_overlap: float,
    source_dataset_ids_by_index: Optional[list[str]] = None,
) -> list[dict[str, Any]]:
    """Return per-inserted-tree metric rows for one tile."""

    points = as_numpy(tile["points"])
    instance_ids = as_numpy(tile["instance_segmentation_target"]).astype(np.int64)
    is_swapped = as_numpy(tile["instance_is_swapped"]).astype(bool)
    source_dataset_indices = (
        as_numpy(tile["source_dataset_index"]).astype(np.int64) if "source_dataset_index" in tile else None
    )

    inserted_instance_ids = np.unique(instance_ids[is_swapped])
    inserted_instance_ids = inserted_instance_ids[inserted_instance_ids != invalid_instance_id]
    if unlabeled_instance_id is not None:
        inserted_instance_ids = inserted_instance_ids[inserted_instance_ids != unlabeled_instance_id]

    target_dataset_id = tile["dataset_id"]
    rows: list[dict[str, Any]] = []
    for instance_id in inserted_instance_ids:
        inserted_mask = instance_ids == instance_id
        inserted_points = points[inserted_mask]
        if len(inserted_points) == 0:
            continue

        context_mask = instance_ids != instance_id
        distances = nearest_distances(inserted_points, points[context_mask])
        overlap_mask = distances < max_dist_overlap

        source_dataset_id = target_dataset_id
        if source_dataset_indices is not None and source_dataset_ids_by_index is not None:
            unique_source_indices = np.unique(source_dataset_indices[inserted_mask])
            valid_source_indices = unique_source_indices[unique_source_indices >= 0]
            if len(valid_source_indices) > 0:
                source_dataset_id = source_dataset_ids_by_index[int(valid_source_indices[0])]

        rows.append(
            {
                "dataset_id": target_dataset_id,
                "target_dataset_id": target_dataset_id,
                "source_dataset_id": source_dataset_id,
                "inserted_instance_id": int(instance_id),
                "inserted_points": int(len(inserted_points)),
                "overlap_points": int(np.sum(overlap_mask)) if len(distances) else 0,
                "overlap_percentage": float(np.nanmean(overlap_mask)) if len(distances) else np.nan,
                "distance_mean": float(np.nanmean(distances)) if len(distances) else np.nan,
            }
        )
    return rows


def summarize_tile_instance_metrics(instance_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-inserted-instance metrics into one per-tile row."""

    if len(instance_rows) == 0:
        return {
            "num_switched_instances": 0,
            "overlap_points": 0,
            "overlap_percentage": np.nan,
            "distance_mean": np.nan,
        }

    instance_df = pd.DataFrame(instance_rows)
    return {
        "num_switched_instances": int(len(instance_rows)),
        "overlap_points": int(instance_df["overlap_points"].sum()),
        "overlap_percentage": float(instance_df["overlap_percentage"].mean()),
        "distance_mean": float(instance_df["distance_mean"].mean()),
    }


def collect_tree_mix_metrics(
    data_loader: Any,
    *,
    config_name: str,
    invalid_instance_id: int,
    unlabeled_instance_id: Optional[int],
    max_dist_overlap: float,
    max_tiles: Optional[int] = None,
    sample_random: bool = False,
    random_seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Iterate over all tiles in a loader and collect TreeMix metrics."""

    if hasattr(data_loader, "set_seed"):
        data_loader.set_seed(random_seed)

    source_dataset_ids_by_index: Optional[list[str]] = None
    datasets = getattr(data_loader, "_datasets", None)
    if datasets is not None and len(datasets) > 0:
        tree_mixer = getattr(datasets[0], "tree_mixer", None)
        source_dataset_ids_by_index = getattr(tree_mixer, "_dataset_ids", None)

    per_tile_rows: list[dict[str, Any]] = []
    per_instance_rows: list[dict[str, Any]] = []
    tile_index = -1
    for batch in data_loader:
        for tile in split_loader_batch(batch):
            tile_index += 1
            if max_tiles is not None and tile_index >= max_tiles:
                return pd.DataFrame(per_tile_rows), pd.DataFrame(per_instance_rows)

            instance_rows = get_inserted_instance_metrics(
                tile,
                invalid_instance_id=invalid_instance_id,
                unlabeled_instance_id=unlabeled_instance_id,
                max_dist_overlap=max_dist_overlap,
                source_dataset_ids_by_index=source_dataset_ids_by_index,
            )
            dataset_id = str(tile.get("dataset_id", "unknown"))
            tile_metrics = summarize_tile_instance_metrics(instance_rows)
            per_tile_rows.append(
                {
                    "config": config_name,
                    "tile_index": tile_index,
                    "dataset_id": dataset_id,
                    **tile_metrics,
                }
            )
            for row in instance_rows:
                per_instance_rows.append({"config": config_name, "tile_index": tile_index, **row})

    return pd.DataFrame(per_tile_rows), pd.DataFrame(per_instance_rows)


def summarize_tree_mix_metrics(per_tile_df: pd.DataFrame, per_instance_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize average switched-instance and overlap metrics per variant."""

    average_switched_instances = (
        per_tile_df.groupby("config", dropna=False)["num_switched_instances"].mean().rename("avg_switched_instances")
    )
    average_overlap_points = (
        per_instance_df.groupby("config", dropna=False)["overlap_points"]
        .mean()
        .rename("avg_overlap_points_per_inserted_tree")
        if len(per_instance_df) > 0
        else pd.Series(dtype=float, name="avg_overlap_points_per_inserted_tree")
    )
    average_overlap_percentage = (
        per_instance_df.groupby("config", dropna=False)["overlap_percentage"]
        .mean()
        .rename("avg_overlap_percentage_per_inserted_tree")
        if len(per_instance_df) > 0
        else pd.Series(dtype=float, name="avg_overlap_percentage_per_inserted_tree")
    )
    return pd.concat(
        [average_switched_instances, average_overlap_points, average_overlap_percentage], axis=1
    ).reset_index()


def build_switch_confusion_matrix(per_instance_df: pd.DataFrame, *, config_name: str) -> pd.DataFrame:
    """Create a source-to-target scene confusion-style matrix for one variant."""

    config_df = per_instance_df[per_instance_df["config"] == config_name]
    if len(config_df) == 0:
        return pd.DataFrame()
    return pd.crosstab(config_df["target_dataset_id"], config_df["source_dataset_id"], dropna=False)


def configure_tree_mix_generated_columns(
    extra_columns: Optional[list[str]] = None,
) -> list[str]:
    """Return extra columns required for TreeMix source tracking."""

    columns = list(extra_columns or [])
    for column in ["instance_is_swapped", "source_dataset_index", "source_instance_id"]:
        if column not in columns:
            columns.append(column)
    return columns


def instrument_tree_mixer_sources() -> None:
    """Patch ``TreeMixer`` to annotate inserted points with source scene metadata."""

    if getattr(TreeMixer, "_tree_mix_source_metadata_instrumented", False):
        return

    original_load_switch_in_instances = TreeMixer._load_switch_in_instances

    def _load_switch_in_instances_with_metadata(self, switch_in_global_indices, target_dataset_idx):
        switch_in_instances = original_load_switch_in_instances(self, switch_in_global_indices, target_dataset_idx)

        dataset_contains_switch_in_instances = self._dataset_end_indices > np.expand_dims(
            switch_in_global_indices, axis=1
        )
        switch_in_dataset_indices = np.argmax(dataset_contains_switch_in_instances, axis=1)
        source_local_instance_ids = (
            switch_in_global_indices - self._dataset_start_indices[switch_in_dataset_indices]
        ) + self._start_instance_id

        tmp_instance_ids = switch_in_instances["tmp_instance_id"].to_numpy(dtype=np.int64)
        switch_in_instances["source_dataset_index"] = switch_in_dataset_indices[tmp_instance_ids].astype(np.int64)
        switch_in_instances["source_instance_id"] = source_local_instance_ids[tmp_instance_ids].astype(np.int64)
        return switch_in_instances

    TreeMixer._load_switch_in_instances = _load_switch_in_instances_with_metadata
    TreeMixer._tree_mix_source_metadata_instrumented = True


def instrument_loader_generated_columns() -> None:
    """Patch ``PanopticSegmentationLoader`` so generated TreeMix columns are retained."""

    if getattr(PanopticSegmentationLoader, "_tree_mix_generated_columns_instrumented", False):
        return

    original_create_dataset = PanopticSegmentationLoader._create_dataset

    @wraps(original_create_dataset)
    def _create_dataset(self, *args, **kwargs):
        extra_columns = configure_tree_mix_generated_columns(list(kwargs.get("extra_columns") or []))
        generated_columns = configure_tree_mix_generated_columns(list(kwargs.get("generated_extra_columns") or []))
        kwargs["extra_columns"] = extra_columns
        kwargs["generated_extra_columns"] = generated_columns
        return original_create_dataset(self, *args, **kwargs)

    PanopticSegmentationLoader._create_dataset = _create_dataset
    PanopticSegmentationLoader._tree_mix_generated_columns_instrumented = True


def instrumented_worker_init_fn(worker_id: int) -> None:  # pragma: no cover
    """Apply TreeMix instrumentation inside dataloader worker processes."""

    instrument_tree_mix_metadata()
    _ORIGINAL_WORKER_INIT_FN(worker_id)


def instrument_worker_initialization() -> None:
    """Patch dataloader worker initialization so instrumentation is applied in spawned workers."""

    if getattr(variable_point_cloud_loader_module, "_tree_mix_worker_init_instrumented", False):
        return

    variable_point_cloud_loader_module.worker_init_fn = instrumented_worker_init_fn
    variable_point_cloud_loader_module._tree_mix_worker_init_instrumented = True


def instrument_tree_mix_metadata() -> None:
    """Enable TreeMix source-scene metadata end-to-end."""

    instrument_tree_mixer_sources()
    instrument_loader_generated_columns()
    instrument_worker_initialization()


# def _tile_to_point_cloud(tile: dict[str, Any]) -> PointCloud:
#     points = as_numpy(tile["points"])
#     data = {"x": points[:, 0], "y": points[:, 1], "z": points[:, 2]}
#     optional_columns = [
#         "instance_segmentation_target",
#         "semantic_segmentation_target",
#         "instance_is_swapped",
#         "indices",
#         "is_in_center",
#         "is_in_overlap",
#         "is_in_buffer",
#     ]
#     for column in optional_columns:
#         if column in tile:
#             values = as_numpy(tile[column])
#             if values.dtype == bool:
#                 values = values.astype(np.uint8)
#             if len(values) == len(points):
#                 data[column] = values

#     return PointCloud(pd.DataFrame(data), identifier=str(tile.get("dataset_id", "debug_tile")))


# def _save_debug_tile(
#     tile: dict[str, Any],
#     output_dir: Path,
#     tile_number: int,
#     *,
#     tile_index: Optional[int] = None,
#     variant: str = "elastic",
# ) -> Path:
#     output_dir = Path(output_dir) / variant
#     output_dir.mkdir(parents=True, exist_ok=True)
#     dataset_id = str(tile.get("dataset_id", "unknown")).replace("/", "_").replace("\\", "_")
#     index_part = f"tile_{tile_index}" if tile_index is not None else f"sample_{tile_number}"
#     output_path = output_dir / f"{tile_number:03d}_{index_part}_{dataset_id}.laz"
#     _tile_to_point_cloud(tile).to(output_path)
#     return output_path


# def find_swapped_tiles(
#     data_loader: Any,
#     *,
#     invalid_instance_id: int,
#     unlabeled_instance_id: Optional[int],
#     max_dist: float,
#     max_tiles: int,
#     num_tiles: int,
#     sample_random: bool,
#     random_seed: int,
#     output_dir: str | Path,
# ) -> list[dict[str, Any]]:
#     """Find and optionally export tiles that contain swapped instances."""

#     records: list[dict[str, Any]] = []
#     if hasattr(data_loader, "set_seed") and sample_random:
#         data_loader.set_seed(random_seed)

#     inspected_tiles = 0
#     for batch in data_loader:
#         for tile in split_loader_batch(batch):
#             inspected_tiles += 1
#             if inspected_tiles > max_tiles:
#                 return records
#             if "instance_is_swapped" not in tile:
#                 continue
#             swapped = as_numpy(tile["instance_is_swapped"]).astype(bool)
#             if not swapped.any():
#                 continue
#             rows = get_instance_overlap_metrics(
#                 tile,
#                 invalid_instance_id=invalid_instance_id,
#                 unlabeled_instance_id=unlabeled_instance_id,
#                 max_dist=max_dist,
#             )
#             output_path = _save_debug_tile(tile, Path(output_dir), len(records), tile_index=inspected_tiles - 1)
#             records.append({"tile_index": inspected_tiles - 1, "tile": tile, "rows": rows, "output_path": output_path})
#             if len(records) >= num_tiles:
#                 return records
#     return records


# def find_paired_swapped_tiles(
#     plain_loader: Any,
#     elastic_loader: Any,
#     *,
#     invalid_instance_id: int,
#     unlabeled_instance_id: Optional[int],
#     max_dist: float,
#     max_tiles: int,
#     num_tiles: int,
#     sample_random: bool,
#     random_seed: int,
#     output_dir: str | Path,
# ) -> list[dict[str, Any]]:
#     """Find matching plain/elastic tiles where either variant contains swapped instances."""

#     records: list[dict[str, Any]] = []
#     if sample_random:
#         plain_loader.set_seed(random_seed)
#         elastic_loader.set_seed(random_seed)

#     inspected_tiles = 0
#     for plain_batch, elastic_batch in zip(plain_loader, elastic_loader):
#         plain_tiles = split_loader_batch(plain_batch)
#         elastic_tiles = split_loader_batch(elastic_batch)
#         for plain_tile, elastic_tile in zip(plain_tiles, elastic_tiles):
#             inspected_tiles += 1
#             if inspected_tiles > max_tiles:
#                 return records

#             plain_swapped = as_numpy(plain_tile["instance_is_swapped"]).astype(bool)
#             elastic_swapped = as_numpy(elastic_tile["instance_is_swapped"]).astype(bool)
#             if not plain_swapped.any() and not elastic_swapped.any():
#                 continue

#             tile_number = len(records)
#             plain_output_path = _save_debug_tile(
#                 plain_tile, Path(output_dir), tile_number, tile_index=inspected_tiles - 1, variant="plain"
#             )
#             elastic_output_path = _save_debug_tile(
#                 elastic_tile, Path(output_dir), tile_number, tile_index=inspected_tiles - 1, variant="elastic"
#             )
#             records.append(
#                 {
#                     "tile_index": inspected_tiles - 1,
#                     "plain_tile": plain_tile,
#                     "elastic_tile": elastic_tile,
#                     "plain_rows": inserted_instance_overlap_rows(
#                         plain_tile,
#                         invalid_instance_id=invalid_instance_id,
#                         unlabeled_instance_id=unlabeled_instance_id,
#                         max_dist=max_dist,
#                     ),
#                     "elastic_rows": inserted_instance_overlap_rows(
#                         elastic_tile,
#                         invalid_instance_id=invalid_instance_id,
#                         unlabeled_instance_id=unlabeled_instance_id,
#                         max_dist=max_dist,
#                     ),
#                     "plain_output_path": plain_output_path,
#                     "elastic_output_path": elastic_output_path,
#                 }
#             )
#             if len(records) >= num_tiles:
#                 return records
#     return records
