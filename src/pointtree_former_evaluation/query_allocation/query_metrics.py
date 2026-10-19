"""Evaluation of instance queries."""

__all__ = ["compute_query_metrics"]

from pathlib import Path
from typing import List, Union

import numpy as np
import pandas as pd
from pointtorch import read
from pointtorch.io import PointCloudReader


def compute_query_metrics(
    tiles_folder: Union[str, Path], output_file: Union[str, Path], invalid_instance_id: int, tree_class_ids: List[int]
) -> None:
    tiles_folder = Path(tiles_folder)
    output_file = Path(output_file)

    reader = PointCloudReader()
    coverage_rates = []
    tree_voxel_rates = []
    total_num_queries = 0
    num_queries_per_tile = []

    for folder in tiles_folder.iterdir():
        if not folder.is_dir():
            continue
        for file in folder.iterdir():
            if (
                not file.suffix.removeprefix(".") in reader.supported_file_formats()
                or not file.stem.startswith("tile_")
                or file.stem.startswith("tile_full_")
            ):
                continue

            print("file", file)

            queries_path = file.parent / file.name.replace("tile_", "queries_")

            point_cloud_tile = read(
                file,
                columns=["x", "y", "z", "instance_segmentation_target", "semantic_segmentation_target", "is_query"],
            )
            query_point_cloud = read(queries_path)
            query_indices = query_point_cloud["point_idx"].to_numpy()

            is_query = np.zeros(len(point_cloud_tile), dtype=bool)
            is_query[query_indices] = True

            instance_labels = point_cloud_tile["instance_segmentation_target"].to_numpy()
            semantic_labels = point_cloud_tile["semantic_segmentation_target"].to_numpy()
            tree_instances = np.unique(instance_labels)
            valid_mask = tree_instances != invalid_instance_id
            tree_instances = tree_instances[valid_mask]

            covered_tree_instances = instance_labels[is_query]
            covered_tree_instances = np.unique(covered_tree_instances)
            covered_tree_instances = covered_tree_instances[covered_tree_instances != invalid_instance_id]

            semantic_labels_queries = semantic_labels[is_query]
            num_tree_queries = np.isin(semantic_labels_queries, tree_class_ids).sum()

            num_queries = len(query_indices)
            total_num_queries += num_queries
            num_queries_per_tile.append(num_queries)

            if len(tree_instances) > 0:
                coverage_rate = len(covered_tree_instances) / len(tree_instances)
                coverage_rates.append(coverage_rate)
                print("coverage_rate", coverage_rate)
            if num_queries > 0:
                tree_voxel_rate = num_tree_queries / num_queries

                tree_voxel_rates.append(tree_voxel_rate)

    metrics_df = pd.DataFrame(
        [
            {
                "CoverageRate": np.mean(coverage_rates),
                "TreeVoxelRatio": np.mean(tree_voxel_rates),
                "TotalNumQueries": total_num_queries,
                "AvgNumQueries": np.mean(num_queries_per_tile),
            }
        ]
    )
    output_file.parent.mkdir(exist_ok=True, parents=True)
    metrics_df.to_csv(output_file, index=False)
