"""Collect TreeMix metrics from a directly configured dataloader and write CSV outputs."""

from __future__ import annotations

from pathlib import Path

import fire
import numpy as np
from pointtorch_dev.config.transforms import TreeMixingConfig
from pointtorch_dev.dataloading import PanopticSegmentationLoader
from pointtorch_dev.datasets import ForInstanceV2DataModule

from pointtree_former_evaluation.tree_mixing import (
    build_switch_confusion_matrix,
    collect_tree_mix_metrics,
    instrument_tree_mix_metadata,
    summarize_tree_mix_metrics,
)


def build_data_loader(
    invalid_instance_id: int,
    unlabeled_instance_id: int | None,
    random_seed: int,
) -> PanopticSegmentationLoader:
    """Create the TreeMix dataloader used for metric collection."""

    unprocessed_dir = "H:/pointtorch/for_instance_v2/unprocessed"
    preprocessed_dir = "H:/pointtorch/for_instance_v2/preprocessed"
    dataloader_cache_dir = "H:/pointtorch-neurips/ablation_tree_mix/1_datasets/pointtorch-cache"

    # Update this setup to match the dataset and TreeMix configuration you want to analyze.
    dataset = ForInstanceV2DataModule(
        unprocessed_dir=unprocessed_dir,
        preprocessed_dir=preprocessed_dir,
        downsampling_voxel_size=0.2,
        invalid_instance_id=invalid_instance_id,
        unlabeled_instance_id=unlabeled_instance_id if unlabeled_instance_id is not None else invalid_instance_id - 1,
    )
    subset = "train"
    tree_mixing_config = TreeMixingConfig(
        max_num_replacements_per_input=None,
        max_shape_deviation_to_replaced_instance=0.15,
        randomly_rotate_replacements=True,
        reduce_overlaps_with_elastic_distortion=False,
        max_overlap=0.1,
        max_dist_overlap=0.3,
        overlap_rejection_policy="keep_replaced",
        inserted_tree_voxel_size=None,
        inserted_tree_point_aggregation="random",
        elastic_distortion_voxel_size=0.5,
        elastic_distortion_margin=1.0,
        elastic_distortion_max_offset=2.5,
        elastic_distortion_num_smoothing_iterations=2,
        elastic_distortion_max_grid_cells=2_000_000,
        replace_probability_per_instance=0.3,
        rescale_to_replaced_instance=True
    )

    # elastic distortion
    # max_num_replacements_per_input=None,
    # max_shape_deviation_to_replaced_instance=None,
    # randomly_rotate_replacements=True,
    # reduce_overlaps_with_elastic_distortion=True,
    # max_overlap=0.1,
    # max_dist_overlap=0.3,
    # overlap_rejection_policy="keep_replaced",
    # inserted_tree_voxel_size=None,
    # inserted_tree_point_aggregation="random",
    # elastic_distortion_voxel_size=0.5,
    # elastic_distortion_margin=1.0,
    # elastic_distortion_max_offset=2.5,
    # elastic_distortion_num_smoothing_iterations=2,
    # elastic_distortion_max_grid_cells=2_000_000,
    # replace_probability_per_instance=0.3,
    # rescale_to_replaced_instance=True

    # baseline
    # max_num_replacements_per_input=None,
    # max_shape_deviation_to_replaced_instance=None,
    # randomly_rotate_replacements=True,
    # reduce_overlaps_with_elastic_distortion=False,
    # max_overlap=0.1,
    # max_dist_overlap=0.3,
    # overlap_rejection_policy="keep_replaced",
    # inserted_tree_voxel_size=None,
    # inserted_tree_point_aggregation="random",
    # elastic_distortion_voxel_size=0.5,
    # elastic_distortion_margin=1.0,
    # elastic_distortion_max_offset=1.0,
    # elastic_distortion_num_smoothing_iterations=2,
    # elastic_distortion_max_grid_cells=2_000_000,
    # replace_probability_per_instance=0.3,
    # rescale_to_replaced_instance=True

    return PanopticSegmentationLoader(
        input_paths=dataset.file_paths(subset=subset, downsampled=True),
        file_ids=dataset.file_ids(subset=subset),
        task="panoptic_segmentation",
        input_tile_width=32.0,
        input_buffer_width=0.0,
        batch_size=1,
        stage="train",
        cache_dir=dataloader_cache_dir,
        extra_columns=["instance_is_swapped"],
        invalid_instance_id=invalid_instance_id,
        unlabeled_instance_id=unlabeled_instance_id,
        tree_mixing_config=tree_mixing_config,
        sampling_mode="random",
        sampling_class_weight="unweighted",
        seed=random_seed,
        id_to_class=dataset.class_map(),
        class_distribution=np.asarray(
            dataset.class_distribution(subset=subset, processing="preprocessed_downsampled"),
            dtype=np.int64,
        ),
    )


def main(
    config_name: str,
    output_dir: str,
    invalid_instance_id: int = -1,
    unlabeled_instance_id: int | None = None,
    max_dist_overlap: float = 0.3,
    max_tiles: int | None = None,
    sample_random: bool = False,
    random_seed: int = 0,
    write_confusion_matrix: bool = True,
) -> None:
    """Collect TreeMix metrics and write CSV outputs."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    instrument_tree_mix_metadata()
    data_loader = build_data_loader(
        invalid_instance_id=invalid_instance_id,
        unlabeled_instance_id=unlabeled_instance_id,
        random_seed=random_seed,
    )

    print("Created dataloader.")

    per_tile_df, per_instance_df = collect_tree_mix_metrics(
        data_loader,
        config_name=config_name,
        invalid_instance_id=invalid_instance_id,
        unlabeled_instance_id=unlabeled_instance_id,
        max_dist_overlap=max_dist_overlap,
        max_tiles=max_tiles,
        sample_random=sample_random,
        random_seed=random_seed,
    )
    summary_df = summarize_tree_mix_metrics(per_tile_df, per_instance_df)

    per_tile_df.to_csv(output_dir / "tree_mixing_metrics_per_tile.csv", index=False)
    per_instance_df.to_csv(output_dir / "tree_mixing_metrics_per_instance.csv", index=False)
    summary_df.to_csv(output_dir / "tree_mixing_metrics_summary.csv", index=False)

    if write_confusion_matrix:
        confusion_df = build_switch_confusion_matrix(per_instance_df, config_name=config_name)
        confusion_df.to_csv(output_dir / "tree_mixing_confusion_matrix.csv")


if __name__ == "__main__":
    fire.Fire(main)
