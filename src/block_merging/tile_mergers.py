"""Helpers for constructing tile-merger implementations from config dictionaries."""

from __future__ import annotations

__all__ = ["create_tile_merger"]

from typing import Any

from pointtorch_dev.models.tile_mergers import (
    DefaultTileMerger,
    ForAiNetOverlapBasedTileMerger,
    GroundTruthBasedTileMerger,
    OverlapBasedTileMerger,
)


def create_tile_merger(
    *,
    config: dict[str, Any],
    invalid_instance_id: int,
) -> DefaultTileMerger | OverlapBasedTileMerger | ForAiNetOverlapBasedTileMerger | GroundTruthBasedTileMerger:
    """
    Create a tile merger instance from a serialized configuration dictionary.

    Args:
        config: Tile-merger configuration dictionary. The optional :code:`"type"` key selects the implementation and
            the optional :code:`"kwargs"` key contains keyword arguments passed to the selected merger class.
        invalid_instance_id: Instance ID used for invalid or missing predictions. This is forwarded to merger types
            that need it explicitly.

    Returns:
        Instantiated tile merger matching the requested configuration.
    """

    config_kwargs = dict(config.get("kwargs", {}))
    merger_type = config.get("type", "pointtorch")

    if merger_type == "pointtorch":
        merger = OverlapBasedTileMerger(**config_kwargs)
    elif merger_type == "default":
        merger = DefaultTileMerger()
    elif merger_type == "ground_truth":
        merger = GroundTruthBasedTileMerger(invalid_instance_id=invalid_instance_id, **config_kwargs)
    else:
        merger = ForAiNetOverlapBasedTileMerger(**config_kwargs)

    return merger
