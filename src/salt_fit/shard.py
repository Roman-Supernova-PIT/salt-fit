"""Which input files a shard fits, and the name of a shard's output part."""

from __future__ import annotations

from collections.abc import Sequence

# AWS Batch's limit on the children of an array job.
MAX_SHARDS = 10_000


def check_shard(shard_index: int, n_shards: int) -> None:
    """A shard index must lie in [0, n_shards); a mismatch with the planner fails loudly."""
    if not 1 <= n_shards <= MAX_SHARDS:
        raise ValueError(f"n_shards={n_shards} must be between 1 and {MAX_SHARDS}")
    if not 0 <= shard_index < n_shards:
        raise ValueError(f"shard_index={shard_index} must be in [0, {n_shards})")


def files_of_shard(paths: Sequence[str], shard_index: int, n_shards: int) -> list[str]:
    """Every n_shards-th file, starting at shard_index, of the inputs in a fixed (sorted) order.

    Sorting makes the split the same whatever order the files were listed in, so a repeated run
    gives each shard the same objects.
    """
    check_shard(shard_index, n_shards)
    if len(set(paths)) != len(paths):
        raise ValueError("an input file is listed more than once")
    return sorted(paths)[shard_index::n_shards]


def part_name(shard_index: int, n_shards: int) -> str:
    """The output part of one shard: part-NNNNN-of-MMMMM.parquet (as martini names its parts)."""
    check_shard(shard_index, n_shards)
    return f"part-{shard_index:05d}-of-{n_shards:05d}.parquet"
