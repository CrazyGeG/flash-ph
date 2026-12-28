"""Compatibility imports for standalone filtered complexes.

The general reducer accepts precomputed cofacets. Current Rips pair
queries use the specialized CPU column reducer directly.
"""
from flash_ph._legacy.cohomology_general import (
    compute_global_ranks,
    general_cohomology_reduce,
)
from flash_ph.cpu_cohomology import reduce_columns as _general_cohomology_reduce_v2

__all__ = ["compute_global_ranks", "general_cohomology_reduce"]
