"""Runtime format constants for BitLimit compressed weights."""
from __future__ import annotations

QUANT_METHOD_NAME = "bitlimit"

# Sentinel tile mode ID for all-zero skipped tiles
ZERO_MODE_ID = 255

# Packed u32 words per warp lane (32 lanes/tile) for mode IDs 0..15
ID_TO_U32_WORDS: tuple[int, ...] = (
    12, 16, 20, 24, 28, 32, 36, 40, 44,
    48, 56, 64, 80, 8, 72, 96,
)

# Packed FP16 lookup table slab size (elements per bank)
LEGACY_LUT_ELEM = 6144
TOTAL_LUT_ELEM = 6656
