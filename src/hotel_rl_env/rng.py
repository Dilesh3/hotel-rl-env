"""Keyed, reproducible random streams."""

import zlib

import numpy as np


def stable_hash(key: object) -> int:
    """CRC32 of repr(key); unlike hash() it is stable across processes."""
    return zlib.crc32(repr(key).encode())


def stream(seed: int, *keys: object) -> np.random.Generator:
    """Independent generator for (seed, *keys); same inputs always give the same stream."""
    return np.random.default_rng(np.random.SeedSequence([seed, *map(stable_hash, keys)]))
