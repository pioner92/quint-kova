"""Unified fail-closed Quint -> Kova native simulation and verification backend.

This package compiles a strictly verified bounded subset of typed Quint 0.35
models into native Kova binaries while keeping official Quint as the canonical
parser, typechecker, flattener, and shadow-mode oracle.
"""

__version__ = "0.5.0"
LOWERING_VERSION = "0.5.0"
SEMANTICS_VERSION = "quint-kova-sem-v4"
CACHE_SCHEMA_VERSION = "quint-kova-cache-v2"
EVIDENCE_SCHEMA_VERSION = "quint-kova-evidence-v2"

DEFAULT_SET_CAP = 128
DEFAULT_LIST_CAP = 64
DEFAULT_MAP_CAP = 64
DEFAULT_NESTED_MAP_CAP = 32
DEFAULT_INNER_SET_CAP = 32
DEFAULT_INNER_LIST_CAP = 32
DEFAULT_MAX_CONTAINER_BYTES = 24576
DEFAULT_MAX_PLANS = 256
DEFAULT_MAX_DEADLOCK_RETRIES = 10000

I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1
I128_MIN = -(1 << 127)
I128_MAX = (1 << 127) - 1
