from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

TURBOQUANT_SCHEME = "turboquant"
UNIFORM_SCHEME = "uniform"
NVFP4_SCHEME = "nvfp4"
NVFP4_BITS = 4
NVFP4_GROUP_SIZE = 16
DEFAULT_KV_GROUP_SIZE = 64
DEFAULT_QUANTIZED_KV_START = 5000
QSA_INDEXER_KV_DTYPES = ("bf16", "fp8")


def kv_quant_scheme_from_env() -> str:
    scheme = os.environ.get("KV_QUANT_SCHEME")
    if scheme:
        return scheme.strip().lower()
    if os.environ.get("QSA_KV_CACHE_DTYPE", "").strip().lower() == NVFP4_SCHEME:
        return NVFP4_SCHEME
    return UNIFORM_SCHEME


def resolve_qsa_indexer_kv_dtype(dtype: Optional[str] = None) -> str:
    if dtype is None:
        dtype = os.environ.get("QSA_INDEXER_KV_DTYPE", "bf16")
    dtype = dtype.strip().lower()
    if dtype not in QSA_INDEXER_KV_DTYPES:
        raise ValueError(f"QSA indexer KV dtype must be bf16 or fp8, got {dtype!r}")
    return dtype


def normalize_kv_options(
    kv_bits: Optional[float],
    kv_quant_scheme: Optional[str],
    kv_group_size: Optional[int],
    quantized_kv_start: Optional[int],
) -> tuple[Optional[float], str, int, int]:
    scheme = kv_quant_scheme or UNIFORM_SCHEME
    if scheme == NVFP4_SCHEME:
        if (
            kv_bits not in (None, NVFP4_BITS)
            or kv_group_size not in (None, NVFP4_GROUP_SIZE)
            or quantized_kv_start not in (None, 0)
        ):
            raise ValueError(
                "NVFP4 KV cache requires 4 bits, group size 16 and start index 0"
            )
        return NVFP4_BITS, scheme, NVFP4_GROUP_SIZE, 0
    return (
        kv_bits,
        scheme,
        DEFAULT_KV_GROUP_SIZE if kv_group_size is None else kv_group_size,
        DEFAULT_QUANTIZED_KV_START if quantized_kv_start is None else quantized_kv_start,
    )


@dataclass(frozen=True)
class KVQuantSpec:
    scheme: str
    bits: float
    group_size: int

    @property
    def is_turboquant(self) -> bool:
        return self.scheme == TURBOQUANT_SCHEME


@dataclass(frozen=True)
class KVQuantPolicy:
    bits: float
    key: KVQuantSpec
    value: KVQuantSpec

    @property
    def is_homogeneous(self) -> bool:
        return self.key.scheme == self.value.scheme

    @property
    def is_turboquant(self) -> bool:
        return self.key.is_turboquant and self.value.is_turboquant

    @property
    def is_nvfp4(self) -> bool:
        return self.key.scheme == self.value.scheme == NVFP4_SCHEME

    @property
    def scheme(self) -> str:
        if not self.is_homogeneous:
            raise ValueError(
                "policy mixes quantization schemes; inspect key/value separately"
            )
        return self.key.scheme

    @property
    def group_size(self) -> int:
        return self.key.group_size

    @property
    def has_split_override(self) -> bool:
        return not _is_default_split(self.bits, self.key.bits, self.value.bits)

    def to_config(self) -> Dict[str, Any]:
        config: Dict[str, Any] = {
            "bits": self.bits,
            "group_size": self.group_size,
            "scheme": self.key.scheme,
        }
        if self.has_split_override:
            config["key_bits"] = self.key.bits
            config["value_bits"] = self.value.bits
        if not self.is_homogeneous:
            config["key_scheme"] = self.key.scheme
            config["value_scheme"] = self.value.scheme
        return config

    def fingerprint(self, quantized_kv_start: Any) -> str:
        key_bits = self.key.bits if self.has_split_override else None
        value_bits = self.value.bits if self.has_split_override else None
        descriptor = kv_quant_fingerprint(
            self.bits,
            self.group_size,
            self.key.scheme,
            quantized_kv_start,
            key_bits,
            value_bits,
        )
        if not self.is_homogeneous:
            descriptor += f"-ks{self.key.scheme}-vs{self.value.scheme}"
        return descriptor


def _is_default_split(bits: float, key_bits: float, value_bits: float) -> bool:
    fractional = not math.isclose(bits, round(bits), abs_tol=1e-6)
    expected_key = math.floor(bits) if fractional else bits
    expected_value = math.ceil(bits) if fractional else bits
    return math.isclose(key_bits, expected_key, abs_tol=1e-6) and math.isclose(
        value_bits, expected_value, abs_tol=1e-6
    )


def kv_quant_fingerprint(
    kv_bits: Any,
    kv_group_size: Any,
    kv_quant_scheme: Any,
    quantized_kv_start: Any,
    kv_key_bits: Any = None,
    kv_value_bits: Any = None,
    qsa_indexer_kv_dtype: str = "bf16",
) -> str:
    if kv_quant_scheme == NVFP4_SCHEME:
        kv_bits, kv_quant_scheme, kv_group_size, quantized_kv_start = (
            normalize_kv_options(
                kv_bits, kv_quant_scheme, kv_group_size, quantized_kv_start
            )
        )
    descriptor = f"kv{kv_bits}-{kv_group_size}-{kv_quant_scheme}-{quantized_kv_start}"
    if kv_key_bits is not None or kv_value_bits is not None:
        descriptor += f"-k{kv_key_bits}-v{kv_value_bits}"
    if qsa_indexer_kv_dtype != "bf16":
        descriptor += f"-qsa-indexer-{qsa_indexer_kv_dtype}"
    return descriptor


def qsa_cache_identity(
    kv_quant_scheme: str,
    qsa_indexer_kv_dtype: str,
    kv_bits=None,
    kv_group_size=None,
    quantized_kv_start=None,
    kv_key_bits=None,
    kv_value_bits=None,
) -> Optional[str]:
    if kv_quant_scheme != NVFP4_SCHEME and qsa_indexer_kv_dtype == "bf16":
        return None
    return kv_quant_fingerprint(
        kv_bits,
        kv_group_size,
        kv_quant_scheme,
        quantized_kv_start,
        kv_key_bits,
        kv_value_bits,
        qsa_indexer_kv_dtype,
    )


def apc_quant_config(
    policy: Optional[KVQuantPolicy],
    qsa_indexer_kv_dtype: str,
    *,
    qsa_kv_quant_scheme: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    config = policy.to_config() if policy is not None else {}
    if qsa_kv_quant_scheme is not None:
        config.setdefault("scheme", qsa_kv_quant_scheme)
        config["qsa_indexer_kv_dtype"] = qsa_indexer_kv_dtype
    return config or None


def kv_bits_for_model(model, kv_bits):
    language_model = getattr(model, "language_model", model)
    return (
        kv_bits if getattr(language_model, "supports_kv_quantization", True) else None
    )


def from_legacy(
    kv_bits: Optional[float],
    kv_quant_scheme: Optional[str] = None,
    kv_group_size: Optional[int] = None,
    kv_key_bits: Optional[float] = None,
    kv_value_bits: Optional[float] = None,
    kv_key_scheme: Optional[str] = None,
    kv_value_scheme: Optional[str] = None,
) -> Optional[KVQuantPolicy]:
    if kv_quant_scheme == NVFP4_SCHEME:
        bits, _, group_size, _ = normalize_kv_options(
            kv_bits, kv_quant_scheme, kv_group_size, None
        )
        if (
            kv_key_bits not in (None, bits)
            or kv_value_bits not in (None, bits)
            or kv_key_scheme not in (None, NVFP4_SCHEME)
            or kv_value_scheme not in (None, NVFP4_SCHEME)
        ):
            raise ValueError("NVFP4 KV cache requires NVFP4 for keys and values")
        spec = KVQuantSpec(NVFP4_SCHEME, bits, group_size)
        return KVQuantPolicy(bits=bits, key=spec, value=spec)

    if kv_bits is None:
        return None

    from .turboquant import resolve_kv_bits, turboquant_enabled

    if turboquant_enabled(kv_bits, kv_quant_scheme):
        bits, default_key_bits, default_value_bits = resolve_kv_bits(
            kv_bits, kv_key_bits, kv_value_bits
        )
        scheme = TURBOQUANT_SCHEME
    else:
        bits = float(kv_bits)
        default_key_bits = float(kv_key_bits) if kv_key_bits is not None else bits
        default_value_bits = float(kv_value_bits) if kv_value_bits is not None else bits
        scheme = UNIFORM_SCHEME

    group_size = DEFAULT_KV_GROUP_SIZE if kv_group_size is None else int(kv_group_size)
    key_scheme = _validate_scheme(kv_key_scheme, scheme)
    value_scheme = _validate_scheme(kv_value_scheme, scheme)

    key_bits = _bits_for_scheme(key_scheme, scheme, default_key_bits, kv_key_bits, bits)
    value_bits = _bits_for_scheme(
        value_scheme, scheme, default_value_bits, kv_value_bits, bits
    )

    return KVQuantPolicy(
        bits=bits,
        key=KVQuantSpec(scheme=key_scheme, bits=key_bits, group_size=group_size),
        value=KVQuantSpec(scheme=value_scheme, bits=value_bits, group_size=group_size),
    )


def _validate_scheme(scheme: Optional[str], fallback: str) -> str:
    if scheme is None:
        return fallback
    if scheme not in (UNIFORM_SCHEME, TURBOQUANT_SCHEME):
        raise ValueError(
            f"unknown KV quantization scheme {scheme!r}; "
            f"expected {UNIFORM_SCHEME!r} or {TURBOQUANT_SCHEME!r}"
        )
    return scheme


def _bits_for_scheme(
    scheme: str,
    base_scheme: str,
    default_bits: float,
    explicit_bits: Optional[float],
    nominal_bits: float,
) -> float:
    if explicit_bits is not None:
        bits = float(explicit_bits)
    elif scheme == base_scheme:
        bits = default_bits
    else:
        bits = float(nominal_bits)
    if scheme == UNIFORM_SCHEME and not float(bits).is_integer():
        raise ValueError(f"uniform KV quantization requires integer bits, got {bits}")
    return bits


def from_config(config: Optional[Dict[str, Any]]) -> Optional[KVQuantPolicy]:
    if not config:
        return None
    return from_legacy(
        config.get("bits"),
        config.get("scheme"),
        config.get("group_size"),
        config.get("key_bits"),
        config.get("value_bits"),
        config.get("key_scheme"),
        config.get("value_scheme"),
    )
