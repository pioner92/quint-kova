"""Exact recursive Quint ITF JSON parsing, canonical replay encoding, and CLI output parsers."""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any

from . import I128_MAX, I128_MIN, I64_MAX, I64_MIN


class ItfEncodingError(Exception):
    """Raised when an ITF trace violates type, domain, or integer range contracts."""


def _decode_scalar(raw: Any, kind: str, strings: dict[str, int], int_width: int = 64) -> int:
    if kind == "int":
        if isinstance(raw, dict) and "#bigint" in raw:
            val = int(raw["#bigint"])
        elif isinstance(raw, int) and not isinstance(raw, bool):
            val = raw
        else:
            raise ItfEncodingError(f"expected int/#bigint in ITF, got {raw!r}")
        lo, hi = (I128_MIN, I128_MAX) if int_width == 128 else (I64_MIN, I64_MAX)
        if not (lo <= val <= hi):
            raise ItfEncodingError(f"ITF int out of i{int_width} range: {val}")
        return val
    if kind == "bool":
        if not isinstance(raw, bool):
            raise ItfEncodingError(f"expected bool in ITF, got {raw!r}")
        return 1 if raw else 0
    if kind == "str":
        if not isinstance(raw, str):
            raise ItfEncodingError(f"expected str in ITF, got {raw!r}")
        if raw not in strings:
            raise ItfEncodingError(f"unknown runtime string in ITF trace: {raw!r}")
        return strings[raw]
    raise ItfEncodingError(f"unknown scalar kind: {kind}")


def _default_tokens(schema: dict[str, Any]) -> list[int]:
    """Emit canonical zero/empty tokens for inactive Sum variant payloads."""
    sk = schema["kind"]
    if sk == "scalar":
        return [0]
    if sk in ("set", "list", "map"):
        return [0]
    if sk == "rec":
        out: list[int] = []
        for f in schema["fields"]:
            out.extend(_default_tokens(f["type"]))
        return out
    if sk == "tup":
        out = []
        for it in schema["items"]:
            out.extend(_default_tokens(it))
        return out
    if sk == "sum":
        out = [0]
        for c in schema["cases"]:
            out.extend(_default_tokens(c["type"]))
        return out
    raise ItfEncodingError(f"unsupported schema kind in default tokens: {sk}")


def encode_itf_val(raw: Any, schema: dict[str, Any], strings: dict[str, int], int_width: int = 64) -> list[int]:
    """Recursively encode any Quint ITF value to canonical flat integer tokens matching emit.py's reader."""
    sk = schema["kind"]
    if sk == "scalar":
        return [_decode_scalar(raw, schema["scalar"], strings, int_width=int_width)]
    if sk == "rec":
        if not isinstance(raw, dict):
            raise ItfEncodingError(f"expected record in ITF, got {raw!r}")
        out: list[int] = []
        for f in schema["fields"]:
            fname = f["name"]
            if fname not in raw:
                raise ItfEncodingError(f"missing record field {fname!r} in ITF")
            out.extend(encode_itf_val(raw[fname], f["type"], strings, int_width=int_width))
        return out
    if sk == "tup":
        if not (isinstance(raw, dict) and "#tup" in raw and isinstance(raw["#tup"], list)):
            raise ItfEncodingError(f"expected #tup in ITF, got {raw!r}")
        items = raw["#tup"]
        item_schemas = schema["items"]
        if len(items) != len(item_schemas):
            raise ItfEncodingError(
                f"tuple arity mismatch in ITF: expected {len(item_schemas)}, got {len(items)}"
            )
        out = []
        for item_raw, item_sc in zip(items, item_schemas):
            out.extend(encode_itf_val(item_raw, item_sc, strings, int_width=int_width))
        return out
    if sk == "sum":
        if not (isinstance(raw, dict) and "tag" in raw and "value" in raw):
            raise ItfEncodingError(f"expected sum {{tag, value}} in ITF, got {raw!r}")
        tag = raw["tag"]
        cases = schema["cases"]
        tag_idx = 0
        for idx, c in enumerate(cases, start=1):
            if c["tag"] == tag:
                tag_idx = idx
                break
        if tag_idx == 0:
            raise ItfEncodingError(f"unknown sum tag {tag!r} in ITF")
        out = [tag_idx]
        for c in cases:
            if c["tag"] == tag:
                out.extend(encode_itf_val(raw["value"], c["type"], strings, int_width=int_width))
            else:
                out.extend(_default_tokens(c["type"]))
        return out
    if sk == "set":
        if not (isinstance(raw, dict) and "#set" in raw and isinstance(raw["#set"], list)):
            raise ItfEncodingError(f"expected #set in ITF, got {raw!r}")
        elem_sc = schema["elem"]
        encoded_elems = sorted({tuple(encode_itf_val(e, elem_sc, strings, int_width=int_width)) for e in raw["#set"]})
        out = [len(encoded_elems)]
        for elem in encoded_elems:
            out.extend(elem)
        return out
    if sk == "list":
        if not isinstance(raw, list):
            raise ItfEncodingError(f"expected list in ITF, got {raw!r}")
        elem_sc = schema["elem"]
        out = [len(raw)]
        for e in raw:
            out.extend(encode_itf_val(e, elem_sc, strings, int_width=int_width))
        return out
    if sk == "map":
        if not (isinstance(raw, dict) and "#map" in raw and isinstance(raw["#map"], list)):
            raise ItfEncodingError(f"expected #map in ITF, got {raw!r}")
        key_sc = schema["key"]
        val_sc = schema["val"]
        entries: list[tuple[tuple[int, ...], list[int]]] = []
        for pair in raw["#map"]:
            if not (isinstance(pair, list) and len(pair) == 2):
                raise ItfEncodingError(f"invalid #map pair in ITF: {pair!r}")
            k_enc = tuple(encode_itf_val(pair[0], key_sc, strings, int_width=int_width))
            v_enc = encode_itf_val(pair[1], val_sc, strings, int_width=int_width)
            entries.append((k_enc, v_enc))
        entries.sort(key=lambda kv: kv[0])
        out = [len(entries)]
        for k_enc, v_enc in entries:
            out.extend(k_enc)
            out.extend(v_enc)
        return out
    raise ItfEncodingError(f"unsupported schema kind in ITF: {sk}")


def encode_itf_state(state_obj: dict[str, Any], meta: dict[str, Any]) -> list[int]:
    """Encode one ITF state into canonical flat integer tokens matching emit.py's reader."""
    strings: dict[str, int] = meta["strings"]
    state_vars: list[dict[str, Any]] = meta["state_vars"]
    int_width: int = int(meta.get("int_width", 64))
    tokens: list[int] = []
    for sv in state_vars:
        vname = sv["name"]
        if vname not in state_obj:
            raise ItfEncodingError(f"missing state variable {vname!r} in ITF state")
        tokens.extend(encode_itf_val(state_obj[vname], sv["schema"], strings, int_width=int_width))
    return tokens


def encode_itf_file(itf_path: pathlib.Path, meta: dict[str, Any]) -> tuple[str, int]:
    """Encode an entire Quint ITF trace file to flat whitespace-delimited i64 text."""
    doc = json.loads(itf_path.read_text("utf-8"))
    states = doc.get("states", [])
    if not states:
        raise ItfEncodingError(f"empty states list in ITF file {itf_path}")
    lines = [str(len(states))]
    for st in states:
        toks = encode_itf_state(st, meta)
        lines.append(" ".join(str(t) for t in toks))
    return "\n".join(lines) + "\n", len(states)


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_QUINT_OK_RE = re.compile(
    r"\[ok\]\s+No violation found\s+\(([\d.]+)(ms|s)\s+at\s+([\d.]+|Infinity)\s+traces/second\)"
)
_QUINT_TEST_OK_RE = re.compile(r"\bok\s+([A-Za-z_][A-Za-z0-9_]*)\s+passed\b")
_QUINT_TEST_FAIL_RE = re.compile(
    r"^\s*\d+\)\s+([A-Za-z_][A-Za-z0-9_]*)\s+failed\b|\b([A-Za-z_][A-Za-z0-9_]*)\s+failed\s+after\b",
    re.MULTILINE,
)


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def parse_quint_sim_output(text: str) -> dict[str, Any]:
    """Parse Quint `run` output from BOTH --backend=rust and --backend=typescript."""
    clean = strip_ansi(text)
    m = _QUINT_OK_RE.search(clean)
    engine_ms: float | None = None
    traces_per_sec: float | None = None
    if m:
        engine_ms = float(m.group(1)) * (1000.0 if m.group(2) == "s" else 1.0)
        traces_per_sec = None if m.group(3) == "Infinity" else float(m.group(3))
    violation = (
        "[violation]" in clean
        or "Invariant violated" in clean
        or "Found an issue" in clean
        or "runtime error" in clean.lower()
        or "error:" in clean.lower()
    )
    return {
        "ok": m is not None and not violation,
        "violation": violation,
        "engine_ms": engine_ms,
        "traces_per_sec": traces_per_sec,
    }


def parse_quint_test_output(text: str) -> dict[str, str]:
    """Parse Quint `test` output from BOTH --backend=rust and --backend=typescript."""
    clean = strip_ansi(text)
    verdicts: dict[str, str] = {}
    for m in _QUINT_TEST_OK_RE.finditer(clean):
        verdicts[m.group(1)] = "pass"
    for m in _QUINT_TEST_FAIL_RE.finditer(clean):
        name = m.group(1) or m.group(2)
        if name:
            verdicts.setdefault(name, "fail")
    return verdicts
