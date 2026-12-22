"""Names, the checks of a request that both pages share, and the open result."""
from __future__ import annotations

import re

import numpy as np
from fastapi import HTTPException

REMOVALS = "treatment-removals"
DOSES = "treatment-doses"
MAX_READOUTS = 16


def bad(msg: str):
    raise HTTPException(400, msg)


def text(body: dict, name: str, what: str, required: bool = True) -> str | None:
    v = body.get(name)
    if v is None or v == "":
        if required:
            bad(f"Choose {what}.")
        return None
    if not isinstance(v, str):
        bad(f"'{name}' must be text: {what}.")
    return v


def flag(body: dict, name: str, default: bool = False) -> bool:
    v = body.get(name, default)
    if not isinstance(v, bool):
        bad(f"'{name}' must be true or false.")
    return v


def choice(body: dict, name: str, options, default):
    v = body.get(name, default)
    if v not in options:
        bad(f"'{name}' must be one of {', '.join(map(str, options))}.")
    return v


def number(v, what: str, lo: float, hi: float) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or not lo <= v <= hi:
        bad(f"{what} must be a number between {lo:g} and {hi:g}.")
    return float(v)


def readout_keys(body: dict) -> list[str]:
    v = body.get("readouts")
    if not isinstance(v, list) or not v or not all(isinstance(k, str) and k for k in v):
        bad("Choose at least one read-out.")
    keys = list(dict.fromkeys(v))
    if len(keys) > MAX_READOUTS:
        bad(f"Choose at most {MAX_READOUTS} read-outs at a time ({len(keys)} are chosen).")
    return keys


def level_word(v) -> str | None:
    """The value of a variable as a level: text as it is, whole numbers without decimals, None when it is missing."""
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, float, np.integer, np.floating)):
        return f"{float(v):g}" if np.isfinite(float(v)) else None
    s = str(v).strip()
    return None if s in ("", "nan", "None", "NaT") else s


def natural(s: str) -> list:
    return [(0, float(t), "") if re.fullmatch(r"\d+(?:\.\d+)?", t) else (1, 0.0, t.lower()) for t in re.split(r"(\d+(?:\.\d+)?)", s) if t]


def slug(label: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^0-9A-Za-z.]+", "_", label)).strip("_") or "readout"


def get_result(p, rid: str, kind: str):
    r = p.results.get(rid)
    if r is None or r.kind != kind:
        raise HTTPException(404, f"There is no {'removal table' if kind == REMOVALS else 'dose series'} '{rid}' (it may have been deleted).")
    return r
