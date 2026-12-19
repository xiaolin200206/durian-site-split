"""Explicit, machine-checkable predictions about a new site's scores.

A prediction is a dict written into the lock before the site is scored, e.g.

    {"id": "P1", "kind": "below", "key": "yolo11n", "threshold": 0.3255,
     "statement": "YOLO11n scores below the midpoint of its held-out-site and random-split figures"}

Observed results are a dict {"scores": {key: value}, "classes": {class: value}}.

Kinds
-----
below            scores[key] <  threshold
above            scores[key] >  threshold
within           lo <= scores[key] <= hi           (fields: lo, hi)
spread_at_most   max - min over scores[keys] <= threshold
any_among_lowest at least one of `targets` is among the `k` lowest entries of classes
                 (targets absent from the site are ignored; no target present -> not applicable)
"""
from __future__ import annotations

from typing import Dict, List

KINDS = ("below", "above", "within", "spread_at_most", "any_among_lowest")


def validate(pred: Dict) -> Dict:
    if "id" not in pred or "kind" not in pred:
        raise ValueError(f"prediction needs 'id' and 'kind': {pred}")
    k = pred["kind"]
    if k not in KINDS:
        raise ValueError(f"unknown prediction kind {k!r}; choose from {KINDS}")
    need = {
        "below": ["key", "threshold"],
        "above": ["key", "threshold"],
        "within": ["key", "lo", "hi"],
        "spread_at_most": ["keys", "threshold"],
        "any_among_lowest": ["targets", "k"],
    }[k]
    missing = [f for f in need if f not in pred]
    if missing:
        raise ValueError(f"prediction {pred['id']} ({k}) is missing {missing}")
    if k == "within" and not pred["lo"] <= pred["hi"]:
        raise ValueError(f"prediction {pred['id']}: lo > hi")
    return pred


def evaluate(pred: Dict, observed: Dict) -> Dict:
    """Return {"id", "held": True/False/None, "value", "detail"}; None means not applicable."""
    validate(pred)
    k = pred["kind"]
    scores = observed.get("scores", {})
    if k in ("below", "above", "within"):
        if pred["key"] not in scores:
            raise KeyError(f"observed scores lack {pred['key']!r} needed by {pred['id']}")
        v = float(scores[pred["key"]])
        if k == "below":
            held = v < pred["threshold"]
            detail = f"observed {v:.4f}; criterion < {pred['threshold']}"
        elif k == "above":
            held = v > pred["threshold"]
            detail = f"observed {v:.4f}; criterion > {pred['threshold']}"
        else:
            held = pred["lo"] <= v <= pred["hi"]
            detail = f"observed {v:.4f}; criterion within [{pred['lo']}, {pred['hi']}]"
        return {"id": pred["id"], "held": bool(held), "value": v, "detail": detail}
    if k == "spread_at_most":
        missing = [x for x in pred["keys"] if x not in scores]
        if missing:
            raise KeyError(f"observed scores lack {missing} needed by {pred['id']}")
        vals = [float(scores[x]) for x in pred["keys"]]
        v = max(vals) - min(vals)
        return {"id": pred["id"], "held": bool(v <= pred["threshold"]), "value": v,
                "detail": f"spread {v:.4f}; criterion <= {pred['threshold']}"}
    # any_among_lowest
    classes = observed.get("classes", {})
    present = [t for t in pred["targets"] if t in classes]
    if not present:
        return {"id": pred["id"], "held": None, "value": None, "detail": "no target class present"}
    lowest: List[str] = [c for c, _ in sorted(classes.items(), key=lambda kv: kv[1])[: int(pred["k"])]]
    held = any(t in lowest for t in present)
    return {"id": pred["id"], "held": bool(held), "value": lowest,
            "detail": f"lowest {pred['k']}: {lowest}; targets present: {present}"}
