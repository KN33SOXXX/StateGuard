"""Public observation evidence shared by the frozen offline metric and online guided collection."""
import hashlib
import json
import re
from functools import lru_cache
from io import BytesIO
from pathlib import Path

TIME_OR_DECOR = re.compile(r"^(?:\d{1,2}[:∶]\d{2}(?::\d{2})?|--:--|\d+%|\s*)$")
CONTENT = {"paragraph", "heading", "document-text", "table-cell", "list-item", "tree-item", "text", "entry"}
SURFACES = {"dialog", "alert", "document-frame", "document-web", "document-text", "document-presentation"}
DECOR = re.compile(r"\b(?:software updates?|can't update chrome|memory usage|download update)\b", re.I)


def semantic_rows(obs, native):
    if not obs or not obs.get("valid") or not obs.get("controls"):
        return set()
    out = set()
    for line in native.control_rows(obs["controls"]):
        parts = line.split("\t", 2)
        if len(parts) < 2:
            continue
        role, text = parts[:2]
        state = parts[2] if len(parts) == 3 else ""
        if text and not TIME_OR_DECOR.fullmatch(text) and not DECOR.search(text):
            out.add((role, text, state))
    return out


def state_evidence(op, before, after, signal, native, seen_states=()):
    p = signal["progress"]
    refs = set(p["evidence_refs"])
    if not refs <= {before["image_sha256"], after["image_sha256"]}:
        raise ValueError("Checkpoint cites unrelated observation")
    supported = bool(refs) and p["target"] == signal["scope"]["node_id"]
    explicit = supported and p["status"] == "progress_observed"
    a, b = semantic_rows(before, native), semantic_rows(after, native)
    old = {(r, t) for r, t, _ in a}
    new = {(r, t) for r, t, _ in b}
    op_name = op["op"]
    # Require an oriented change in a named document/view, a named control state
    # or task-facing content. Browser chrome, clocks, and generic redraws are insufficient.
    target_state = bool(
        {
            (r, t, st)
            for r, t, st in b - a
            if (r, t) in old
            and r in {"check-box", "radio-button", "table-cell", "page-tab", "list-item", "tree-item"}
            and set(st.split(",")) & {"selected", "checked"}
        }
    )
    surface = any(r in SURFACES for r, t in old ^ new)
    typed = (
        op_name == "write"
        and bool(op.get("text", "").strip())
        and any(
            role in CONTENT and op["text"].strip().casefold() in text.casefold() for role, text in new - old
        )
    )
    content_change = bool(a and b and (target_state or surface or typed))
    old_content = {pair for pair in old if pair[0] in CONTENT}
    new_content = {pair for pair in new if pair[0] in CONTENT}
    scrolling = op_name == "scroll" and (
        explicit or bool(a and b and new_content - old_content and old_content - new_content)
    )
    fresh = frozenset(b) not in seen_states
    return (
        explicit or fresh and (content_change or scrolling),
        op_name == "wait" and supported and p["reasonable_wait"],
        scrolling and (explicit or fresh),
    )


_WIDTH, _HEIGHT = 1920, 1080
_TOP = 40
_INTENSITY = 15
_MIN_PIXELS = 250
_POINTER = 48
_CARET_WIDTH, _CARET_MIN_HEIGHT, _CARET_MAX_HEIGHT = 3, 6, 96


def visual_rule_v2():
    """Return the fixed, machine-readable training rule; no task data is used."""
    return {
        "version": "stage5c-v2",
        "frame": {"kind": "raw_desktop", "format": "PNG", "size": [_WIDTH, _HEIGHT],
                  "sha256": "encoded_bytes", "sequence": "strictly_increasing"},
        "top_rows_excluded": _TOP,
        "min_max_abs_rgb_channel_difference": _INTENSITY,
        "min_changed_pixels": _MIN_PIXELS,
        "ratio_denominator": _WIDTH * (_HEIGHT - _TOP),
        "caret": {"max_components": 2, "connectivity": 8, "max_width": _CARET_WIDTH,
                  "height_range": [_CARET_MIN_HEIGHT, _CARET_MAX_HEIGHT],
                  "order": "descending_pixels_then_top_then_left_then_lexicographic_yx"},
        "pointer": {"max_squares": 2, "side_pixels": _POINTER},
        "visual": "count_at_least_min_and_not_covered_after_caret_removal",
        "joint": "legacy_a11y_or_visual",
    }


@lru_cache(maxsize=1)
def visual_rule_sha256_v2():
    encoded = json.dumps(visual_rule_v2(), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _bound_rgb(observation):
    from PIL import Image

    if not observation.valid or observation.image_kind != "raw_desktop":
        raise ValueError("Visual progress needs a valid raw desktop observation")
    data = Path(observation.image).read_bytes()
    if hashlib.sha256(data).hexdigest() != observation.image_sha256:
        raise ValueError("Visual progress frame SHA256 mismatch")
    with Image.open(BytesIO(data)) as image:
        if image.format != "PNG" or image.size != (_WIDTH, _HEIGHT):
            raise ValueError("Visual progress requires a 1920x1080 PNG")
        return image.convert("RGB")


def _two_pointer_squares(points):
    """Test exact cover by two 48x48 pixel squares anywhere, even far apart."""
    if not points:
        return True
    ys, xs = zip(*points)
    top, bottom = min(ys), max(ys)
    left, right = min(xs), max(xs)
    if right - left < _POINTER and bottom - top < _POINTER:
        return True
    # In a two-square cover, one square can be anchored at a bounding-box
    # corner. If one square covers both horizontal extremes, both squares
    # can span the whole width; the vertical case is symmetric.
    for y0 in (top, bottom - _POINTER + 1):
        for x0 in (left, right - _POINTER + 1):
            outside = [(y, x) for y, x in points
                       if not (x0 <= x < x0 + _POINTER and y0 <= y < y0 + _POINTER)]
            if not outside:
                return True
            yy, xx = zip(*outside)
            if max(yy) - min(yy) < _POINTER and max(xx) - min(xx) < _POINTER:
                return True
    return False


def _nuisance_only(mask, count):
    """Suppress two pointer locations plus up to two isolated caret components."""
    import numpy as np

    if not count:
        return True
    if count > 2 * _POINTER**2 + 2 * _CARET_WIDTH * _CARET_MAX_HEIGHT:
        return False
    ys, xs = np.nonzero(np.asarray(mask))
    points = set(zip(ys.tolist(), xs.tolist()))
    if _two_pointer_squares(points):
        return True
    pending = points.copy()
    carets = []
    while pending:
        stack = [pending.pop()]
        component = []
        while stack:
            y, x = stack.pop()
            component.append((y, x))
            for yy in range(y - 1, y + 2):
                for xx in range(x - 1, x + 2):
                    if (yy, xx) in pending:
                        pending.remove((yy, xx))
                        stack.append((yy, xx))
        yy, xx = zip(*component)
        height = max(yy) - min(yy) + 1
        if max(xx) - min(xx) < _CARET_WIDTH and _CARET_MIN_HEIGHT <= height <= _CARET_MAX_HEIGHT:
            carets.append((-len(component), min(yy), min(xx), sorted(component)))
    for _, _, _, component in sorted(carets)[:2]:
        points.difference_update(component)
    return _two_pointer_squares(points)


def masked_visual_progress(before, after):
    """Measure significant visible change from the exact signed pair of frames."""
    from PIL import ImageChops

    if after.sequence <= before.sequence:
        raise ValueError("Visual progress requires an ordered observation pair")
    with _bound_rgb(before) as first, _bound_rgb(after) as last:
        diff = ImageChops.difference(first, last)
    pixels_changed = diff.getbbox() is not None
    r, g, b = diff.crop((0, _TOP, _WIDTH, _HEIGHT)).split()
    maximum = ImageChops.lighter(r, ImageChops.lighter(g, b))
    mask = maximum.point([0] * _INTENSITY + [255] * (256 - _INTENSITY))
    count = mask.histogram()[255]
    bbox = mask.getbbox()
    if bbox is not None:
        x0, y0, x1, y1 = bbox
        bbox = [x0, y0 + _TOP, x1, y1 + _TOP]
    nuisance = _nuisance_only(mask, count)
    return {
        "rule_sha256": visual_rule_sha256_v2(),
        "pixels_changed": pixels_changed,
        "changed_pixels": count,
        "changed_ratio": count / (_WIDTH * (_HEIGHT - _TOP)),
        "changed_bbox_xyxy": bbox,
        "nuisance_only": nuisance,
        "visual_progress": count >= _MIN_PIXELS and not nuisance,
    }


class EpisodeProgress:
    """Track already seen public states across both student and teacher actions."""

    def __init__(self, *, v2=False):
        self.seen = set()
        self.v2 = v2

    def transition(self, operation, before, after, checkpoint, scope, *, teacher):
        from dataclasses import asdict
        from . import frozen_detector

        old = dict(valid=before.valid, controls=before.controls, image_sha256=before.image_sha256)
        evidence = dict(before_ref=before.image_sha256, after_ref=None if after is None else after.image_sha256,
                        before_sequence=before.sequence, after_sequence=None if after is None else after.sequence,
                        status='progress_unknown', complete=False, progress_observed=False,
                        pixels_changed=None, semantic_controls_changed=None, fresh_semantic_state=None)
        if self.v2:
            evidence.update(progress_source='none', a11y_progress=False, visual_progress=False,
                            visual_evidence=None)
        if after is None:
            return evidence
        new = dict(valid=after.valid, controls=after.controls, image_sha256=after.image_sha256)
        a = frozenset(semantic_rows(old, frozen_detector))
        b = frozenset(semantic_rows(new, frozen_detector))
        self.seen.add(a)
        if teacher:
            signal = dict(scope=asdict(scope), progress=asdict(checkpoint))
            changed, _, _ = state_evidence(operation, old, new, signal, frozen_detector, self.seen)
            complete = bool(before.valid and after.valid and (before.controls or '').strip() and (after.controls or '').strip())
            if self.v2:
                if before.valid and after.valid:
                    visual = masked_visual_progress(before, after)
                    a11y = bool(complete and changed)
                    pixel_progress = visual['visual_progress']
                    sources = [name for name, found in [('a11y', a11y), ('visual', pixel_progress)] if found]
                    evidence.update(complete=True, progress_observed=bool(sources),
                                    progress_source='+'.join(sources) or 'none', a11y_progress=a11y,
                                    visual_progress=pixel_progress, visual_evidence=visual,
                                    pixels_changed=visual['pixels_changed'],
                                    semantic_controls_changed=a != b if complete else None,
                                    fresh_semantic_state=b not in self.seen if complete else None,
                                    status='progress_observed' if sources else 'no_verified_progress')
                self.seen.add(b)
                return evidence
            pixels_changed = False
            if before.image_sha256 != after.image_sha256:
                from PIL import Image, ImageChops
                with Image.open(before.image) as first, Image.open(after.image) as last:
                    if first.size != last.size:
                        raise ValueError('Progress images use different coordinate spaces')
                    pixels_changed = ImageChops.difference(first.convert('RGB'), last.convert('RGB')).getbbox() is not None
            evidence.update(complete=complete, progress_observed=bool(changed and complete),
                            pixels_changed=pixels_changed, semantic_controls_changed=a != b if complete else None,
                            fresh_semantic_state=b not in self.seen if complete else None)
            if complete:
                evidence['status'] = 'progress_observed' if changed else 'no_verified_progress'
        self.seen.add(b)
        return evidence
