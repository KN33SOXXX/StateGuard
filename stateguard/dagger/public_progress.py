"""Public observation evidence shared by the frozen offline metric and online guided collection."""
import re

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


class EpisodeProgress:
    """Track already seen public states across both student and teacher actions."""

    def __init__(self):
        self.seen = set()

    def transition(self, operation, before, after, checkpoint, scope, *, teacher):
        from dataclasses import asdict
        from . import frozen_detector

        old = dict(valid=before.valid, controls=before.controls, image_sha256=before.image_sha256)
        evidence = dict(before_ref=before.image_sha256, after_ref=None if after is None else after.image_sha256,
                        before_sequence=before.sequence, after_sequence=None if after is None else after.sequence,
                        status='progress_unknown', complete=False, progress_observed=False,
                        pixels_changed=None, semantic_controls_changed=None, fresh_semantic_state=None)
        if after is None:
            return evidence
        new = dict(valid=after.valid, controls=after.controls, image_sha256=after.image_sha256)
        a = frozenset(semantic_rows(old, frozen_detector))
        b = frozenset(semantic_rows(new, frozen_detector))
        self.seen.add(a)
        if teacher:
            signal = dict(scope=asdict(scope), progress=asdict(checkpoint))
            changed, _, _ = state_evidence(operation, old, new, signal, frozen_detector, self.seen)
            complete = bool(before.valid and after.valid and before.controls.strip() and after.controls.strip())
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
