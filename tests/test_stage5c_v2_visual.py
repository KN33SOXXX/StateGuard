"""Synthetic desktop frames for the preregistered training-only progress rule."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO

from PIL import Image, ImageDraw
import pytest

from stateguard.dagger.contracts import Observation, Progress, Scope
from stateguard.dagger.public_progress import (
    EpisodeProgress, masked_visual_progress, visual_rule_sha256_v2, visual_rule_v2,
)


def screen():
    return Image.new('RGB', (1920, 1080), '#274157')


def frame(tmp, seq, image, controls='', compression=1):
    encoded = BytesIO()
    image.save(encoded, format='PNG', compress_level=compression)
    data = encoded.getvalue()
    path = tmp / f'obs_{seq}.png'
    path.write_bytes(data)
    return Observation(seq, str(path), sha256(data).hexdigest(), controls)


def transition(before, after, tracker=None, teacher=True):
    tracker = tracker if tracker is not None else EpisodeProgress(v2=True)
    return tracker.transition({'op':'press', 'key':'enter'}, before, after, Progress(),
                              Scope('test'), teacher=teacher)


@pytest.mark.parametrize('kind', ['static', 'clock', 'canvas'])
def test_empty_tree_and_valid_frame_pair_are_decidable(tmp_path, kind):
    before = screen()
    after = before.copy()
    if kind == 'clock':
        ImageDraw.Draw(after).rectangle((0, 0, 1919, 39), fill='white')
    elif kind == 'canvas':
        ImageDraw.Draw(after).rectangle((400, 200, 700, 290), fill='white')
    a = frame(tmp_path, 1, before)
    b = frame(tmp_path, 2, after, compression=8)
    result = transition(a, b)
    assert result['complete'] and not result['a11y_progress']
    assert result['progress_observed'] == (kind == 'canvas')
    assert result['progress_source'] == ('visual' if kind == 'canvas' else 'none')
    expected = (301 * 91) if kind == 'canvas' else 0
    visual = result['visual_evidence']
    assert visual['changed_pixels'] == expected
    assert visual['changed_ratio'] == expected / (1920 * 1040)
    assert visual['changed_bbox_xyxy'] == ([400, 200, 701, 291] if kind == 'canvas' else None)
    assert visual['pixels_changed'] == (kind != 'static')
    assert visual['rule_sha256'] == visual_rule_sha256_v2()
    assert result['before_ref'] == a.image_sha256 and result['after_ref'] == b.image_sha256


@pytest.mark.parametrize('pixels,intensity,expected', [(249, 15, False), (250, 14, False), (250, 15, True)])
def test_pixel_count_single_channel_intensity_and_mask_boundaries(tmp_path, pixels, intensity, expected):
    before = Image.new('RGB', (1920, 1080), (60, 80, 100))
    after = before.copy()
    draw = ImageDraw.Draw(after)
    # The second band lies exactly on the first included row.
    draw.line((0, 39, 1919, 39), fill='white')
    draw.line((20, 40, 19 + pixels, 40), fill=(60, 80 + intensity, 100))
    metrics = masked_visual_progress(frame(tmp_path, 1, before), frame(tmp_path, 2, after))
    assert metrics['changed_pixels'] == (pixels if intensity >= 15 else 0)
    assert metrics['visual_progress'] is expected


def desktop_with_cursor(location, caret_x, *, document_edit=False):
    image = screen()
    draw = ImageDraw.Draw(image)
    draw.rectangle((100, 100, 1600, 980), fill='#fbfbfc', outline='#829dad', width=2)
    draw.rectangle((103, 103, 1597, 155), fill='#c5d4df')
    for y in (230, 268, 306, 382):
        draw.text((160, y), 'Document title and existing text.', fill='#2f414a')
    if document_edit:
        draw.rectangle((400, 305, 980, 321), fill='#365f87')
    # Antialiased arrow with a white border and dark fill, in two distinct locations.
    arrow = Image.new('RGBA', (32 * 4, 44 * 4))
    points = [(2, 2), (2, 34), (10, 26), (17, 41), (23, 38), (16, 23), (29, 23)]
    scaled = [(x * 4, y * 4) for x, y in points]
    ImageDraw.Draw(arrow).polygon(scaled, fill='#202020', outline='white', width=6)
    arrow = arrow.resize((32, 44), Image.Resampling.LANCZOS)
    image.paste(arrow, location, arrow)
    draw.rectangle((caret_x, 318, caret_x + 2, 381), fill='#243051')
    return image


def test_distant_moving_pointer_and_caret_do_not_create_progress(tmp_path):
    a = frame(tmp_path, 1, desktop_with_cursor((225, 420), 430))
    b = frame(tmp_path, 2, desktop_with_cursor((1310, 780), 810))
    result = transition(a, b)
    metric = result['visual_evidence']
    assert metric['changed_pixels'] > 250
    x0, y0, x1, y1 = metric['changed_bbox_xyxy']
    assert x1 - x0 > 1000 and y1 - y0 > 400
    assert metric['nuisance_only'] and not result['progress_observed']
    c = frame(tmp_path, 3, desktop_with_cursor((1310, 780), 810, document_edit=True))
    assert transition(a, c)['progress_source'] == 'visual'


@pytest.mark.parametrize('pixel_change,source', [(False, 'a11y'), (True, 'a11y+visual')])
def test_joint_source_and_legacy_freshness(tmp_path, pixel_change, source):
    a = frame(tmp_path, 1, screen(), 'push-button\tOpen\tenabled')
    page = screen()
    if pixel_change:
        ImageDraw.Draw(page).rectangle((344, 506, 910, 600), fill='white')
    b = frame(tmp_path, 2, page, 'dialog\tSave As\tenabled')
    z = transition(a, b)
    assert z['progress_source'] == source and z['a11y_progress']
    tracker = EpisodeProgress(v2=True)
    transition(a, b, tracker, teacher=False)
    c = frame(tmp_path, 3, screen(), a.controls)
    d = frame(tmp_path, 4, page, b.controls)
    transition(b, c, tracker, teacher=False)
    assert not transition(c, d, tracker)['a11y_progress']
    legacy = transition(a, b, EpisodeProgress())
    assert legacy['progress_observed'] and 'progress_source' not in legacy


def test_integrity_order_and_missing_evidence(tmp_path):
    a = frame(tmp_path, 1, screen())
    b = frame(tmp_path, 2, screen())
    # Identical declared hashes still require both files to match the declarations.
    with pytest.raises(ValueError, match='SHA256'):
        transition(replace(a, image_sha256='0' * 64), replace(b, image_sha256='0' * 64))
    with pytest.raises(ValueError, match='ordered'):
        transition(b, a)
    with pytest.raises(ValueError, match='raw desktop'):
        transition(a, replace(b, image_kind='annotated'))
    small = frame(tmp_path, 3, Image.new('RGB', (1024, 768)))
    with pytest.raises(ValueError, match='1920x1080 PNG'):
        transition(a, small)
    mislabeled = replace(a, image=b.image, image_sha256='0' * 64)
    with pytest.raises(ValueError, match='SHA256'):
        transition(mislabeled, b)
    for absent in (None, replace(b, valid=False)):
        result = transition(a, absent)
        assert not result['complete'] and result['status'] == 'progress_unknown'
        assert result['progress_source'] == 'none' and result['visual_evidence'] is None


def test_public_rule_returns_independent_json_values():
    rule = visual_rule_v2()
    assert rule['ratio_denominator'] == 1996800
    rule['pointer']['side_pixels'] = 4
    assert visual_rule_v2()['pointer']['side_pixels'] == 48
