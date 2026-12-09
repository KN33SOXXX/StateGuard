"""Private, frame-bound visible AT-SPI rectangles in native desktop pixels."""
from pathlib import Path
import re
import xml.etree.ElementTree as ET

_PAIR = re.compile(r'\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)')


def boxes_path(image):
    image = Path(image)
    match = re.fullmatch(r'observation_(\d+)\.png', image.name)
    if not match:
        raise ValueError('Expected a numbered native observation PNG')
    return image.parent/'control_boxes'/(match.group(1)+'.json')


def frame_boxes(xml, image_sha256, sequence, size):
    """Use the native active-app/visible-node filter on the same XML used for controls."""
    width, height = size
    evidence = dict(sequence=sequence, image_sha256=image_sha256, width=width, height=height,
                    status='unavailable', boxes=[])
    if not isinstance(xml, str) or not xml.lstrip().startswith('<'):
        return evidence
    from mm_agents.structagent.utils.a11y_tree import accessibility_tree_handle as native
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return evidence
    if root.tag not in {'desktop-frame', 'desktop'}:
        return evidence
    visible_apps = native.find_active_applications(ET.ElementTree(root), native.state_ns_ubuntu)
    component = '{'+native.component_ns_ubuntu+'}'
    rectangles = set()
    for app in root:
        if app.get('name') not in visible_apps:
            continue
        for node in app.iter():
            pos = _PAIR.fullmatch(node.get(component+'screencoord',''))
            dim = _PAIR.fullmatch(node.get(component+'size',''))
            if not pos or not dim:
                continue
            x, y = map(int, pos.groups())
            w, h = map(int, dim.groups())
            if not (0 <= x < width and 0 <= y < height and w > 0 and h > 0):
                continue
            if native.judge_node(node, 'Ubuntu', check_image=True):
                rectangles.add((node.tag, x, y, min(width, x+w), min(height, y+h)))
    evidence.update(status='observed', boxes=[dict(role=role,bbox=[x1,y1,x2,y2])
                    for role,x1,y1,x2,y2 in sorted(rectangles)])
    return evidence
