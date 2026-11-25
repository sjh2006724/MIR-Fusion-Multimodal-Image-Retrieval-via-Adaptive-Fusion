from dataclasses import dataclass
from math import ceil, floor

from constraints.grounder import suppress


@dataclass(frozen=True)
class Region:
    id: str
    image: int
    parent: int
    box: tuple[int, int, int, int]
    label: str = "Unknown"
    confidence: float | None = None


def pixels(box, width, height):
    return (
        max(0, floor(box[0] * width)), max(0, floor(box[1] * height)),
        min(width, ceil(box[2] * width)), min(height, ceil(box[3] * height)),
    )


def subwindows(box):
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    if min(width, height) < 16:
        return []
    windows = []
    for scale, anchors in ((.65, ((.5, .5), (.0, .0), (1., 1.))), (.45, ((.5, .5),))):
        w, h = round(width * scale), round(height * scale)
        for x, y in anchors:
            left, top = x1 + round(x * (width - w)), y1 + round(y * (height - h))
            windows.append((left, top, left + w, top + h))
    return windows


def propose(image, image_row, first, detections=(), region_cap=8):
    detections = suppress(detections)[:region_cap]
    roots = [(pixels(item.xyxy, *image.size), item.label, item.score) for item in detections]
    roots = [(box, label, score) for box, label, score in roots if box[2] > box[0] and box[3] > box[1]]
    if not roots:
        grid = [(.0, .0, .65, .65), (.35, .0, 1., .65), (.0, .35, .65, 1.), (.35, .35, 1., 1.)]
        roots = [(pixels(box, *image.size), "Unknown", None) for box in grid[:region_cap]]
    regions = []
    for box, label, confidence in roots:
        parent = first + len(regions)
        regions.append(Region(f"{image_row}:{len(regions)}", image_row, parent, box, label, confidence))
        for window in subwindows(box):
            regions.append(Region(f"{image_row}:{len(regions)}", image_row, parent, window, label, confidence))
    return regions
