"""Shared YOLO label geometry for the seven front-face landmarks."""

FACE_NAMES = ("face_left", "face_upper_left", "face_upper_right", "face_right",
              "face_lower_right", "face_lower_left", "rib_junction")


def face_box(points, width, height, *, target_visible):
    """Return the clipped face bounds when the plate has visible label evidence."""
    if not target_visible or not any(item["status"] == "visible" for item in points):
        return None
    xs, ys = zip(*(item["pixel"] for item in points[:6]))
    x0, y0, x1, y1 = max(0, min(xs)), max(0, min(ys)), min(width, max(xs)), min(height, max(ys))
    if min(x1 - x0, y1 - y0) < 12:
        return None
    return [x0, y0, x1, y1]


def yolo_label(box, points, width, height):
    if box is None:
        return ""
    x0, y0, x1, y1 = box
    values = [(x0+x1)/(2*width), (y0+y1)/(2*height), (x1-x0)/width, (y1-y0)/height]
    for item in points:
        x, y = item["pixel"]
        if item["status"] == "visible":
            values.extend((x/width, y/height, 2.))
        else:
            values.extend((0., 0., 0.))
    return "0 " + " ".join(f"{value:.7f}" for value in values) + "\n"


def dataset_yaml():
    return ("train: images/train\nval: images/val\ntest: images/test\n"
            f"names: [station_front_face]\nkpt_shape: [{len(FACE_NAMES)}, 3]\n")
