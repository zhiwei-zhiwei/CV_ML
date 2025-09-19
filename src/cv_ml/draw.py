"""Drawing helpers for detection results."""

from __future__ import annotations

from typing import Iterable

import cv2

from .detector import Detection


def draw_detections(
    frame,
    detections: Iterable[Detection],
    *,
    box_color=(0, 255, 0),
    text_color=(0, 0, 0),
):
    """Draw boxes and labels for each detection on a copy of the frame."""
    annotated = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_scale = 0.9
    text_thickness = 2
    for detection in detections:
        x1, y1, x2, y2 = (int(round(coord)) for coord in detection.box)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)
        label = f"{detection.label} {detection.confidence:.2f}"
        (text_width, text_height), baseline = cv2.getTextSize(
            label, font, text_scale, text_thickness
        )
        above_ok = y1 - text_height - baseline > 0
        if above_ok:
            top_left = (x1, y1 - text_height - baseline)
            bottom_right = (x1 + text_width, y1)
            text_position = (x1, y1 - baseline)
        else:
            top_left = (x1, y1)
            bottom_right = (x1 + text_width, y1 + text_height + baseline)
            text_position = (x1, y1 + text_height)
        cv2.rectangle(annotated, top_left, bottom_right, box_color, -1)
        cv2.putText(
            annotated,
            label,
            text_position,
            font,
            text_scale,
            text_color,
            text_thickness,
            cv2.LINE_AA,
        )
    return annotated
