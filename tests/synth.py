"""Synthetic frames: cardboard floor, black tape bay, yellow cross, optional object."""
import cv2, numpy as np
import config

FLOOR = (90, 140, 190)      # BGR, cardboard-ish (HSV ~ H18 S110 V190)
YELLOW = (0, 235, 245)


def floor():
    return np.full((config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), FLOOR, np.uint8)


def add_bay(img, cx, cy, size=70, cross=True, obstacle=False, tape_sides=("L", "R", "B")):
    half = size
    t = 8
    if "L" in tape_sides: cv2.rectangle(img, (cx - half, cy - half), (cx - half + t, cy + half), (20, 20, 20), -1)
    if "R" in tape_sides: cv2.rectangle(img, (cx + half - t, cy - half), (cx + half, cy + half), (20, 20, 20), -1)
    if "B" in tape_sides: cv2.rectangle(img, (cx - half, cy + half - t), (cx + half, cy + half), (20, 20, 20), -1)
    if "T" in tape_sides: cv2.rectangle(img, (cx - half, cy - half), (cx + half, cy - half + t), (20, 20, 20), -1)
    if obstacle:
        cv2.rectangle(img, (cx - 45, cy - 40), (cx + 45, cy + 40), (200, 60, 20), -1)  # blue box
    if cross:
        w = 10
        cv2.rectangle(img, (cx - 24, cy - w // 2), (cx + 24, cy + w // 2), YELLOW, -1)
        cv2.rectangle(img, (cx - w // 2, cy - 24), (cx + w // 2, cy + 24), YELLOW, -1)
    return img
