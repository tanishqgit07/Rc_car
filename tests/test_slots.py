import numpy as np
import synth
from slots import EMPTY, OCCUPIED, detect_slots, find_yellow_crosses


def test_empty_slot_detected():
    s = detect_slots(synth.add_bay(synth.floor(), 320, 240))
    assert len(s) == 1 and s[0].status == EMPTY and s[0].tape_sides >= 2


def test_blank_floor_has_no_slots():
    assert detect_slots(synth.floor()) == []


def test_yellow_without_tape_rejected():
    img = synth.add_bay(synth.floor(), 320, 240, tape_sides=())
    assert detect_slots(img) == []


def test_filled_yellow_blob_is_not_a_cross():
    import cv2
    img = synth.floor()
    cv2.rectangle(img, (300, 220), (340, 260), synth.YELLOW, -1)
    assert find_yellow_crosses(img) == []


def test_object_in_bay_marks_occupied():
    s = detect_slots(synth.add_bay(synth.floor(), 320, 240, obstacle=True))
    assert len(s) == 1 and s[0].status == OCCUPIED


def test_two_slots_one_occupied():
    img = synth.add_bay(synth.floor(), 140, 240)
    synth.add_bay(img, 480, 240, obstacle=True)
    s = sorted(detect_slots(img), key=lambda d: d.center[0])
    assert [d.status for d in s] == [EMPTY, OCCUPIED]


def test_cross_fully_hidden_not_offered():
    s = detect_slots(synth.add_bay(synth.floor(), 320, 240, cross=False))
    assert all(d.status != EMPTY for d in s)


def test_yolo_box_raises_conf():
    img = synth.add_bay(synth.floor(), 320, 240)
    s = detect_slots(img, [[290, 210, 350, 270, 0.97]])
    assert s[0].conf >= 0.97 and s[0].from_yolo


def test_noise_robust():
    img = synth.add_bay(synth.floor(), 320, 240)
    noisy = np.clip(img.astype(int) + np.random.RandomState(0).randint(-12, 12, img.shape), 0, 255).astype(np.uint8)
    assert len(detect_slots(noisy)) == 1
