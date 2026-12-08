import synth, config
from geometry import car_frame_to_pixel, pixel_to_car_frame
from scan import MappedSlot, merge_slots, number_slots, run_scan
from slots import EMPTY, OCCUPIED, detect_slots


def test_roundtrip_projection():
    for pan in (0, 45, 90, 135, 180):
        px = car_frame_to_pixel(50, 10 * (pan - 90) / 90, pan)
        if px and 24 < px[0] < 616 and 24 < px[1] < 456:
            x, y = pixel_to_car_frame(px[0], px[1], pan)
            assert abs(x - 50) < 1.5 and abs(y - 10 * (pan - 90) / 90) < 1.5


def test_lower_in_image_is_closer():
    far = pixel_to_car_frame(320, 150, 90)
    near = pixel_to_car_frame(320, 400, 90)
    assert near[0] < far[0]


def test_above_horizon_rejected():
    assert pixel_to_car_frame(320, 0, 90) is None


def test_pan_left_gives_negative_y():
    assert pixel_to_car_frame(320, 300, 0)[1] < 0
    assert pixel_to_car_frame(320, 300, 180)[1] > 0


def test_merge_duplicates_and_occupied_wins():
    a = MappedSlot(50, 10, EMPTY, 0.9, 90, ())
    b = MappedSlot(53, 12, OCCUPIED, 0.7, 135, ())
    out = merge_slots([a, b])
    assert len(out) == 1 and out[0].status == OCCUPIED


def test_numbering_left_to_right():
    s = number_slots([MappedSlot(50, 30, EMPTY, .9, 90, ()), MappedSlot(50, -30, EMPTY, .9, 90, ())])
    assert [(m.number, m.y_cm < 0) for m in s] == [(1, True), (2, False)]


def _frame_for(slots_xy, pan):
    img = synth.floor()
    for (x, y, obstacle) in slots_xy:
        px = car_frame_to_pixel(x, y, pan)
        if px and 80 < px[0] < 560 and 80 < px[1] < 400:
            synth.add_bay(img, int(px[0]), int(px[1]), size=58, obstacle=obstacle)
    return img


def test_full_scan_finds_and_numbers_slots_and_restores_pan():
    world = [(55, -25, False), (60, 25, True)]
    state = {"pan": 90, "log": []}
    pan = lambda a: (state.update(pan=a), state["log"].append(a))
    grab = lambda: _frame_for(world, state["pan"])
    res = run_scan(pan, grab, angles=[45, 90, 135], settle=0, frames_per_angle=1)
    assert state["log"][-1] == 90
    assert [s.status for s in res.slots] == [EMPTY, OCCUPIED]
    assert abs(res.slots[0].y_cm + 25) < 6


def test_scan_survives_camera_failure():
    state = {"n": 0}
    def grab():
        state["n"] += 1
        return None if state["n"] % 2 else _frame_for([(55, 0, False)], 90)
    res = run_scan(lambda a: None, grab, angles=[90, 90], settle=0, frames_per_angle=1)
    assert len(res.slots) <= 1  # no crash, no phantom slots
