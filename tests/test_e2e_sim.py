"""Hardware-free end-to-end: synthetic world -> scan -> choose -> plan -> execute (fake Pi)."""
import synth
from geometry import car_frame_to_pixel
from planner import execute_plan, plan_path, simulate
from scan import run_scan
from slots import EMPTY, OCCUPIED


def _frame(world, pan):
    img = synth.floor()
    for x, y, occ in world:
        px = car_frame_to_pixel(x, y, pan)
        if px and 80 < px[0] < 560 and 80 < px[1] < 400:
            synth.add_bay(img, int(px[0]), int(px[1]), size=58, obstacle=occ)
    return img


def test_scan_choose_plan_execute():
    world = [(60, -25, False), (60, 25, False)]
    st = {"pan": 90}
    res = run_scan(lambda a: st.update(pan=a), lambda: _frame(world, st["pan"]),
                   angles=[45, 90, 135], settle=0, frames_per_angle=1)
    assert [s.status for s in res.slots] == [EMPTY, EMPTY]
    for number, direction in ((1, "LEFT"), (2, "RIGHT")):
        slot = res.by_number(number)
        plan = plan_path(slot.x_cm, slot.y_cm)
        assert plan.feasible and plan.first_steer_direction() == direction
        sent, t = [], {"n": 0.0}
        assert execute_plan(plan, lambda *a: sent.append(a),
                            sleep=lambda d: t.__setitem__("n", t["n"] + d), clock=lambda: t["n"])
        assert sent[-1] == (0.0, 0.0, "SEARCHING")
        x, y, th = simulate(plan.segments)
        assert abs(y - slot.y_cm) < 2 and abs(th) < 1


def test_occupied_slot_not_free():
    world = [(60, -25, True), (60, 25, False)]
    st = {"pan": 90}
    res = run_scan(lambda a: st.update(pan=a), lambda: _frame(world, st["pan"]),
                   angles=[45, 90, 135], settle=0, frames_per_angle=1)
    assert [s.number for s in res.free()] == [2]
