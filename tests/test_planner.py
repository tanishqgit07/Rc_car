import math, config
from planner import Plan, execute_plan, plan_path, simulate


def test_straight_ahead():
    p = plan_path(60, 0)
    assert p.feasible and [s.kind for s in p.segments] == ["straight"] and p.first_steer_direction() == "STRAIGHT"


def test_slot_on_right_first_steer_right_then_left():
    p = plan_path(90, 25)
    arcs = [s for s in p.segments if s.kind == "arc"]
    assert p.feasible and arcs[0].steer > 0 and arcs[1].steer < 0 and p.first_steer_direction() == "RIGHT"


def test_slot_on_left_first_steer_left():
    p = plan_path(90, -25)
    assert p.feasible and p.first_steer_direction() == "LEFT"


def test_end_pose_matches_target_for_grid():
    for x in range(50, 121, 10):
        for y in range(-40, 41, 5):
            p = plan_path(x, y)
            if p.feasible:
                fx, fy, th = simulate(p.segments)
                assert math.hypot(fx - (x - config.PLAN_STOP_SHORT_CM), fy - y) < 2 and abs(th) < 1


def test_too_close_uses_reverse_or_declines():
    p = plan_path(30, 30)
    assert (not p.feasible) or p.segments[0].kind == "reverse"


def test_slot_behind_infeasible():
    p = plan_path(3, 20)
    assert not p.feasible and p.reason


def test_steer_values_in_range():
    for s in plan_path(100, 30).segments:
        assert -1 <= s.steer <= 1 and s.duration_s > 0


def test_executor_sends_and_always_stops():
    sent, t = [], {"now": 0.0}
    plan = plan_path(90, 25)
    ok = execute_plan(plan, lambda *a: sent.append(a),
                      sleep=lambda d: t.__setitem__("now", t["now"] + d), clock=lambda: t["now"])
    assert ok and sent[-1] == (0.0, 0.0, "SEARCHING")
    assert max(abs(a[1]) for a in sent) <= 1.0


def test_executor_abort_stops_motors():
    sent = []
    ok = execute_plan(plan_path(90, 25), lambda *a: sent.append(a), should_abort=lambda: True,
                      sleep=lambda d: None)
    assert not ok and sent[-1] == (0.0, 0.0, "SEARCHING")
