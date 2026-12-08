from datetime import datetime
import json
import os
import socket
import threading
import time

from flask import Flask, jsonify, request, send_from_directory
from gpiozero import Motor, OutputDevice, PWMOutputDevice
import pigpio


app = Flask(__name__)

# ==================================================
# MOTOR SETUP (L298N)
# ==================================================

left = Motor(forward=27, backward=17)
right = Motor(forward=23, backward=22)

ena = PWMOutputDevice(18)
enb = PWMOutputDevice(13)

ena.value = 1.0
enb.value = 1.0

# ==================================================
# SERVO SETUP
# - STEERING_SERVO (GPIO 19): 1000-2000 us safe linkage range
# - CAMERA_SERVO   (GPIO 12): 500-2500 us full 0-180 deg pan range
# ==================================================

pi = pigpio.pi()

if not pi.connected:
    raise RuntimeError("pigpio daemon is not running!")

STEERING_SERVO = 19
CAMERA_SERVO = 12


def set_servo(pin, angle):
    """Set servo angle [0, 180] (500-2500 us for camera pan, 1000-2000 us for steering)."""
    angle = max(0.0, min(180.0, float(angle)))
    if pin == CAMERA_SERVO:
        pulse = 500.0 + (angle / 180.0) * 2000.0
    else:
        pulse = 1000.0 + (angle / 180.0) * 1000.0
    pi.set_servo_pulsewidth(pin, round(pulse))


# Steering positions
STEER_LEFT = 30
STEER_CENTER = 90
STEER_RIGHT = 150
STEER_MAX_OFFSET = STEER_CENTER - STEER_LEFT

# Camera positions (full 0-180 deg sweep, left=0 -> center=90 -> right=180)
CAMERA_LEFT = 0
CAMERA_CENTER = 90
CAMERA_RIGHT = 270
CAMERA_MIN_ANGLE = 0
CAMERA_MAX_ANGLE = 270

steering_position = float(STEER_CENTER)
camera_position = float(CAMERA_CENTER)

set_servo(STEERING_SERVO, STEER_CENTER)
set_servo(CAMERA_SERVO, CAMERA_CENTER)

# ==================================================
# TOP STEPPER MOTOR SETUP (28BYJ-48 + ULN2003)
# ==================================================

STEPPER_PINS = [5, 6, 20, 21]
stepper_coils = [OutputDevice(pin) for pin in STEPPER_PINS]
STEPPER_SEQ = [
    [1, 1, 0, 0],
    [0, 1, 1, 0],
    [0, 0, 1, 1],
    [1, 0, 0, 1],
]
STEPPER_STEPS_PER_REV = 2048  # Full-step mode: 512 steps = 90 deg
STEPPER_DELAY = 0.01  # Proven 10ms full-step delay for 28BYJ-48 torque under camera load
STEPPER_SIGN = 1  # Flip to -1 if positive angles turn the opposite direction

stepper_lock = threading.Lock()
stepper_angle = 0.0
_stepper_seq_idx = 0


def _stepper_release_coils() -> None:
    for coil in stepper_coils:
        coil.off()


def step_stepper(steps: int, delay: float = STEPPER_DELAY) -> None:
    """Rotate top stepper motor by a signed number of full steps, then de-energize coils."""
    global _stepper_seq_idx

    if steps == 0:
        return

    direction = 1 if steps > 0 else -1
    count = abs(int(steps))
    with stepper_lock:
        try:
            for _ in range(count):
                _stepper_seq_idx = (_stepper_seq_idx + direction) % len(STEPPER_SEQ)
                seq = STEPPER_SEQ[_stepper_seq_idx]
                for i in range(4):
                    stepper_coils[i].value = seq[i]
                time.sleep(delay)
        finally:
            _stepper_release_coils()


def rotate_stepper_to(target_angle: float) -> float:
    """Rotate top stepper motor from current stepper_angle to target_angle (degrees)."""
    global stepper_angle

    target_angle = float(target_angle)
    delta_deg = target_angle - stepper_angle
    steps = round((delta_deg / 360.0) * STEPPER_STEPS_PER_REV) * STEPPER_SIGN
    step_stepper(steps)
    stepper_angle = target_angle
    print(f"Stepper rotated to {stepper_angle:.1f} deg ({steps} steps)")
    return stepper_angle

# ==================================================
# SAFETY & AUTONOMOUS BRIDGE
# ==================================================

UDP_PORT = 5005
lock = threading.RLock()

last_command = time.monotonic()
active = False
udp_rx_count = 0
last_udp_payload = None

last_log_lock = threading.Lock()
_last_rx_log_time = 0.0
_last_rx_logged_state = None


def stop_car():
    global active

    left.stop()
    right.stop()

    # Do not reset steering for manual button driving.
    active = False


def safety_watchdog():
    """Stop motors automatically if commands stop arriving for >0.7s."""
    while True:
        time.sleep(0.1)
        now = time.monotonic()

        with lock:
            if active and now - last_command > 0.7:
                stop_car()
                print("Safety timeout: motors stopped")


def apply_autonomous_command(
    steer: float,
    throttle: float,
    state: str,
    error_x_norm: float = 0.0,
) -> None:
    """Stop during scan/park, or set front steering angle and drive forward/reverse."""
    global last_command, active, steering_position

    steer = max(-1.0, min(1.0, float(steer)))
    throttle = max(-1.0, min(1.0, float(throttle)))

    with lock:
        last_command = time.monotonic()

        if state in ("SEARCHING", "PARKED"):
            stop_car()
            steering_position = float(STEER_CENTER)
            set_servo(STEERING_SERVO, STEER_CENTER)
            return

        angle = max(STEER_LEFT, min(STEER_RIGHT, STEER_CENTER + steer * STEER_MAX_OFFSET))
        steering_position = angle
        set_servo(STEERING_SERVO, angle)

        # Pause between pulses: stop rear wheels while holding front steering angle.
        if abs(throttle) <= 0.01:
            stop_car()
            return

        # Boost PWM while steering; snap >=0.90 to solid 1.0 digital HIGH for maximum L298N torque.
        drive_pwm = min(1.0, abs(throttle) + 0.15 * abs(steer))
        if drive_pwm >= 0.90:
            drive_pwm = 1.0
        ena.value = drive_pwm
        enb.value = drive_pwm
        if throttle < 0:
            left.backward()
            right.backward()
        else:
            left.forward()
            right.forward()
        active = True


def record_and_log_command(source_ip: str, steer: float, throttle: float, state: str, proto: str) -> None:
    """Track latest autonomous command and print throttled RX logs."""
    global udp_rx_count, last_udp_payload, _last_rx_log_time, _last_rx_logged_state

    udp_rx_count += 1
    last_udp_payload = {
        "from": source_ip,
        "proto": proto,
        "steer": steer,
        "throttle": throttle,
        "state": state,
        "servo_angle": round(steering_position, 1),
        "camera_angle": round(camera_position, 1),
    }

    now = time.monotonic()
    with last_log_lock:
        if state != _last_rx_logged_state or (now - _last_rx_log_time) >= 0.5:
            print(
                f"{proto} RX #{udp_rx_count} from {source_ip}: "
                f"state={state} steer={steer:+.2f} throttle={throttle:.2f} "
                f"steer_ang={steering_position:.1f} cam_ang={camera_position:.1f}"
            )
            _last_rx_log_time = now
            _last_rx_logged_state = state


def udp_listener():
    """Listen for JSON {'steer', 'throttle', 'state'} packets from laptop main.py."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", UDP_PORT))
    print(f"Autonomous UDP listener active on port {UDP_PORT}")

    while True:
        try:
            data, addr = sock.recvfrom(1024)
            payload = json.loads(data.decode("utf-8"))
            steer = float(payload.get("steer", 0.0))
            throttle = float(payload.get("throttle", 0.0))
            state = str(payload.get("state", "SEARCHING"))
            error_x_norm = float(payload.get("error_x_norm", 0.0))

            apply_autonomous_command(
                steer=steer,
                throttle=throttle,
                state=state,
                error_x_norm=error_x_norm,
            )
            record_and_log_command(addr[0], steer, throttle, state, "UDP")
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            print(f"Ignoring invalid UDP packet: {exc}")
        except Exception as exc:
            print(f"UDP listener error: {exc}")


def start_background_threads() -> None:
    """Start the motor safety watchdog and autonomous UDP receiver threads."""
    threading.Thread(target=safety_watchdog, daemon=True).start()
    threading.Thread(target=udp_listener, daemon=True).start()


# ==================================================
# STEERING CONTROL (MANUAL WEB UI)
# ==================================================


def set_steering(direction):
    global steering_position

    with lock:
        if direction == "left":
            steering_position = float(STEER_LEFT)
        elif direction == "right":
            steering_position = float(STEER_RIGHT)
        elif direction == "center":
            steering_position = float(STEER_CENTER)

        set_servo(STEERING_SERVO, steering_position)
        print("Steering:", direction)


# ==================================================
# CAR MOVEMENT (MANUAL WEB UI)
# ==================================================


def execute(action):
    global last_command, active

    with lock:
        last_command = time.monotonic()

        if action == "left":
            set_steering("left")
            return
        elif action == "right":
            set_steering("right")
            return
        elif action == "center":
            set_steering("center")
            return
        elif action == "forward":
            ena.value = 1.0
            enb.value = 1.0
            left.forward()
            right.forward()
        elif action == "backward":
            ena.value = 1.0
            enb.value = 1.0
            left.backward()
            right.backward()
        elif action == "stop":
            stop_car()
            return
        else:
            return

        active = True


# ==================================================
# CAMERA SERVO CONTROL
# ==================================================


def move_camera(position=None, angle=None):
    global camera_position

    with lock:
        if angle is not None:
            camera_position = max(float(CAMERA_MIN_ANGLE), min(float(CAMERA_MAX_ANGLE), float(angle)))
        elif position == "left":
            camera_position = float(CAMERA_LEFT)
        elif position == "center":
            camera_position = float(CAMERA_CENTER)
        elif position == "right":
            camera_position = float(CAMERA_RIGHT)
        else:
            return False

        set_servo(CAMERA_SERVO, camera_position)
        print(f"Camera position: {position or 'angle'} ({camera_position:.1f} deg)")
        return True


# ==================================================
# PANORAMIC PHOTO CAPTURE
# ==================================================

PANORAMA_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "panoramas",
)

os.makedirs(PANORAMA_DIR, exist_ok=True)


def capture_panorama():
    import urllib.request

    with lock:
        stop_car()

        positions = [
            ("left", CAMERA_LEFT),
            ("center", CAMERA_CENTER),
            ("right", CAMERA_RIGHT),
        ]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_images = []

        # Prefer :8081/snapshot when the MJPEG streamer owns /dev/video0; fall back to VideoCapture(0).
        camera = None
        use_http_snapshot = False
        try:
            with urllib.request.urlopen("http://127.0.0.1:8081/snapshot", timeout=1.5) as resp:
                if resp.status == 200:
                    use_http_snapshot = True
        except Exception:
            pass

        if not use_http_snapshot:
            try:
                import cv2
            except ImportError:
                return {"error": "OpenCV not installed and :8081/snapshot unavailable."}, 500
            camera = cv2.VideoCapture(0)
            if not camera.isOpened():
                return {"error": "USB webcam not detected."}, 500

        try:
            for name, angle in positions:
                set_servo(CAMERA_SERVO, angle)
                time.sleep(1.0)
                filename = f"panorama_{timestamp}_{name}.jpg"
                filepath = os.path.join(PANORAMA_DIR, filename)

                if use_http_snapshot:
                    with urllib.request.urlopen("http://127.0.0.1:8081/snapshot", timeout=2.0) as resp:
                        with open(filepath, "wb") as out_f:
                            out_f.write(resp.read())
                else:
                    for _ in range(3):
                        camera.read()
                    success, frame = camera.read()
                    if not success:
                        return {"error": "Could not capture image at " + name}, 500
                    cv2.imwrite(filepath, frame)

                saved_images.append(filename)
                print("Saved:", filename)
        finally:
            if camera is not None:
                camera.release()
            set_servo(CAMERA_SERVO, CAMERA_CENTER)

    return {
        "status": "success",
        "images": saved_images,
        "message": "Three panoramic images captured.",
    }, 200


# ==================================================
# WEB PAGE
# ==================================================

HTML = """
<!DOCTYPE html>
<html>
<head>

<title>ParkAssist RC Car</title>

<meta name="viewport"
content="width=device-width, initial-scale=1">

<style>

* {
    box-sizing: border-box;
}

body {
    background: #111827;
    color: white;
    font-family: Arial, sans-serif;
    text-align: center;
    margin: 0;
    padding: 20px;
}

h1 {
    font-size: 25px;
}

h2 {
    font-size: 19px;
    margin-top: 35px;
}

.status {
    color: #34d399;
    margin: 20px;
}

.section {
    max-width: 400px;
    margin: auto;
}

.controller {
    display: grid;
    grid-template-columns: repeat(3, 90px);
    gap: 12px;
    justify-content: center;
    margin: 25px auto;
}

button {
    min-width: 90px;
    min-height: 75px;
    border: none;
    border-radius: 14px;
    background: #374151;
    color: white;
    font-size: 16px;
    font-weight: bold;
    cursor: pointer;
    touch-action: none;
    user-select: none;
}

button:active {
    background: #059669;
}

.stop {
    background: #dc2626;
}

.empty {
    visibility: hidden;
}

.camera-controls {
    display: flex;
    justify-content: center;
    gap: 10px;
    flex-wrap: wrap;
    margin: 20px auto;
}

.camera-controls button {
    min-width: 95px;
    background: #2563eb;
}

.panorama {
    background: #7c3aed;
    width: 100%;
    max-width: 300px;
    margin: 10px auto;
    padding: 15px;
}

.info {
    color: #9ca3af;
    font-size: 13px;
    margin-top: 25px;
    line-height: 1.8;
}

</style>
</head>

<body>

<h1> PARKASSIST RC CAR </h1>

<div class="status" id="status">
READY
</div>

<div class="section">

<h2>CAR MOVEMENT</h2>

<div class="controller">

    <button class="empty"></button>

    <button data-drive="forward">
        ▲<br>FORWARD
    </button>

    <button class="empty"></button>

    <button data-steer="left">
        ◀<br>LEFT
    </button>

    <button class="stop" id="stop">
        STOP
    </button>

    <button data-steer="right">
        ▶<br>RIGHT
    </button>

    <button class="empty"></button>

    <button data-drive="backward">
        ▼<br>BACKWARD
    </button>

    <button class="empty"></button>

</div>

<button id="centerSteering">
    CENTER STEERING
</button>

<h2>CAMERA PAN CONTROL</h2>

<div class="camera-controls">

    <button data-camera="left">◀ LEFT</button>

    <button data-camera="center">CENTER</button>

    <button data-camera="right">RIGHT ▶</button>

</div>

<h2>PANORAMIC CAPTURE</h2>

<button class="panorama" id="panorama">
    CAPTURE PANORAMA
</button>

<div id="cameraStatus" class="info">
    Camera ready
</div>

</div>

<div class="info">

Hold W/S to move the car.<br>
A/D to select steering direction.<br>
Arrow keys also supported.<br>
Camera buttons rotate the webcam independently.<br>
Autonomous control active on HTTP /auto (5000) &amp; UDP (5005).

</div>

<script>

let heartbeat = null;
let currentDrive = null;

async function post(url, data = {}) {

    const response = await fetch(url, {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify(data)
    });

    const result = await response.json();

    if (!response.ok) {
        throw new Error(result.error || "Request failed");
    }

    return result;
}

function status(message) {
    document.getElementById("status").innerText = message;
}

async function steer(direction) {

    try {
        await post("/command", {action: direction});
        status("STEERING: " + direction.toUpperCase());
    } catch (error) {
        status("CONNECTION ERROR");
    }
}

async function startDrive(action) {

    clearInterval(heartbeat);

    currentDrive = action;

    try {
        await post("/command", {action: action});
        status("CAR: " + action.toUpperCase());

        heartbeat = setInterval(async () => {
            if (currentDrive) {
                try {
                    await post("/command", {action: currentDrive});
                } catch (error) {
                    stopDrive();
                }
            }
        }, 200);

    } catch (error) {
        status("CONNECTION ERROR");
    }
}

async function stopDrive() {

    clearInterval(heartbeat);

    heartbeat = null;
    currentDrive = null;

    try {
        await post("/command", {action: "stop"});
        status("MOTORS STOPPED");
    } catch (error) {
        status("CONNECTION ERROR");
    }
}


document.querySelectorAll("[data-steer]").forEach(button => {

    button.addEventListener("click", () => {
        steer(button.dataset.steer);
    });

});

document.getElementById("centerSteering").addEventListener(
    "click", () => steer("center")
);


document.querySelectorAll("[data-drive]").forEach(button => {

    button.addEventListener("pointerdown", event => {
        event.preventDefault();
        button.setPointerCapture(event.pointerId);
        startDrive(button.dataset.drive);
    });

    button.addEventListener("pointerup", stopDrive);
    button.addEventListener("pointercancel", stopDrive);
    button.addEventListener("lostpointercapture", stopDrive);

});

document.getElementById("stop").addEventListener(
    "click", stopDrive
);


const keys = {
    "ArrowUp": "forward",
    "w": "forward",
    "ArrowDown": "backward",
    "s": "backward"
};

const steeringKeys = {
    "ArrowLeft": "left",
    "a": "left",
    "ArrowRight": "right",
    "d": "right"
};

document.addEventListener("keydown", event => {

    const key = event.key.toLowerCase();

    if (keys[key] && !event.repeat) {
        event.preventDefault();
        startDrive(keys[key]);
    }

    if (steeringKeys[key] && !event.repeat) {
        event.preventDefault();
        steer(steeringKeys[key]);
    }

});

document.addEventListener("keyup", event => {

    const key = event.key.toLowerCase();

    if (keys[key]) {
        stopDrive();
    }

});

window.addEventListener("blur", stopDrive);
window.addEventListener("pagehide", stopDrive);


document.querySelectorAll("[data-camera]").forEach(button => {

    button.addEventListener("click", async () => {

        try {

            await post("/camera/pan", {
                position: button.dataset.camera
            });

            document.getElementById("cameraStatus").innerText =
                "Camera: " + button.dataset.camera.toUpperCase();

        } catch (error) {

            document.getElementById("cameraStatus").innerText =
                error.message;

        }

    });

});


document.getElementById("panorama").addEventListener(
    "click", async () => {

        const button = document.getElementById("panorama");
        const output = document.getElementById("cameraStatus");

        button.disabled = true;
        button.innerText = "CAPTURING...";

        output.innerText =
            "Moving camera and capturing three images...";

        try {

            const result = await post("/camera/panorama");

            output.innerHTML =
                "Panorama captured!<br>" +
                result.images.map(name =>
                    '<a style="color:#60a5fa" href="/panorama/' +
                    name + '" target="_blank">' +
                    name + '</a>'
                ).join("<br>");

        } catch (error) {

            output.innerText = error.message;

        }

        button.disabled = false;
        button.innerText = "CAPTURE PANORAMA";

    }
);

</script>

</body>
</html>
"""

# ==================================================
# FLASK ROUTES
# ==================================================


@app.route("/")
def home():
    return HTML


@app.route("/command", methods=["POST"])
def command():
    data = request.get_json(silent=True) or {}
    action = data.get("action")

    allowed = ["forward", "backward", "left", "right", "center", "stop"]
    if action not in allowed:
        return jsonify({"error": "Invalid command"}), 400

    execute(action)
    return jsonify({"status": "success", "action": action})


@app.route("/camera/pan", methods=["POST"])
def camera_pan_route():
    data = request.get_json(silent=True) or {}
    position = data.get("position")
    angle = data.get("angle")

    if angle is not None:
        try:
            angle_val = float(angle)
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid camera angle"}), 400
        move_camera(angle=angle_val)
        return jsonify({"status": "success", "angle": round(camera_position, 1)})

    if position not in ["left", "center", "right"]:
        return jsonify({"error": "Invalid camera position"}), 400

    move_camera(position=position)
    return jsonify({"status": "success", "position": position, "angle": round(camera_position, 1)})


@app.route("/camera/panorama", methods=["POST"])
def panorama_route():
    result, code = capture_panorama()
    return jsonify(result), code


@app.route("/panorama/<filename>")
def panorama_file(filename):
    return send_from_directory(PANORAMA_DIR, filename)


@app.route("/auto", methods=["POST"])
def auto_route():
    data = request.get_json(silent=True) or {}
    try:
        steer = float(data.get("steer", 0.0))
        throttle = float(data.get("throttle", 0.0))
        state = str(data.get("state", "SEARCHING"))
        error_x_norm = float(data.get("error_x_norm", 0.0))
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid autonomous command"}), 400

    apply_autonomous_command(
        steer=steer,
        throttle=throttle,
        state=state,
        error_x_norm=error_x_norm,
    )
    record_and_log_command(request.remote_addr or "unknown", steer, throttle, state, "HTTP")
    return jsonify({
        "status": "ok",
        "active": active,
        "servo_angle": round(steering_position, 1),
        "camera_angle": round(camera_position, 1),
    })


@app.route("/stepper", methods=["POST"])
def stepper_route():
    data = request.get_json(silent=True) or {}
    run_async = bool(data.get("async", False))

    if "steps" in data:
        try:
            steps_val = int(data["steps"])
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid steps"}), 400
        if run_async:
            threading.Thread(target=step_stepper, args=(steps_val,), daemon=True).start()
            return jsonify({"status": "started", "steps": steps_val, "stepper_angle": round(stepper_angle, 1)})
        step_stepper(steps_val)
        return jsonify({"status": "ok", "steps": steps_val, "stepper_angle": round(stepper_angle, 1)})

    if "angle" in data:
        try:
            angle_val = float(data["angle"])
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid angle"}), 400
        if run_async:
            threading.Thread(target=rotate_stepper_to, args=(angle_val,), daemon=True).start()
            return jsonify({"status": "started", "target_angle": angle_val, "stepper_angle": round(stepper_angle, 1)})
        new_angle = rotate_stepper_to(angle_val)
        return jsonify({"status": "ok", "stepper_angle": round(new_angle, 1)})

    return jsonify({"error": "Provide 'angle' or 'steps'"}), 400


@app.route("/auto_status")
def auto_status():
    return jsonify({
        "udp_rx_count": udp_rx_count,
        "active": active,
        "camera_angle": round(camera_position, 1),
        "stepper_angle": round(stepper_angle, 1),
        "servo_angle": round(steering_position, 1),
        "last_udp_payload": last_udp_payload,
    })


# ==================================================
# START SERVER
# ==================================================

if __name__ == "__main__":
    start_background_threads()
    print("ParkAssist RC Car Server Started")
    print("Manual Web UI: http://<RASPBERRY_PI_IP>:5000")
    print(f"Autonomous Control: HTTP POST /auto (5000) & UDP ({UDP_PORT})")

    try:
        app.run(
            host="0.0.0.0",
            port=5000,
            threaded=True,
            use_reloader=False,
        )
    finally:
        with lock:
            stop_car()
            pi.set_servo_pulsewidth(STEERING_SERVO, 0)
            pi.set_servo_pulsewidth(CAMERA_SERVO, 0)
            ena.value = 0
            enb.value = 0
            for coil in stepper_coils:
                coil.off()
                coil.close()
            pi.stop()
