"""Configuration constants for the autonomous RC car parking system."""

# Raspberry Pi network address (change ONLY PI_IP if DHCP assigns a new IP)
PI_IP = "192.168.1.22"
PI_PORT = 5005
PI_HTTP_PORT = 5000

# Camera setup (:8081 Logitech Brio 100 facing the bays)
TOP_CAMERA_STREAM_URL = f"http://{PI_IP}:8081/stream"
TOP_CAMERA_SNAPSHOT_URL = f"http://{PI_IP}:8081/snapshot"
REAR_CAMERA_SOURCE = f"http://{PI_IP}:8080/stream"
CAMERA_SOURCE = TOP_CAMERA_STREAM_URL
CAMERA_SNAPSHOT_URL = TOP_CAMERA_SNAPSHOT_URL
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# YOLO model settings
MODEL_PATH = "models/parking_yolo26.pt"
FALLBACK_MODEL_PATH = "yolo26n.pt"
TARGET_CLASS_NAME = "empty_spot"
CONF_THRESHOLD = 0.50
LIVE_IMGSZ = 320  # Fast live inference size (~39 ms/frame on CPU)

# Transport settings
CONTROL_MODE = "HTTP"  # "SIMULATE", "HTTP" (port 5000), or "UDP" (port 5005)

# ------------------------------------------------------------------
# Direct-to-Cross (:8081) Parameters
# ------------------------------------------------------------------
DRIVE_TO_X_THROTTLE = 1.0  # Forward power toward the empty yellow X
DRIVE_TO_X_KP_STEER = 0.0028  # Proportional steering gain toward X horizontal center
DRIVE_TO_X_STEER_SIGN = 1.0  # Flip to -1.0 if front wheels turn away from X
DRIVE_TO_X_MAX_STEER = 0.85
STEER_DEADBAND = 0.05
DRIVE_TO_X_LOCK_CONFIRM_FRAMES = 2  # Consecutive frames confirming X before moving
DRIVE_TO_X_STOP_Y2 = 435  # Stop once X bottom edge y2 reaches >= 435 px
DRIVE_TO_X_CONFIRM_FRAMES = 2  # Consecutive frames at stop line before final settle
DRIVE_TO_X_SETTLE_SECONDS = 0.40  # Short forward roll onto the X
DRIVE_TO_X_TIMEOUT_SECONDS = 16.0

# Pulse-and-Look control (full L298N torque without overshooting)
PULSE_MODE = True
PULSE_MOVE_SECONDS = 0.45
PULSE_PAUSE_SECONDS = 0.15

# Filtering, target tracking & Pi reset resilience
CARDBOARD_ONLY_FILTER = True
MAX_LOCK_JUMP_PX = 160
LOST_TARGET_GRACE_SECONDS = 1.0
AUTO_CONTINUOUS_MODE = True
RECONNECT_RETRY_SECONDS = 2.0

# Legacy / data-collection / controller defaults
KP_STEER = 0.003
BASE_THROTTLE = 1.0
STOP_Y_THRESHOLD = 380
FINAL_CREEP_SECONDS = 1.2
LOCK_CONFIRM_FRAMES = 3
STOP_CONFIRM_FRAMES = 2
STEER_FULL_ANGLE_DEG = 45.0
RAW_DATASET_DIR = "dataset/raw"
AUTO_CAPTURE_INTERVAL = 0.5
AUTO_LABELED_DIR = "dataset/auto_labeled"
STREAM_CAMERA_SOURCE = 1
STREAM_HOST = "0.0.0.0"
STREAM_PORT = 8000

# ------------------------------------------------------------------
# Auto-Park v2: scan -> choose slot -> plan -> drive (park_auto.py)
# ------------------------------------------------------------------
# --- Scan sweep (camera pan servo: 0 = hard left, 90 = straight ahead, 180 = hard right)
SCAN_PAN_ANGLES = [0, 45, 90, 135, 180]
SCAN_SETTLE_SECONDS = 1.0        # wait after each pan move so the image is sharp
SCAN_FRAMES_PER_ANGLE = 3        # frames grabbed per angle (best detection wins)
SCAN_PAN_SIGN = 1.0              # set -1.0 if image left/right looks mirrored vs. pan angle
SCAN_EDGE_MARGIN_PX = 24         # ignore crosses touching the image border (partial views)
SCAN_MERGE_RADIUS_CM = 12.0      # same slot seen from 2 pan angles if closer than this
SCAN_SAVE_DIR = "scans"

# --- Camera geometry (MEASURE THESE on your car; used to turn pixels into cm)
CAMERA_HEIGHT_CM = 18.0          # lens height above the floor
CAMERA_TILT_DEG = 25.0           # downward tilt of the optical axis from horizontal
CAMERA_HFOV_DEG = 60.0           # horizontal field of view of the webcam
CAMERA_FORWARD_OFFSET_CM = 0.0   # lens position ahead of the rear axle (+ = ahead)
SLOT_MIN_RANGE_CM = 15.0
SLOT_MAX_RANGE_CM = 120.0

# --- Slot appearance (yellow cross inside black tape, on cardboard floor)
YELLOW_HSV_LOW = (18, 90, 110)
YELLOW_HSV_HIGH = (38, 255, 255)
BLACK_V_MAX = 70                 # HSV value below this counts as black tape
CROSS_MIN_AREA_PX = 120
CROSS_MAX_AREA_PX = 12000
CROSS_MAX_SOLIDITY = 0.80        # a "+" / "x" fills well under 80% of its convex hull
TAPE_MIN_SIDES = 2               # black tape must be found on >= this many of 4 sides
TAPE_MIN_FRACTION = 0.10         # fraction of black pixels in a side band to count
OBSTACLE_MAX_FRACTION = 0.22     # interior pixels that are not floor/yellow/tape -> OCCUPIED
SLOT_WINDOW_SCALE = 3.0          # inspection window = cross bbox * this

# --- Vehicle kinematics (Ackermann, from temp_move_20cm.py)
WHEELBASE_CM = 12.5
MIN_TURN_RADIUS_CM = 14.0        # radius at steer = +/-1.0
SPEED_CM_PER_SEC = 28.0          # straight line speed at throttle 1.0 on cardboard
ARC_SPEED_FACTOR = 0.85          # arcs are slower than straight runs
PLAN_THROTTLE = 1.0
PLAN_MIN_FINAL_STRAIGHT_CM = 8.0 # keep a straight run at the end for the visual handoff
PLAN_MAX_REVERSE_CM = 40.0       # longest back-up allowed to get room for the turn
PLAN_STOP_SHORT_CM = 6.0         # stop open-loop run this far before the cross
PLAN_MIN_ARC_DEG = 15            # never plan arcs shorter than this (servo lag makes tiny arcs inaccurate)
SEGMENT_COMMAND_PERIOD = 0.10    # resend period; Pi watchdog stops motors after 0.7 s
