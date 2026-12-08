# ParkAssist RC Car – Auto-Park v2

Camera on a pan servo scans left / front / right, finds free bays (black tape + yellow cross),
asks you which slot to use, plans a LEFT/RIGHT steering path and parks.

## Run on your PC
```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt pytest
pytest -q tests                      # no hardware needed
python park_auto.py --simulate       # real camera, NO motor/pan commands
python park_auto.py                  # real drive (car on the floor, hand near the switch)
python park_auto.py --slot 2         # skip the slot prompt
python main.py                       # legacy: drive to nearest cross
```
`--no-yolo` uses the colour detector only; `--no-handoff` stops after the open-loop path.

## Needed on the car side
* Pi running `pi_server.py` (port 5000) and the MJPEG streamer (port 8081) at `PI_IP` in `config.py` (now 192.168.1.22).
* Measure and set in `config.py`: `CAMERA_HEIGHT_CM`, `CAMERA_TILT_DEG`, `CAMERA_HFOV_DEG`, `SPEED_CM_PER_SEC`, `MIN_TURN_RADIUS_CM`.
* Check: steer + = right, pan 0 = left / 90 = ahead / 180 = right (else `SCAN_PAN_SIGN = -1`).
* Tune `YELLOW_HSV_*`, `TAPE_*`, `OBSTACLE_MAX_FRACTION`, `SLOT_WINDOW_SCALE` using the images saved in `scans/`.

Scans (annotated frames + slots.json) are saved in `scans/` (git-ignored). The Pi API has no authentication: use a private network.
