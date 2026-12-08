#!/usr/bin/env bash
set -e

SERVICE_SRC="$(dirname "$0")/parkassist.service"
sudo cp "$SERVICE_SRC" /etc/systemd/system/parkassist.service
sudo systemctl daemon-reload
sudo systemctl enable pigpiod
sudo systemctl restart pigpiod
sudo systemctl enable parkassist.service
sudo systemctl restart parkassist.service
sudo systemctl status parkassist.service --no-pager
