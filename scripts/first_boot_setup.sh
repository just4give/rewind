#!/usr/bin/env bash
# Run ON the board once (over UART or SSH) after the network is up.
# Sets hostname, enables mDNS (so ssh ubuntu@rewind.local works), installs base tooling.
set -euo pipefail
NEW_HOST="${1:-rewind}"
sudo hostnamectl set-hostname "$NEW_HOST"
sudo sed -i "s/^127\.0\.1\.1.*/127.0.1.1 $NEW_HOST/" /etc/hosts || true
sudo apt update
sudo apt install -y openssh-server avahi-daemon usbutils v4l-utils git cmake build-essential \
  python3-venv python3-pip ffmpeg rsync htop \
  gstreamer1.0-tools gstreamer1.0-plugins-good gstreamer1.0-plugins-bad
sudo systemctl enable --now ssh avahi-daemon
mkdir -p ~/rewind
echo "Done. Hostname is now $NEW_HOST. From the Mac: ssh ubuntu@$NEW_HOST.local"
