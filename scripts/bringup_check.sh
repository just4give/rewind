#!/usr/bin/env bash
# Run ON the IQ-9075 EVK after first login. Read-only: prints a bring-up report.
# Usage: bash ~/rewind/scripts/bringup_check.sh | tee ~/bringup_report.txt
section(){ printf '\n===== %s =====\n' "$1"; }
section "OS / kernel";   cat /etc/os-release 2>/dev/null | grep -E 'PRETTY_NAME|VERSION_ID'; uname -a
section "Hostname / IP"; hostname; ip -brief addr | grep -v '^lo'
section "CPU / memory";  nproc; lscpu | grep -E 'Model name|CPU\(s\)' ; free -h
section "Storage";       df -h / ~ 2>/dev/null; lsblk -d -o NAME,SIZE,MODEL 2>/dev/null
section "Internet";      (curl -sI --max-time 5 https://github.com >/dev/null && echo "github.com reachable") || echo "NO internet"
section "SSH / mDNS";    systemctl is-active ssh 2>/dev/null; systemctl is-active avahi-daemon 2>/dev/null || echo "avahi-daemon not active (no <host>.local)"
section "NPU / DSP nodes (needed later for QNN/Genie)"; ls -l /dev/fastrpc* /dev/accel* 2>/dev/null || echo "none found"
section "GPU";           ls -l /dev/kgsl* /dev/dri 2>/dev/null || echo "none found"
section "USB devices";   lsusb 2>/dev/null || echo "lsusb missing (sudo apt install usbutils)"
section "Video nodes";   (command -v v4l2-ctl >/dev/null && v4l2-ctl --list-devices) || ls -l /dev/video* 2>/dev/null
ls -l /dev/v4l/by-id/ 2>/dev/null
section "Tools";         for t in python3 git cmake gcc gst-launch-1.0 v4l2-ctl ffmpeg; do printf '%-16s %s\n' "$t" "$(command -v $t || echo MISSING)"; done
section "Thermals";      for z in /sys/class/thermal/thermal_zone*/; do printf '%s %s\n' "$(cat $z/type)" "$(( $(cat $z/temp)/1000 ))C"; done 2>/dev/null | head -8
