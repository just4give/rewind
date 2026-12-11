# Rewind: IQ-9075 EVK bring-up checklist

Host: MacBook. Board: Dragonwing IQ-9075 EVK (just unpacked).
Official reference: https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/set-up-the-device

## Cables / ports
| What | Port on EVK | Notes |
|---|---|---|
| Power | JPWR 2.1 mm barrel (12 to 36 V) | Supplied adapter. Board has a power switch. |
| Debug console (UART) | micro-USB | 4 serial ports appear; console is the **2nd** one, 115200 baud |
| Flashing / host link | USB0 (USB-C) | Only needed for flashing |
| Camera (later) | USB1 (USB-C, host only) | Arducam UB0233 via an OTG adapter that carries data |
| Network | RJ45 2.5GbE or Wi-Fi 6E | Ethernet is the easiest for first boot |
| Display (optional) | mini-DP JEDP0 | Plug it in *before* power-on |

## A. First power-on: what is already installed?
1. Leave the DIP switches at factory default (all OFF). Plug in Ethernet to your router.
2. micro-USB to the Mac. Power on.
3. On the Mac: `ls /dev/cu.usbserial*`, then open the **second** port of the four:
   `screen /dev/cu.usbserial-XXXXXXXX 115200` (press Enter; exit with Ctrl-A then K)
4. Login:
   - Ubuntu image: `ubuntu` / `ubuntu` (forces a new password)
   - Qualcomm Linux image: `root` (QLI 1.x images used `oelinux123`)
5. `cat /etc/os-release; uname -a`. Write it down in boards.md.

## B. Decide: keep it or reflash
Target: **Ubuntu 24.04 (latest Qualcomm/Canonical IQ-9075 image), Server variant.**
Reflash if it's Qualcomm Linux, an older Ubuntu, or there's no login prompt.

Reflash with **Qualcomm Launcher** (macOS build, from Qualcomm Software Center):
1. SW2-3 DIP switch **UP** (EDL mode). USB-C **USB0** to Mac. 12 V on. Power switch on.
2. Launcher: Select Development Kit > IQ-9075 Evaluation Kit > Ubuntu > Server > latest.
3. Flash. Phase 1 provisions UFS + CDT and then asks you to re-enter EDL: toggle power off/on (switch still up).
   Phase 2 writes the OS.
4. After "Flash completed": SW2-3 **DOWN**, micro-USB connected, power-cycle, "Configure Login" (new password),
   then "Configure Wi-Fi" (or skip and use Ethernet). The summary shows the IP.
Fallback if Launcher doesn't detect the board: QDL command-line flashing (see the Qualcomm docs).

## C. Network + SSH
- Ethernet: `ip addr show end0`. Wi-Fi: `sudo nmcli dev wifi connect "<SSID>" password "<pw>"`, then `ip addr show wlp1s0`
- From the Mac: `ssh ubuntu@<ip>`
- Key login (on the Mac): `ssh-copy-id ubuntu@<ip>`

## D. First-boot setup (hostname + mDNS + tools)
From the Mac:
```
cd ~/Project_Workspace/qualcomm_workspace/rewind
BOARD=ubuntu@<ip> ./sync.sh
ssh -t ubuntu@<ip> "bash ~/rewind/scripts/first_boot_setup.sh rewind"   # -t so sudo can ask for the password
ssh ubuntu@rewind.local "sudo reboot"      # after this, ssh ubuntu@rewind.local should work
```

## E. Bring-up report
```
./sync.sh
ssh ubuntu@rewind.local "bash ~/rewind/scripts/bringup_check.sh" | tee bringup_report.txt
```
Done when: Ubuntu 24.04, internet OK, ssh + avahi active, ~36 GB RAM shown, /dev/fastrpc* present (NPU path),
and sync.sh works without a password.

## Next: step 2, camera bring-up
Arducam on USB1, then `lsusb`, `v4l2-ctl --list-devices`, `--list-formats-ext`, 5 s MJPG test clip.
