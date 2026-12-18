#!/data/data/com.termux/files/usr/bin/bash
# Card Painter Mobile installer for Termux. Run with:
#   curl -fsSL https://raw.githubusercontent.com/mynamejeff625-png/share/main/card-painter/setup.sh | bash
set -e
BASE=https://raw.githubusercontent.com/mynamejeff625-png/share/main/card-painter
echo "== Card Painter Mobile setup =="
echo "1/4  Allow access to your pictures (tap ALLOW if asked)..."
termux-setup-storage || true
sleep 3
echo "2/4  Installing Python, image tools and adb (a few minutes)..."
yes | pkg update -y >/dev/null 2>&1 || true
pkg install -y python python-numpy python-pillow android-tools
echo "3/4  Downloading Card Painter..."
mkdir -p ~/cardpainter
cd ~/cardpainter
curl -fsSL "$BASE/card_painter.py" -o card_painter.py
curl -fsSL "$BASE/card_painter_mobile.py" -o card_painter_mobile.py
curl -fsSL "$BASE/MOBILE_HOW_TO.txt" -o MOBILE_HOW_TO.txt || true
echo "4/4  Adding the 'cardpaint' command..."
grep -q "alias cardpaint=" ~/.bashrc 2>/dev/null || \
  echo "alias cardpaint='termux-wake-lock; python ~/cardpainter/card_painter_mobile.py'" >> ~/.bashrc
echo
echo "Done! Close Termux completely, open it again, and type:  cardpaint"
