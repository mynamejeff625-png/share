#!/usr/bin/env python3
"""
Card Painter Mobile - paints an image onto a Make Cards (Roblox) card on an
Android phone, from the phone itself (Termux + Wireless debugging).

Run:   cardpaint            (after setup)
       python card_painter_mobile.py [image]

Stop painting at any time: press VOLUME DOWN, or touch the screen.

The phone taps and swipes only inside the canvas and the color palette.
It never presses DONE - you finish the card yourself.
"""
import glob
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time

import numpy as np
from PIL import Image

APP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP_DIR)
import card_painter as cp  # noqa: E402

ROBLOX_PKG = 'com.roblox.client'
TERMUX_ACTIVITY = 'com.termux/com.termux.app.TermuxActivity'
OUT_DIR = os.path.expanduser('~/storage/downloads/CardPainter')
IMAGE_DIRS = ['~/storage/downloads', '~/storage/pictures', '~/storage/dcim/Camera',
              '~/storage/dcim/Screenshots', '~/storage/shared/Pictures/Screenshots']


def say(msg=''):
    print(msg, flush=True)


def ask(prompt, default=''):
    try:
        v = input(prompt).strip()
    except EOFError:
        v = ''
    return v or default


# --------------------------------------------------------------------------
# Talking to the phone through adb (Wireless debugging, on the same phone)
# --------------------------------------------------------------------------
def adb(*args, timeout=20):
    return subprocess.run(['adb'] + list(args), capture_output=True, timeout=timeout)


def adb_text(*args, timeout=20):
    r = adb(*args, timeout=timeout)
    return (r.stdout + r.stderr).decode('utf-8', 'replace')


def connected_serial():
    out = adb_text('devices')
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[1] == 'device':
            return parts[0]
    return None


def open_local_ports(lo=30000, hi=50000):
    found = []
    for port in range(lo, hi):
        s = socket.socket()
        s.settimeout(0.02)
        try:
            if s.connect_ex(('127.0.0.1', port)) == 0:
                found.append(port)
        except Exception:
            pass
        finally:
            s.close()
    return found


def try_connect():
    """Find the Wireless debugging port on this phone and connect to it."""
    serial = connected_serial()
    if serial:
        return serial
    out = adb_text('mdns', 'services', timeout=8)
    ports = [int(p) for p in re.findall(r'_adb-tls-connect\._tcp\S*\s+\S*?:(\d+)', out)]
    ports += [p for p in open_local_ports() if p not in ports]
    for port in ports:
        res = adb_text('connect', '127.0.0.1:%d' % port, timeout=6)
        if 'connected to' in res:
            serial = '127.0.0.1:%d' % port
            if 'ok' in adb_text('-s', serial, 'shell', 'echo', 'ok', timeout=6):
                return serial
    return None


def connect_flow():
    say('Connecting to this phone ...')
    adb_text('start-server', timeout=15)
    serial = try_connect()
    if serial:
        say('Connected.')
        return serial
    say('''
Not connected yet. Do this once (later runs only need step 2):

  1. Settings > About phone > Software information > tap "Build number"
     7 times (this turns on Developer options).
  2. Settings > Developer options > turn ON "Wireless debugging"
     (the phone must be on Wi-Fi).
  3. Tap the words "Wireless debugging" > "Pair device with pairing code".
     Keep that code on screen: open Termux in split screen or pop-up view
     next to Settings.
''')
    while True:
        v = ask('Type the PORT and CODE shown (example: 41235 482913), or Enter to retry: ')
        if v:
            m = re.findall(r'\d+', v)
            if len(m) >= 2:
                port, code = (m[0], m[1]) if len(m[0]) != 6 else (m[1], m[0])
                say(adb_text('pair', '127.0.0.1:%s' % port, code, timeout=20).strip())
        serial = try_connect()
        if serial:
            say('Connected.')
            return serial
        say('Still not connected. Is Wireless debugging ON? Try the pairing again.')


class Shell:
    """One long-lived adb shell, so each tap/swipe doesn't reconnect."""
    MARK = '__CP_DONE__'

    def __init__(self, serial):
        self.serial = serial
        self.lock = threading.Lock()
        self.p = subprocess.Popen(['adb', '-s', serial, 'shell'], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1)

    def send(self, cmd):
        """Queue a command without waiting for it (output is ignored)."""
        with self.lock:
            self.p.stdin.write(cmd + ' >/dev/null 2>&1\n')
            self.p.stdin.flush()

    def run(self, cmd):
        with self.lock:
            self.p.stdin.write(cmd + '; echo %s\n' % self.MARK)
            self.p.stdin.flush()
            out = []
            while True:
                line = self.p.stdout.readline()
                if not line:
                    raise cp.PaintError('lost the connection to the phone (is Wireless debugging still on?)')
                if line.strip() == self.MARK:
                    return ''.join(out)
                out.append(line)

    def close(self):
        try:
            self.p.stdin.close()
            self.p.terminate()
        except Exception:
            pass


def screencap(serial):
    data = adb('-s', serial, 'exec-out', 'screencap', timeout=30).stdout
    if len(data) > 16:
        w, h = struct.unpack('<II', data[:8])
        for head in (16, 12):
            if w > 0 and h > 0 and len(data) - head == w * h * 4:
                return np.frombuffer(data, np.uint8, offset=head).reshape(h, w, 4)[:, :, :3].copy()
    png = adb('-s', serial, 'exec-out', 'screencap', '-p', timeout=30).stdout
    import io
    return np.asarray(Image.open(io.BytesIO(png)).convert('RGB'))


class StopWatch:
    """Stops painting when the user presses Volume Down or touches the screen.
    (Taps sent by this program do not show up here, only real fingers.)"""

    def __init__(self, serial):
        self.reason = None
        self.p = subprocess.Popen(['adb', '-s', serial, 'shell', 'getevent', '-l'],
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.t = threading.Thread(target=self._read, daemon=True)
        self.t.start()

    def _read(self):
        for line in self.p.stdout:
            if 'KEY_VOLUMEDOWN' in line and 'DOWN' in line:
                self.reason = 'Volume Down pressed'
            elif 'ABS_MT_TRACKING_ID' in line and 'ffffffff' not in line:
                self.reason = 'the screen was touched'

    def close(self):
        try:
            self.p.terminate()
        except Exception:
            pass


# --------------------------------------------------------------------------
# The phone painter: same planning, palette and checking as the PC version,
# with taps and swipes as its hands.
# --------------------------------------------------------------------------
class PhoneIO:
    def __init__(self, serial):
        self.serial = serial
        self.sh = Shell(serial)
        self.stop = None
        self.size = None

    def send(self, cmd):
        self.sh.send(cmd)

    def sync(self):
        self.sh.run('true')

    def tap(self, x, y):
        self.sh.run('input tap %d %d' % (round(x), round(y)))

    def swipe(self, x0, y0, x1, y1, ms):
        self.sh.run('input swipe %d %d %d %d %d' % (round(x0), round(y0), round(x1), round(y1), max(1, int(ms))))

    def foreground(self):
        out = self.sh.run("dumpsys window | grep -E 'mCurrentFocus|mFocusedApp'")
        return out

    def roblox_active(self):
        fg = self.foreground()
        return (ROBLOX_PKG in fg) or not fg.strip()

    def show_roblox(self):
        self.sh.run('monkey -p %s -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1' % ROBLOX_PKG)

    def show_termux(self):
        self.sh.run('am start -n %s >/dev/null 2>&1' % TERMUX_ACTIVITY)

    def keep_screen_on(self, on):
        self.sh.run('svc power stayon %s' % ('true' if on else 'false'))


class PhonePainter(cp.Painter):
    def __init__(self, io, settings, log):
        super().__init__(io, settings, log=log, hud=lambda m: None)
        self.watch = None
        self.since_check = 0
        self.queued = 0

    # ---- safety ------------------------------------------------------------
    def guard(self):
        if self.watch is not None and self.watch.reason:
            raise cp.Stop(self.watch.reason)
        self.since_check += 1
        if self.since_check >= 15:
            self.since_check = 0
            if not self.io.roblox_active():
                raise cp.Stop('Roblox is no longer on screen')

    def wait(self, t):
        end = time.time() + t * self.time_scale
        while time.time() < end:
            if self.watch is not None and self.watch.reason:
                raise cp.Stop(self.watch.reason)
            time.sleep(min(0.03, max(0.0, end - time.time())))

    def check_point(self, x, y):
        if not self.allowed(x, y):
            raise cp.PaintError('blocked an unsafe touch at (%d, %d)' % (x, y))

    def park(self):
        pass   # fingers don't hover

    def start_watch(self):
        self.watch = StopWatch(self.io.serial)
        time.sleep(0.5)
        self.watch.reason = None

    def stop_watch(self):
        if self.watch:
            self.watch.close()
        self.watch = None

    # ---- touching ----------------------------------------------------------
    def stroke(self, r0, c0, r1, c1):
        x0, y0 = self.canvas.cell(c0, r0)
        x1, y1 = self.canvas.cell(c1, r1)
        self.check_point(x0, y0)
        self.check_point(x1, y1)
        self.guard()
        n = max(abs(c1 - c0), abs(r1 - r0))
        if n == 0:
            self.io.send('input tap %d %d' % (round(x0), round(y0)))
        else:
            # rows and columns stay straight lines on screen, so one swipe covers
            # the run; about one cell per game frame so no cell is skipped
            ms = (n + 1) * self.frame * 1000 + 40
            self.io.send('input swipe %d %d %d %d %d' % (round(x0), round(y0), round(x1), round(y1), int(ms)))
        self.queued += 1
        if self.queued >= 6:       # keep only a few strokes in flight so a stop is quick
            self.io.sync()
            self.queued = 0
        self.last_cell = None

    def select_color(self, k):
        x, y = self.find_color(k)
        self.check_point(x, y)
        self.guard()
        self.io.tap(x, y)
        self.wait(0.45)

    def scroll_to_top(self):
        r = self.s['palette_region']
        x = r[0] + (r[2] - r[0]) * 0.5
        top, bot = r[1] + (r[3] - r[1]) * 0.12, r[1] + (r[3] - r[1]) * 0.88
        for _ in range(4):
            self.check_point(x, top)
            self.check_point(x, bot)
            self.guard()
            self.io.swipe(x, top, x, bot, 180)
            self.wait(0.25)
        self.wait(0.8)

    def scroll_by(self, n):
        """n palette steps: positive scrolls down (finger moves up), slowly so it doesn't fling."""
        r = self.s['palette_region']
        x = r[0] + (r[2] - r[0]) * 0.5
        d = float(self.s.get('scroll_px') or 40)
        cy = (r[1] + r[3]) / 2
        sgn = 1 if n > 0 else -1
        for _ in range(abs(int(n))):
            ya, yb = cy + sgn * d / 2, cy - sgn * d / 2
            self.check_point(x, ya)
            self.check_point(x, yb)
            self.guard()
            self.io.swipe(x, ya, x, yb, 700)
            self.wait(0.3)
        if n:
            self.wait(0.3)

    # ---- calibration with no touching of the canvas ---------------------------
    def auto_calibrate(self):
        shot = cp.grab()
        self.io.size = shot.shape[1], shot.shape[0]
        self.canvas = cp.auto_find_canvas(shot, self.s, self.log)
        region, n = cp.auto_palette_region(shot, self.canvas)
        self.s['palette_region'] = region
        tiles = cp.find_swatches(cp.grab(region))
        th = float(np.median([t['h'] for t in tiles])) if tiles else (region[3] - region[1]) / 8.0
        self.s['scroll_px'] = max(12.0, 0.5 * th)   # one scroll step, fixed from now on
        self.log('Palette list found (%d tiles visible).' % n)
        self.s['palette'] = None
        found = cp.finalize_palette(self.scan_palette(region))
        self.s['palette'] = found
        self.log('Palette scanned: %d colors.' % len(found))
        if self.scan_steps <= 2:
            self.log('Warning: the palette list did not seem to scroll.')
        return shot


# --------------------------------------------------------------------------
# Command-line flow
# --------------------------------------------------------------------------
def pick_image(arg):
    if arg and os.path.exists(arg):
        return arg
    files = []
    for d in IMAGE_DIRS:
        for ext in ('png', 'jpg', 'jpeg', 'webp', 'bmp', 'gif', 'PNG', 'JPG', 'JPEG'):
            files += glob.glob(os.path.join(os.path.expanduser(d), '*.' + ext))
    files = sorted(set(files), key=os.path.getmtime, reverse=True)[:15]
    if not files:
        say('No pictures found. Put one in Downloads, or run:  cardpaint /path/to/picture.png')
        return None
    say('\nNewest pictures:')
    for i, f in enumerate(files, 1):
        say('  %2d. %s' % (i, os.path.basename(f)))
    while True:
        v = ask('Pick a number (Enter = 1): ', '1')
        if v.isdigit() and 1 <= int(v) <= len(files):
            return files[int(v) - 1]
        if os.path.exists(os.path.expanduser(v)):
            return os.path.expanduser(v)


def build_design(path, s, opts):
    m = int(s.get('margin', 0))
    pal = [e.get('paint', e['rgb']) for e in s['palette']] if s.get('palette') else cp.DEFAULT_PALETTE
    img = Image.open(path)
    design = cp.image_to_grid(img, s['grid_w'] - 2 * m, s['grid_h'] - 2 * m, pal, opts['mode'],
                              opts['contrast'], opts['saturation'], opts['dither'], True,
                              blank_rgb=s.get('blank_rgb', cp.DEFAULT_BLANK), crisp=not opts['photo'],
                              outlines=True)
    strokes = cp.plan_strokes(design, offset=m)
    preview = cp.render_preview(design, pal, s['grid_w'], s['grid_h'], m,
                                s.get('blank_rgb', cp.DEFAULT_BLANK), cell=8)
    return design, strokes, preview


def save_out(img, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, name)
    img.save(p)
    return p


def main():
    say('Card Painter Mobile %s' % cp.VERSION)
    if '--no-update' not in sys.argv:
        if cp.self_update(['card_painter.py', 'card_painter_mobile.py']):
            say('Restarting with the new version ...')
            os.execv(sys.executable, [sys.executable] + sys.argv + ['--no-update'])
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    if not os.path.isdir(os.path.expanduser('~/storage')):
        say('Allow Termux to see your pictures: run  termux-setup-storage  and tap Allow, then run cardpaint again.')
        return
    serial = connect_flow()
    io = PhoneIO(serial)
    def phone_grab(bbox):
        io.sync()      # let queued strokes finish before looking
        a = screencap(serial)
        return a if not bbox else a[int(bbox[1]):int(bbox[3]), int(bbox[0]):int(bbox[2])]
    cp._GRAB_HOOK = phone_grab
    s = cp.load_settings()
    s.setdefault('speed_mode', 'auto')
    logs = []

    def log(m):
        logs.append(m)
        say('  ' + m)

    painter = PhonePainter(io, s, log)
    try:
        path = pick_image(args[0] if args else None)
        if not path:
            return
        opts = {'mode': 'smart', 'contrast': 1.0, 'saturation': 1.0, 'dither': False, 'photo': False}
        if ask('Options? Enter = normal, o = change: ').lower().startswith('o'):
            v = ask('Framing: smart (s), fill card (f) or fit whole picture (w)? [s]: ', 's').lower()
            opts['mode'] = {'f': 'fill', 'w': 'fit'}.get(v[:1], 'smart')
            opts['photo'] = ask('Is it a photo (smooth shading)? y/n [n]: ', 'n').lower().startswith('y')
            opts['contrast'] = float(ask('Contrast 0.5-2.0 [1.0]: ', '1.0'))
            opts['saturation'] = float(ask('Color 0.5-2.0 [1.0]: ', '1.0'))
            if opts['photo']:
                opts['dither'] = ask('Dither for more shades? y/n [n]: ', 'n').lower().startswith('y')
            v = ask('Speed: auto, safe or turbo [auto]: ', 'auto').lower()
            s['speed_mode'] = v if v in cp.SPEED_PRESETS else 'auto'
            painter.mode = s['speed_mode']
            painter.frame = cp.SPEED_PRESETS[painter.mode] if painter.mode != 'auto' else \
                float(s.get('frame_auto', cp.SPEED_PRESETS['auto']))

        cur = s.get('card', 'normal')
        v = ask('Card type: Enter = %s, n = normal, f = full art: ' % cp.CARD_NAMES[cur], '').lower()
        cp.use_card(s, {'n': 'normal', 'f': 'full'}.get(v[:1], cur))
        painter.canvas = cp.CanvasMap(s['corners'], s['grid_w'], s['grid_h']) if s.get('corners') else None
        need_cal = not (s.get('corners') and s.get('palette'))
        if not need_cal:
            need_cal = ask('Use the saved calibration? Y/n: ', 'y').lower().startswith('n')
        if need_cal:
            say('''
CALIBRATION (no taps on the canvas). In Roblox, have a BLANK card open
(normal or full-art - it is detected by itself), with the brush tool and
the smallest brush size chosen. Turning on the game's grid button helps.''')
            ask('Press Enter, then put the phone down and do not touch it ...')
            io.keep_screen_on(True)
            io.show_roblox()
            time.sleep(3)
            painter.start_watch()
            try:
                shot = painter.auto_calibrate()
                painter.goto_step(0)
            finally:
                painter.stop_watch()
                io.show_termux()
            sheet = cp.scan_debug_image(getattr(painter, 'scan_views', []), s['palette'])
            calimg = cp.calibration_image(shot, s)
            say('Saved pictures to check: %s and %s' % (save_out(calimg, 'calibration.png'),
                                                     save_out(sheet, 'palette_scan.png') if sheet else '-'))
            cp.save_settings(s)
        if s.get('palette') and not all(e.get('learned') for e in s['palette']):
            if ask('Learn the exact paint colors now? It paints a row of test dots on this blank card '
                   '(about 2 min), then you start a new card. Recommended once. y/N: ', 'n').lower().startswith('y'):
                io.keep_screen_on(True)
                io.show_roblox()
                time.sleep(3)
                painter.start_watch()
                try:
                    painter.learn_all_colors()
                finally:
                    painter.stop_watch()
                    io.show_termux()
                cp.save_settings(s)
                ask('Done. In Roblox start a NEW blank card, then press Enter ...')

        design, strokes, preview = build_design(path, s, opts)
        p = save_out(preview, 'preview.png')
        secs = cp.estimate_seconds(strokes, painter.frame) + len(strokes) * 0.25   # android input overhead
        say('\nPreview saved: %s  (open it in Gallery)' % p)
        say('%d colors, %d strokes, about %d min.' % (len(np.unique(design[design >= 0])), len(strokes), secs // 60 + 1))
        if not ask('Paint it? y/N: ', 'n').lower().startswith('y'):
            return
        start = 0
        done = {'n': 0}
        while True:
            say('\nPAINTING. Put the phone down. To stop: press VOLUME DOWN or touch the screen.')
            ask('Press Enter to start ...')
            io.keep_screen_on(True)
            io.show_roblox()
            time.sleep(3)
            painter.start_watch()
            try:
                done['n'] = start
                if start == 0:
                    painter.measure_blank()

                def prog(n, t):
                    done['n'] = n
                    if n % 50 == 0 or n == t:
                        say('  painted %d / %d' % (n, t))
                painter.paint_strokes(strokes, start, progress=prog)
                say('Checking the card ...')
                left = painter.check_and_fix(design)
                painter.goto_step(0)
                cp.save_settings(s)
                say('\nDONE. %s Press DONE in the game yourself.' %
                    ('The card matches the plan.' if left == 0 else '%d cells may still be off.' % left))
                break
            except cp.Stop as e:
                start = done['n']
                say('\nStopped: %s (at stroke %d of %d).' % (e, start, len(strokes)))
                if not ask('Resume? y/N: ', 'n').lower().startswith('y'):
                    break
            finally:
                painter.stop_watch()
                io.show_termux()
    except cp.PaintError as e:
        say('\nPROBLEM: %s' % e)
        say('Send the pictures in Downloads/CardPainter and this message to whoever set this up.')
    finally:
        try:
            io.keep_screen_on(False)
        except Exception:
            pass
        io.sh.close()
        cp.save_settings(s)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        say('\nBye.')
