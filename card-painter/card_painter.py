#!/usr/bin/env python3
"""
Card Painter for Make Cards (Roblox)
====================================
Turns any image into a painted card.

  1. Open an image and tune the preview.
  2. Calibrate once: canvas corners, then the color palette.
  3. Paint.  F8 stops instantly.  "Resume" continues where it stopped.

Safety
  * The mouse only ever moves inside the canvas and the palette area you
    calibrated. Any other position is blocked before it happens, so the
    DONE / undo buttons can never be clicked.
  * No keyboard keys are ever pressed.
  * Painting stops if you press F8, move the mouse yourself, or switch away
    from Roblox.
"""
import json
import os
import queue
import sys
import threading
import time
import traceback

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

VERSION = '1.3.1'
# New versions are published here; START.bat checks it every time you launch.
UPDATE_BASE = 'https://raw.githubusercontent.com/mynamejeff625-png/share/main/card-painter/'
UPDATE_FILES = ['card_painter.py', 'HOW_TO_USE.txt']

IS_WIN = sys.platform.startswith('win')
APP_DIR = os.path.dirname(os.path.abspath(__file__))
SETTINGS_PATH = os.path.join(APP_DIR, 'card_painter_settings.json')

VK_F6, VK_F7, VK_F8 = 0x75, 0x76, 0x77
SCROLL_TOP_NOTCHES = 40

# The Make Cards palette: (swatch color as it looks in the palette, painted color).
# Swatches are drawn shaded and paler than the paint they put on the canvas.
# Painted colors marked * were measured on a real canvas; the rest are
# estimates that the program refines on its first check of a card.
BUILTIN_PALETTE = [
    ([191, 76, 76], [218, 22, 18]),     # red *
    ([49, 49, 53], [4, 5, 8]),          # black *
    ([202, 135, 63], [220, 128, 0]),    # orange *
    ([192, 176, 84], [218, 194, 8]),    # yellow *
    ([63, 141, 90], [2, 147, 42]),      # green *
    ([96, 178, 204], [53, 198, 228]),   # light blue
    ([67, 109, 187], [17, 90, 209]),    # blue
    ([135, 90, 188], [129, 57, 209]),   # purple
    ([204, 116, 161], [220, 91, 160]),  # pink *
    ([129, 93, 67], [128, 53, 6]),      # brown *
    ([135, 135, 142], [131, 130, 132]), # gray *
    ([135, 188, 90], [129, 201, 33]),   # light green *
    ([204, 171, 145], [217, 178, 131]), # tan *
    ([64, 69, 99], [2, 8, 63]),         # navy *
    ([181, 181, 186], [193, 190, 186]), # light gray *
    ([149, 66, 67], [165, 8, 8]),       # dark red *
    ([165, 94, 64], [186, 52, 2]),      # rust *
    ([161, 117, 58], [177, 97, 1]),     # ochre *
    ([57, 109, 77], [0, 89, 24]),       # dark green *
    ([57, 83, 135], [6, 49, 127]),      # dark blue
    ([98, 66, 139], [75, 20, 135]),     # dark purple
    ([142, 68, 109], [148, 19, 85]),    # plum
    ([105, 80, 71], [89, 32, 14]),      # dark brown
    ([204, 142, 129], [245, 132, 106]), # salmon
    ([204, 178, 127], [234, 186, 99]),  # sand
    ([204, 198, 153], [229, 220, 138]), # cream
    ([168, 194, 128], [174, 215, 99]),  # pale green
    ([156, 188, 202], [148, 208, 221]), # pale blue
    ([173, 147, 198], [181, 144, 218]), # lilac
    ([204, 165, 181], [231, 169, 189]), # pale pink
    ([185, 142, 113], [209, 133, 80]),  # light brown
]
DEFAULT_PALETTE = [p for _, p in BUILTIN_PALETTE]
DEFAULT_BLANK = [213, 210, 200]

DEFAULT_SETTINGS = {
    'grid_w': 96, 'grid_h': 64, 'margin': 2,
    'corners': None,            # centers of the 4 corner cells: TL, TR, BL, BR
    'palette_region': None,     # [x0, y0, x1, y1] of the swatch area
    'palette': None,            # list of {rgb, step, x, y, w, h}
    'blank_rgb': DEFAULT_BLANK,
    'speed': 1.0,
}


# --------------------------------------------------------------------------
# Color math
# --------------------------------------------------------------------------
def rgb2lab(rgb):
    a = np.asarray(rgb, dtype=np.float64) / 255.0
    a = np.where(a > 0.04045, ((a + 0.055) / 1.055) ** 2.4, a / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805],
                  [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]])
    xyz = a @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    lab_l = 116 * f[..., 1] - 16
    lab_a = 500 * (f[..., 0] - f[..., 1])
    lab_b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([lab_l, lab_a, lab_b], -1)


def nearest(lab, pal_lab):
    d = ((lab[..., None, :] - pal_lab) ** 2).sum(-1)
    return d.argmin(-1)


def rgb_dist(a, b):
    return float(np.sqrt(((np.asarray(a, float) - np.asarray(b, float)) ** 2).sum()))


# --------------------------------------------------------------------------
# Image -> grid of palette indexes
# --------------------------------------------------------------------------
def fs_dither(lab, pal_lab, strength=0.75):
    h, w, _ = lab.shape
    buf = lab.copy()
    out = np.zeros((h, w), int)
    for y in range(h):
        for x in range(w):
            p = buf[y, x]
            k = int(((pal_lab - p) ** 2).sum(1).argmin())
            out[y, x] = k
            e = (p - pal_lab[k]) * strength
            if x + 1 < w:
                buf[y, x + 1] += e * 7 / 16
            if y + 1 < h:
                if x > 0:
                    buf[y + 1, x - 1] += e * 3 / 16
                buf[y + 1, x] += e * 5 / 16
                if x + 1 < w:
                    buf[y + 1, x + 1] += e * 1 / 16
    return out


def clean_isolated(idx):
    """Replace single stray pixels with the color around them (fewer strokes, cleaner look)."""
    h, w = idx.shape
    out = idx.copy()
    for y in range(h):
        for x in range(w):
            c = idx[y, x]
            nb = [idx[yy, xx] for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1))
                  if 0 <= yy < h and 0 <= xx < w]
            if c in nb:
                continue
            vals, counts = np.unique(nb, return_counts=True)
            need = 3 if len(nb) == 4 else 2
            if counts.max() >= need:
                out[y, x] = vals[counts.argmax()]
    return out


def fit_image(img, tw, th, mode):
    img = img.convert('RGB')
    iw, ih = img.size
    if mode == 'fill':
        s = max(tw / iw, th / ih)
        nw, nh = max(tw, round(iw * s)), max(th, round(ih * s))
        small = img.resize((nw, nh), Image.LANCZOS, reducing_gap=3.0)
        left, top = (nw - tw) // 2, (nh - th) // 2
        return small.crop((left, top, left + tw, top + th))
    s = min(tw / iw, th / ih)
    nw, nh = max(1, round(iw * s)), max(1, round(ih * s))
    small = np.asarray(img.resize((nw, nh), Image.LANCZOS, reducing_gap=3.0))
    edge = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]]).mean(0)
    canvas = Image.new('RGB', (tw, th), tuple(int(v) for v in edge))
    canvas.paste(Image.fromarray(small), ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def image_to_grid(img, tw, th, pal_rgb, mode='fill', contrast=1.0, saturation=1.0,
                  dither=False, cleanup=True):
    img = img.convert('RGB')
    if contrast != 1.0:
        img = ImageEnhance.Contrast(img).enhance(contrast)
    if saturation != 1.0:
        img = ImageEnhance.Color(img).enhance(saturation)
    small = fit_image(img, tw, th, mode)
    lab = rgb2lab(np.asarray(small))
    pal_lab = rgb2lab(np.asarray(pal_rgb))
    idx = fs_dither(lab, pal_lab) if dither else nearest(lab, pal_lab)
    if cleanup:
        idx = clean_isolated(idx)
    return idx.astype(int)


# --------------------------------------------------------------------------
# Stroke planning
# --------------------------------------------------------------------------
def color_order(idx):
    counts = np.bincount(idx.ravel())
    return [int(k) for k in np.argsort(-counts, kind='stable') if counts[k] > 0]


def plan_strokes(idx, offset=0):
    """Layered strokes: big colors first, and a stroke may run across cells
    that a later color will paint over. Returns [(color, row, col0, col1)]
    in full-grid coordinates."""
    h, w = idx.shape
    order = color_order(idx)
    rank = np.zeros(idx.max() + 1, int)
    for p, k in enumerate(order):
        rank[k] = p
    cell_rank = rank[idx]
    strokes = []
    for p, k in enumerate(order):
        for y in range(h):
            allowed = cell_rank[y] >= p
            is_k = idx[y] == k
            runs = []
            x = 0
            while x < w:
                if not allowed[x]:
                    x += 1
                    continue
                x0 = x
                while x < w and allowed[x]:
                    x += 1
                hits = np.nonzero(is_k[x0:x])[0]
                if len(hits):
                    runs.append((x0 + int(hits[0]), x0 + int(hits[-1])))
            if y % 2:
                runs.reverse()
            for a, b in runs:
                strokes.append((k, y + offset, a + offset, b + offset))
    return strokes


def runs_from_cells(cells_by_color, order):
    """cells_by_color: {k: set((row, col))} -> strokes of consecutive cells."""
    strokes = []
    for k in order:
        cells = sorted(cells_by_color.get(k, ()))
        i = 0
        while i < len(cells):
            r, c0 = cells[i]
            c1 = c0
            while i + 1 < len(cells) and cells[i + 1] == (r, c1 + 1):
                i += 1
                c1 += 1
            strokes.append((k, r, c0, c1))
            i += 1
    return strokes


def estimate_seconds(strokes, speed=1.0):
    t = 0.0
    last = None
    for k, _, c0, c1 in strokes:
        if k != last:
            t += 4.0
            last = k
        t += 0.50 + 0.03 * ((c1 - c0) // 3)
    return t / max(speed, 0.1)


# --------------------------------------------------------------------------
# Geometry: perspective mapping between grid cells and screen pixels
# --------------------------------------------------------------------------
def fit_h(src, dst):
    a, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        b.append(u)
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b.append(v)
    h = np.linalg.solve(np.array(a, float), np.array(b, float))
    return np.append(h, 1.0).reshape(3, 3)


def fit_h_lsq(src, dst):
    """Least-squares homography from many point pairs."""
    a, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        b.append(u)
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b.append(v)
    h = np.linalg.lstsq(np.array(a, float), np.array(b, float), rcond=None)[0]
    return np.append(h, 1.0).reshape(3, 3)


def refine_corners(gray, corners, gw, gh, rounds=2):
    """Snap many tiles across the canvas to their true centers and refit the
    mapping to all of them. Fixes small aiming errors at the 4 corners."""
    for _ in range(rounds):
        cm = CanvasMap(corners, gw, gh)
        s = np.hypot(*(np.subtract(cm.cell(gw - 2, gh // 2), cm.cell(1, gh // 2)))) / (gw - 3)
        src, dst = [], []
        for j in np.linspace(2, gh - 3, 9).round().astype(int):
            for i in np.linspace(2, gw - 3, 13).round().astype(int):
                x, y = cm.cell(i, j)
                sx, sy = snap_to_cell(gray, x, y, s)
                if (sx, sy) != (x, y) and np.hypot(sx - x, sy - y) < 0.45 * s:
                    src.append((i + 0.5, j + 0.5))
                    dst.append((sx, sy))
        if len(src) < 20:
            return corners, len(src)
        hm = fit_h_lsq(src, dst)
        corners = [list(apply_h(hm, u, v)) for u, v in
                   ((0.5, 0.5), (gw - 0.5, 0.5), (0.5, gh - 0.5), (gw - 0.5, gh - 0.5))]
    return [[float(a), float(b)] for a, b in corners], len(src)


def _dilate(m):
    o = m.copy()
    o[1:] |= m[:-1]
    o[:-1] |= m[1:]
    o[:, 1:] |= m[:, :-1]
    o[:, :-1] |= m[:, 1:]
    return o


def _erode(m):
    return ~_dilate(~m)


def detect_canvas(shot, gw=96, gh=64):
    """Find a BLANK canvas on a screenshot with no help: the big block of
    same-colored tiles around the middle of the screen. Returns the centers
    of the four corner cells, or raises PaintError."""
    step = 2
    a = shot[::step, ::step].astype(np.int16)
    h, w, _ = a.shape
    cy, cx = h // 2, w // 2
    patch = a[max(0, cy - 20):cy + 21, max(0, cx - 20):cx + 21].reshape(-1, 3)
    ref = np.median(patch, axis=0)
    mask = np.abs(a - ref).max(2) < 28
    for _ in range(2):
        mask = _dilate(mask)
    for _ in range(2):
        mask = _erode(mask)
    if not mask[cy, cx]:
        raise PaintError('the middle of the screen is not a blank canvas - open a blank card')
    rows = []
    for direction in (-1, 1):
        y = cy if direction == -1 else cy + 1
        while 0 <= y < h and mask[y, cx]:
            row = mask[y]
            left = np.nonzero(~row[:cx])[0]
            right = np.nonzero(~row[cx:])[0]
            lx = (left[-1] + 1) if len(left) else 0
            rx = (cx + right[0] - 1) if len(right) else w - 1
            rows.append((y, lx, rx))
            y += direction
    rows.sort()
    if len(rows) < 20:
        raise PaintError('could not find the canvas (too small)')
    ys = np.array([r[0] for r in rows], float)
    ls = np.array([r[1] for r in rows], float)
    rs = np.array([r[2] for r in rows], float)
    inner = slice(3, len(rows) - 3)

    def edge_fit(vals):
        yv, xv = ys[inner], vals[inner]
        keep = np.ones(len(yv), bool)
        for _ in range(3):
            k = np.polyfit(yv[keep], xv[keep], 1)
            res = np.abs(np.polyval(k, yv) - xv)
            keep = res <= max(2.0, 2.5 * np.median(res[keep]))
        return k

    kl, kr = edge_fit(ls), edge_fit(rs)
    y0, y1 = ys.min(), ys.max() + 1
    outer = [(np.polyval(kl, y0), y0), (np.polyval(kr, y0) + 1, y0),
             (np.polyval(kl, y1), y1), (np.polyval(kr, y1) + 1, y1)]
    outer = [(x * step, y * step) for x, y in outer]
    hm = fit_h([(0, 0), (gw, 0), (0, gh), (gw, gh)], outer)
    corners = [list(apply_h(hm, u, v)) for u, v in
               ((0.5, 0.5), (gw - 0.5, 0.5), (0.5, gh - 0.5), (gw - 0.5, gh - 0.5))]
    gray = shot.astype(float).mean(2)
    corners, used = refine_corners(gray, corners, gw, gh)
    if used < 40:
        raise PaintError('found the canvas but could not line up its tiles (only %d tiles matched)' % used)
    return corners, used


def auto_palette_region(shot, canvas):
    """Find the scrollable palette column beside the canvas with no help."""
    outline = canvas.outline()
    cx0 = min(p[0] for p in outline)
    cx1 = max(p[0] for p in outline)
    sh, sw = shot.shape[:2]
    best = None
    for area in ([int(cx1) + 8, 0, sw, sh], [0, 0, int(cx0) - 8, sh]):
        if area[2] - area[0] < 40:
            continue
        tiles = find_swatches(shot[area[1]:area[3], area[0]:area[2]], whole_only=False)
        if len(tiles) < 3:
            continue

        def similar(t, u):
            return 0.85 * u['w'] <= t['w'] <= 1.18 * u['w'] and 0.85 * u['h'] <= t['h'] <= 1.18 * u['h']
        seed = max(tiles, key=lambda t: sum(similar(u, t) for u in tiles))
        tw, th = seed['w'], seed['h']
        keep = [t for t in tiles if similar(t, seed) and abs(t['x'] - seed['x']) <= 3.2 * tw]
        if best is None or len(keep) > len(best[1]):
            best = (area, keep, tw, th)
    if best is None or len(best[1]) < 4:
        raise PaintError('could not find the color palette next to the canvas')
    area, keep, tw, th = best
    x0 = min(t['x'] - t['w'] / 2 for t in keep) - 0.35 * tw + area[0]
    x1 = max(t['x'] + t['w'] / 2 for t in keep) + 0.35 * tw + area[0]
    y0 = min(t['y'] - t['h'] / 2 for t in keep) - 0.9 * th + area[1]
    y1 = max(t['y'] + t['h'] / 2 for t in keep) + 0.9 * th + area[1]
    return [int(max(area[0], x0)), int(max(0, y0)), int(min(area[2], x1)), int(min(sh, y1))], len(keep)


def apply_h(hm, x, y):
    p = hm @ np.array([x, y, 1.0])
    return p[0] / p[2], p[1] / p[2]


class CanvasMap:
    def __init__(self, corners, gw, gh):
        self.gw, self.gh = gw, gh
        src = [(0.5, 0.5), (gw - 0.5, 0.5), (0.5, gh - 0.5), (gw - 0.5, gh - 0.5)]
        self.h = fit_h(src, corners)
        self.hi = fit_h(corners, src)

    def cell(self, i, j):
        return apply_h(self.h, i + 0.5, j + 0.5)

    def contains(self, x, y, pad=0.6):
        u, v = apply_h(self.hi, x, y)
        return -pad <= u <= self.gw + pad and -pad <= v <= self.gh + pad

    def all_centers(self):
        jj, ii = np.mgrid[0:self.gh, 0:self.gw]
        pts = np.stack([ii + 0.5, jj + 0.5, np.ones_like(ii, float)], -1) @ self.h.T
        return pts[..., 0] / pts[..., 2], pts[..., 1] / pts[..., 2]

    def outline(self):
        return [apply_h(self.h, u, v) for u, v in
                ((0, 0), (self.gw, 0), (self.gw, self.gh), (0, self.gh))]


def snap_to_cell(gray, x, y, s):
    """Move a hand-picked point to the exact center of the tile under it, using
    the darker gaps between tiles."""
    r = int(round(1.6 * s))
    xi, yi = int(round(x)), int(round(y))
    win = gray[yi - r:yi + r + 1, xi - r:xi + r + 1].astype(float)
    if win.shape != (2 * r + 1, 2 * r + 1):
        return x, y
    band = max(1, int(s * 0.3))

    def center(profile):
        p = np.convolve(profile, np.ones(3) / 3, 'same')
        med = np.median(p)
        mins = [i for i in range(1, len(p) - 1)
                if p[i] <= p[i - 1] and p[i] <= p[i + 1] and p[i] < med - 2]
        left = [m for m in mins if m < r]
        right = [m for m in mins if m > r]
        if not left or not right:
            return None
        a, b = max(left), min(right)
        if not (0.6 * s <= b - a <= 1.5 * s):
            return None
        return (a + b) / 2

    cx = center(win[r - band:r + band + 1].mean(0))
    cy = center(win[:, r - band:r + band + 1].mean(1))
    return (xi - r + cx if cx is not None else x,
            yi - r + cy if cy is not None else y)


# --------------------------------------------------------------------------
# Palette swatch detection
# --------------------------------------------------------------------------
def find_swatches(rgb, step=2, tol=22, whole_only=True):
    """Find solid (possibly shaded) color tiles in an image of the palette.
    Tiles are separated by outlines/gaps, so we mark strong edges, seal small
    gaps, and keep the square-ish regions in between."""
    a = rgb[::step, ::step].astype(np.int16)
    h, w, _ = a.shape
    if h < 6 or w < 6:
        return []
    edge = np.zeros((h, w), bool)
    dx = np.abs(a[:, 2:] - a[:, :-2]).max(2) > tol
    dy = np.abs(a[2:] - a[:-2]).max(2) > tol
    edge[:, 1:-1] |= dx
    edge[1:-1] |= dy
    grown = edge.copy()
    grown[1:] |= edge[:-1]
    grown[:-1] |= edge[1:]
    grown[:, 1:] |= edge[:, :-1]
    grown[:, :-1] |= edge[:, 1:]
    free = ~grown
    lab = np.full((h, w), -1, np.int32)
    cand = []
    n = 0
    for sy in range(h):
        for sx in range(w):
            if not free[sy, sx] or lab[sy, sx] >= 0:
                continue
            lab[sy, sx] = n
            stack = [(sy, sx)]
            ys, xs = [], []
            while stack:
                y, x = stack.pop()
                ys.append(y)
                xs.append(x)
                for ny, nx in ((y, x + 1), (y, x - 1), (y + 1, x), (y - 1, x)):
                    if 0 <= ny < h and 0 <= nx < w and free[ny, nx] and lab[ny, nx] < 0:
                        lab[ny, nx] = n
                        stack.append((ny, nx))
            n += 1
            if len(ys) < 30:
                continue
            ys = np.array(ys)
            xs = np.array(xs)
            y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
            bw, bh = (x1 - x0 + 1), (y1 - y0 + 1)
            if bw * step < 14 or bh * step < 14:
                continue
            if not (0.6 <= bw / bh <= 1.7):
                continue
            if len(ys) / (bw * bh) < 0.6:
                continue
            if x0 <= 1 or y0 <= 1 or x1 >= w - 2 or y1 >= h - 2:
                continue
            if bw > 0.6 * w or bh > 0.45 * h:
                continue
            px = a[ys, xs]
            col = np.median(px, axis=0)
            low = px[ys >= y0 + 0.6 * bh]          # lower part: closest to the painted color
            paint = np.median(low, axis=0) if len(low) else col
            cand.append({'rgb': [int(v) for v in col], 'paint_hint': [int(v) for v in paint],
                         'x': float((x0 + x1 + 1) / 2 * step), 'y': float((y0 + y1 + 1) / 2 * step),
                         'w': float(bw * step), 'h': float(bh * step), 'area': len(ys)})
    if not cand:
        return []
    if not whole_only:
        return cand
    # keep only whole tiles: a tile cut off by the scroll edge is smaller and
    # its color is not representative
    mw = float(np.median([c['w'] for c in cand]))
    mh = float(np.median([c['h'] for c in cand]))
    return [c for c in cand if c['w'] >= 0.85 * mw and c['h'] >= 0.85 * mh]


# Palette tiles are drawn shaded and paler than the paint on the canvas.
# This correction (fitted on measured Make Cards swatches vs painted cells)
# turns a tile's lower-half color into the color it paints.
SWATCH_TO_PAINT = np.array([[1.53, -0.064, -0.017],
                            [-0.115, 1.474, -0.105],
                            [-0.086, 0.033, 1.53],
                            [-37.781, -53.984, -55.852]])


def estimate_paint_colors(swatches, snap=12.0):
    """Painted color for each scanned swatch: use the built-in Make Cards
    palette when the swatch matches one of its tiles (one-to-one), otherwise
    predict it from the tile's shading."""
    known_sw = np.array([s for s, _ in BUILTIN_PALETTE], float)
    known_paint = np.array([p for _, p in BUILTIN_PALETTE], float)
    if not swatches:
        return []
    sw = np.array([s['rgb'] for s in swatches], float)
    d = np.sqrt(((sw[:, None, :] - known_sw[None]) ** 2).sum(-1))
    out = [None] * len(swatches)
    used = set()
    for flat in np.argsort(d, axis=None):
        i, k = divmod(int(flat), len(known_sw))
        if d[i, k] > 28:
            break
        if out[i] is None and k not in used:
            out[i] = [int(v) for v in known_paint[k]]
            used.add(k)
    for i, s in enumerate(swatches):
        if out[i] is not None:
            continue
        hint = np.array(s.get('paint_hint', s['rgb']), float)
        pred = np.clip(np.append(hint, 1.0) @ SWATCH_TO_PAINT, 0, 255)
        dk = np.sqrt(((rgb2lab(pred) - rgb2lab(known_paint)) ** 2).sum(1))
        for k in np.argsort(dk):
            if dk[k] <= snap and int(k) not in used:
                used.add(int(k))
                out[i] = [int(v) for v in known_paint[k]]
                break
        if out[i] is None:
            out[i] = [int(v) for v in pred.round()]
    return out


# --------------------------------------------------------------------------
# Windows input / screen
# --------------------------------------------------------------------------
_GRAB_HOOK = None


class Stop(Exception):
    pass


class PaintError(Exception):
    pass


def grab(bbox=None):
    if _GRAB_HOOK:
        return _GRAB_HOOK(bbox)
    from PIL import ImageGrab
    box = tuple(int(round(v)) for v in bbox) if bbox else None
    return np.asarray(ImageGrab.grab(bbox=box).convert('RGB'))


if IS_WIN:
    import ctypes
    from ctypes import wintypes

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

    user32 = ctypes.windll.user32
    ULONG_PTR = ctypes.c_size_t

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [('dx', wintypes.LONG), ('dy', wintypes.LONG), ('mouseData', wintypes.DWORD),
                    ('dwFlags', wintypes.DWORD), ('time', wintypes.DWORD), ('dwExtraInfo', ULONG_PTR)]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [('wVk', wintypes.WORD), ('wScan', wintypes.WORD), ('dwFlags', wintypes.DWORD),
                    ('time', wintypes.DWORD), ('dwExtraInfo', ULONG_PTR)]

    class _INPUTUNION(ctypes.Union):
        _fields_ = [('mi', MOUSEINPUT), ('ki', KEYBDINPUT)]

    class INPUT(ctypes.Structure):
        _fields_ = [('type', wintypes.DWORD), ('u', _INPUTUNION)]

    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.FindWindowW.restype = wintypes.HWND

    def _send_mouse(flags, dx=0, dy=0, data=0):
        inp = INPUT(type=0)
        inp.u.mi = MOUSEINPUT(dx, dy, data & 0xFFFFFFFF, flags, 0, 0)
        user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))


class WinIO:
    """All coordinates are screenshot pixels. If Windows display scaling makes
    the cursor report different units than screenshots, convert between them."""
    def __init__(self):
        from PIL import ImageGrab
        self.sw, self.sh = ImageGrab.grab().size
        lw, lh = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
        self.scale = self.sw / max(1, lw)
        self.info = 'screen %dx%d, cursor units %dx%d (scale %.2f)' % (self.sw, self.sh, lw, lh, self.scale)

    def move(self, x, y):
        nx = int(round(x * 65535 / max(1, self.sw - 1)))
        ny = int(round(y * 65535 / max(1, self.sh - 1)))
        _send_mouse(0x0001 | 0x8000, nx, ny)

    def down(self):
        _send_mouse(0x0002)

    def up(self):
        _send_mouse(0x0004)

    def wheel(self, notches):
        d = 120 if notches > 0 else -120
        for _ in range(abs(int(notches))):
            _send_mouse(0x0800, data=d)
            time.sleep(0.025)

    def cursor(self):
        pt = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(pt))
        return int(round(pt.x * self.scale)), int(round(pt.y * self.scale))

    def key(self, vk):
        return bool(user32.GetAsyncKeyState(vk) & 0x8000)

    def fg_title(self):
        h = user32.GetForegroundWindow()
        n = user32.GetWindowTextLengthW(h)
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(h, buf, n + 1)
        return buf.value

    def roblox_active(self):
        return 'roblox' in self.fg_title().lower()

    def focus_roblox(self):
        h = user32.FindWindowW(None, 'Roblox')
        if not h:
            return False
        if user32.IsIconic(h):
            user32.ShowWindow(h, 9)
        user32.SetForegroundWindow(h)
        return True


# --------------------------------------------------------------------------
# The painter
# --------------------------------------------------------------------------
class Painter:
    def __init__(self, io, settings, log, hud):
        self.io, self.s, self.log, self.hud = io, settings, log, hud
        self.speed = float(settings.get('speed', 1.0))
        self.last_pos = None
        self.cur_step = None
        self.last_cell = None
        self.canvas = None
        if settings.get('corners'):
            self.canvas = CanvasMap(settings['corners'], settings['grid_w'], settings['grid_h'])

    # ---- safety -----------------------------------------------------------
    def allowed(self, x, y):
        if self.canvas is not None and self.canvas.contains(x, y):
            return True
        r = self.s.get('palette_region')
        return bool(r) and r[0] - 4 <= x <= r[2] + 4 and r[1] - 4 <= y <= r[3] + 4

    def guard(self):
        if self.io.key(VK_F8):
            raise Stop('F8 pressed')
        if self.last_pos is not None:
            cx, cy = self.io.cursor()
            if abs(cx - self.last_pos[0]) > 40 or abs(cy - self.last_pos[1]) > 40:
                raise Stop('the mouse was moved by hand')
        if not self.io.roblox_active():
            raise Stop('Roblox is not the active window')

    def move(self, x, y):
        if not self.allowed(x, y):
            raise PaintError('blocked an unsafe mouse move to (%d, %d)' % (x, y))
        self.guard()
        self.io.move(x, y)
        self.last_pos = (x, y)

    def wait(self, t):
        end = time.time() + t / max(self.speed, 0.1)
        while True:
            if self.io.key(VK_F8):
                raise Stop('F8 pressed')
            left = end - time.time()
            if left <= 0:
                return
            time.sleep(min(0.02, left))

    def wait_key(self, vk):
        while True:
            if self.io.key(VK_F8):
                raise Stop('cancelled with F8')
            if self.io.key(vk):
                while self.io.key(vk):
                    time.sleep(0.02)
                return
            time.sleep(0.02)

    def ensure_roblox(self):
        self.io.focus_roblox()
        t0 = time.time()
        while not self.io.roblox_active():
            self.hud('Click on the Roblox window (Alt+Tab) to start.   F8 = cancel')
            if self.io.key(VK_F8):
                raise Stop('cancelled with F8')
            if time.time() - t0 > 90:
                raise Stop('Roblox never became the active window')
            time.sleep(0.1)
        for n in (3, 2, 1):
            self.hud('Starting in %d...   Hands off the mouse.   F8 = stop' % n)
            end = time.time() + 1
            while time.time() < end:
                if self.io.key(VK_F8):
                    raise Stop('cancelled with F8')
                time.sleep(0.02)
        self.last_pos = None

    def park(self):
        """Rest the cursor on the top-right canvas cell (never paints without a click)."""
        x, y = self.canvas.cell(self.s['grid_w'] - 1, 0)
        self.move(x, y)

    # ---- painting ---------------------------------------------------------
    def stroke(self, row, c0, c1):
        cols = list(range(c0, c1 + 1, 3))
        if cols[-1] != c1:
            cols.append(c1)
        pts = [self.canvas.cell(c, row) for c in cols]
        x0, y0 = pts[0]
        self.move(x0 - 1, y0)
        self.wait(0.08)
        self.move(x0, y0)
        self.wait(0.15)
        self.guard()
        self.io.down()
        try:
            self.wait(0.04)
            for x, y in pts[1:]:
                self.move(x, y)
                self.wait(0.03)
            xe, ye = pts[-1]
            self.move(xe, ye + 1)
            self.wait(0.04)
            self.move(xe, ye)
            self.wait(0.07)
        finally:
            self.io.up()
        self.last_cell = (row, c1)

    def scroll_to_top(self):
        r = self.s['palette_region']
        sx, sy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
        self.move(sx - 2, sy)
        self.wait(0.1)
        self.move(sx, sy)
        self.wait(0.2)
        self.io.wheel(SCROLL_TOP_NOTCHES)
        self.wait(0.6)

    def scroll_down(self, n):
        if n <= 0:
            return
        r = self.s['palette_region']
        sx, sy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
        self.move(sx, sy)
        self.wait(0.15)
        self.io.wheel(-n)
        self.wait(0.8)

    def goto_step(self, step):
        if self.cur_step == step:
            return
        self.scroll_to_top()
        self.scroll_down(step)
        self.cur_step = step
        self.park()
        self.wait(0.25)

    def find_color(self, k):
        e = self.s['palette'][k]
        r = self.s['palette_region']
        for st in (e['step'], e['step'] - 1, e['step'] + 1, e['step'] - 2, e['step'] + 2):
            if st < 0:
                continue
            self.goto_step(st)
            best = None
            for sw in find_swatches(grab(r)):
                if not (0.8 * e['w'] <= sw['w'] <= 1.25 * e['w'] and 0.8 * e['h'] <= sw['h'] <= 1.25 * e['h']):
                    continue
                d = rgb_dist(sw['rgb'], e['rgb'])
                if d < 40 and (best is None or d < best[0]):
                    best = (d, sw)
            if best:
                return r[0] + best[1]['x'], r[1] + best[1]['y']
        raise PaintError('could not find palette color #%d %s on screen' % (k + 1, e['rgb']))

    def select_color(self, k):
        x, y = self.find_color(k)
        self.move(x - 2, y)
        self.wait(0.15)
        self.move(x, y)
        self.wait(0.3)
        self.guard()
        self.io.down()
        try:
            self.wait(0.06)
        finally:
            self.io.up()
        self.wait(0.4)

    def read_cell(self, row, col):
        x, y = self.canvas.cell(col, row)
        img = grab((x - 4, y - 4, x + 5, y + 5))
        return np.median(img[3:6, 3:6].reshape(-1, 3), axis=0)

    def learn_paint(self, k, row, col):
        """Right after the first stroke of a color, read what it really painted."""
        e = self.s['palette'][k]
        if e.get('learned'):
            return True
        self.park()
        self.wait(0.35)
        got = self.read_cell(row, col)
        blank = self.s.get('blank_rgb', DEFAULT_BLANK)
        others = [o['paint'] for j, o in enumerate(self.s['palette']) if j != k and o.get('learned')]
        if rgb_dist(got, blank) < 18 or any(rgb_dist(got, o) < 15 for o in others):
            return False   # stroke may not have landed; try again on the next stroke
        e['paint'] = [int(round(v)) for v in got]
        e['learned'] = True
        self.log('Color %d paints %s' % (k + 1, e['paint']))
        return True

    def paint_strokes(self, strokes, start=0, progress=None):
        cur = None
        total = len(strokes)
        pending = None
        for n in range(start, total):
            k, row, c0, c1 = strokes[n]
            if k != cur:
                self.hud('Painting %d / %d  -  switching to color %d   (F8 = stop)' % (n, total, k + 1))
                self.select_color(k)
                cur = k
                pending = k if not self.s['palette'][k].get('learned') else None
            self.stroke(row, c0, c1)
            if pending is not None and self.learn_paint(k, row, (c0 + c1) // 2):
                pending = None
            if progress:
                progress(n + 1, total)
            if n % 20 == 0:
                self.hud('Painting %d / %d   (F8 = stop)' % (n + 1, total))

    # ---- reading the canvas -------------------------------------------------
    def sample_cells(self, shot):
        xs, ys = self.canvas.all_centers()
        xi = np.clip(np.round(xs).astype(int), 1, shot.shape[1] - 2)
        yi = np.clip(np.round(ys).astype(int), 1, shot.shape[0] - 2)
        stack = [shot[yi + dy, xi + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        # median, not mean: a sample point near a tile edge must not blend in the gap color
        return np.median(np.stack(stack, 0), axis=0)

    def measure_blank(self):
        self.park()
        self.wait(0.3)
        obs = self.sample_cells(grab())
        self.s['blank_rgb'] = [int(v) for v in np.median(obs.reshape(-1, 3), axis=0)]
        self.log('Blank canvas color measured: %s' % self.s['blank_rgb'])

    def check_and_fix(self, design, passes=3):
        m = int(self.s['margin'])
        h, w = design.shape
        pal = [e.get('paint', e['rgb']) for e in self.s['palette']]
        order = color_order(design)
        for p in range(passes + 1):
            self.park()
            self.wait(0.6)
            obs = self.sample_cells(grab())[m:m + h, m:m + w]
            refs = [list(c) for c in pal]
            # adapt a reference color when the canvas draws it a bit differently than its swatch
            for k in order:
                cells = obs[design == k]
                med = np.median(cells, axis=0)
                if len(cells) >= 8 and rgb_dist(med, refs[k]) > 15 and \
                        all(rgb_dist(med, pal[j]) > 25 for j in range(len(pal)) if j != k):
                    refs[k] = [float(v) for v in med]
                    if p == 0:   # remember the real painted color for next time
                        self.s['palette'][k]['paint'] = [int(v) for v in med]
                        self.log('Learned the painted color of palette color %d: %s' %
                                 (k + 1, self.s['palette'][k]['paint']))
            classes = refs + [self.s.get('blank_rgb', DEFAULT_BLANK)]
            got = nearest(rgb2lab(obs), rgb2lab(np.array(classes)))
            wrong = np.argwhere(got != design)
            skipped = 0
            if self.last_cell is not None:
                lr, lc = self.last_cell
                keep = []
                for r, c in wrong:
                    if abs(r + m - lr) <= 2 and abs(c + m - lc) <= 2:
                        skipped += 1
                    else:
                        keep.append((r, c))
                wrong = keep
            self.log('Check %d: %d cells need fixing%s' %
                     (p + 1, len(wrong), ' (%d under the cursor ring skipped)' % skipped if skipped else ''))
            if not len(wrong) or p == passes:
                return len(wrong)
            if len(wrong) > 0.15 * h * w:
                raise PaintError('%d cells look wrong - that is too many to be paint misses. '
                                 'Re-check the calibration (Show calibration) before fixing.' % len(wrong))
            by_color = {}
            for r, c in wrong:
                by_color.setdefault(int(design[r, c]), set()).add((int(r) + m, int(c) + m))
            self.paint_strokes(runs_from_cells(by_color, order))
        return 0

    # ---- calibration ----------------------------------------------------------
    def calibrate_canvas(self):
        names = ['TOP-LEFT', 'TOP-RIGHT', 'BOTTOM-LEFT', 'BOTTOM-RIGHT']
        pts = []
        for nm in names:
            self.hud('Hover the CENTER of the %s corner cell of the canvas, then press F6.   F8 = cancel' % nm)
            self.wait_key(VK_F6)
            pts.append(self.io.cursor())
            self.log('%s corner: %s' % (nm, pts[-1]))
        gw, gh = self.s['grid_w'], self.s['grid_h']
        s = (rgb_dist(pts[0], pts[1]) / (gw - 1) + rgb_dist(pts[2], pts[3]) / (gw - 1)) / 2
        if s < 3:
            raise PaintError('the corners are too close together - hover the four outer corner cells')
        gray = grab().astype(float).mean(2)
        refined, used = refine_corners(gray, [list(p) for p in pts], self.s['grid_w'], self.s['grid_h'])
        moved = max(rgb_dist(a, b) for a, b in zip(pts, refined))
        self.log('Fine-tuned the corners using %d tiles (moved up to %.1f px).' % (used, moved))
        self.s['corners'] = refined
        self.canvas = CanvasMap(refined, gw, gh)

    def stable_grab(self, region, tries=6):
        """Grab the palette once it has stopped moving (scrolling is animated)."""
        prev = grab(region).astype(np.int16)
        for _ in range(tries):
            self.wait(0.2)
            cur = grab(region).astype(np.int16)
            if np.abs(cur - prev).mean() < 1.5:
                return cur.astype(np.uint8)
            prev = cur
        return prev.astype(np.uint8)

    def scan_palette(self, region):
        """Scroll the palette list from top to bottom, one notch at a time, and
        record where each Make Cards color tile is. Only tiles that match the
        game's known colors are accepted, so other UI can never sneak in."""
        self.hud('Scanning the palette...   Hands off the mouse.   F8 = cancel')
        known_sw = np.array([sw for sw, _ in BUILTIN_PALETTE], float)
        found = {}
        self.scan_views = []
        self.cur_step = None
        self.goto_step(0)
        step = 0
        img = self.stable_grab(region)
        self.scan_steps = 1
        while True:
            sws = find_swatches(img)
            new = 0
            for sw in sws:
                d = np.sqrt(((known_sw - np.array(sw['rgb'], float)) ** 2).sum(1))
                k = int(d.argmin())
                if d[k] > 28 or k in found:
                    continue
                found[k] = {'rgb': sw['rgb'], 'paint_hint': sw['paint_hint'], 'step': step,
                            'x': sw['x'], 'y': sw['y'], 'w': sw['w'], 'h': sw['h'], 'known': k}
                new += 1
                self.log('  color %d: rgb%s (scroll %d)' % (len(found), tuple(sw['rgb']), step))
            if new:
                self.scan_views.append((img, sws))
            if len(found) == len(BUILTIN_PALETTE) or step >= 60:
                break
            # next notch; if the list does not move, try a few more times
            # before deciding we reached the bottom
            moved = False
            for attempt in range(5):
                self.scroll_down(1)
                self.park()
                nxt = self.stable_grab(region)
                if np.abs(nxt.astype(np.int16) - img.astype(np.int16)).mean() >= 1.0:
                    moved = True
                    break
            if not moved:
                break
            step += 1
            self.cur_step = step
            self.scan_steps = step + 1
            img = nxt
        if len(found) < 4:
            raise PaintError('found only %d colors - is the palette list visible next to the canvas?' % len(found))
        return [found[k] for k in sorted(found, key=lambda k: (found[k]['step'], found[k]['y'], found[k]['x']))]

    def locate_palette(self, pt):
        """Find the scrollable palette column around the tile the user pointed at."""
        outline = self.canvas.outline()
        cx0 = min(p[0] for p in outline)
        cx1 = max(p[0] for p in outline)
        sw, sh = self.io.sw, self.io.sh
        if pt[0] > cx1:
            area = [int(cx1) + 8, 0, sw, sh]
        elif pt[0] < cx0:
            area = [0, 0, int(cx0) - 8, sh]
        else:
            raise PaintError('that point is on the canvas - hover a color tile in the palette list')
        tiles = find_swatches(grab(area), whole_only=False)
        if not tiles:
            raise PaintError('no color tiles found next to the canvas')
        px, py = pt[0] - area[0], pt[1] - area[1]
        seed = min(tiles, key=lambda t: abs(t['x'] - px) + 0.25 * abs(t['y'] - py))
        tw, th = seed['w'], seed['h']
        keep = [t for t in tiles
                if 0.8 * tw <= t['w'] <= 1.25 * tw and 0.8 * th <= t['h'] <= 1.25 * th
                and abs(t['x'] - seed['x']) <= 3.2 * tw]
        if len(keep) < 3:
            raise PaintError('found only %d palette tiles near that point' % len(keep))
        x0 = min(t['x'] - t['w'] / 2 for t in keep) - 0.35 * tw + area[0]
        x1 = max(t['x'] + t['w'] / 2 for t in keep) + 0.35 * tw + area[0]
        # the list can show a tile lower/higher than any whole one we see now,
        # so leave almost a full tile of room above and below
        y0 = min(t['y'] - t['h'] / 2 for t in keep) - 0.9 * th + area[1]
        y1 = max(t['y'] + t['h'] / 2 for t in keep) + 0.9 * th + area[1]
        region = [int(max(area[0], x0)), int(max(0, y0)), int(min(area[2], x1)), int(min(sh, y1))]
        self.log('Palette list found: %d tiles visible, area %s' % (len(keep), region))
        return region

    def calibrate_palette(self):
        if self.canvas is None:
            raise PaintError('calibrate the canvas corners first')
        self.hud('Hover over ANY color tile in the palette list, then press F6.   F8 = cancel')
        self.wait_key(VK_F6)
        pt = self.io.cursor()
        self.ensure_roblox()
        self.hud('Finding the palette...   Hands off the mouse.   F8 = cancel')
        # scroll the list to the top first, then measure it
        self.s['palette_region'] = [pt[0] - 5, pt[1] - 5, pt[0] + 5, pt[1] + 5]
        self.move(pt[0], pt[1])
        self.wait(0.2)
        self.io.wheel(SCROLL_TOP_NOTCHES)
        self.wait(0.8)
        self.park()
        self.wait(0.3)
        region = self.locate_palette(pt)
        self.s['palette_region'] = region
        self.cur_step = 0
        found = self.scan_palette(region)
        found = finalize_palette(found)
        self.s['palette'] = found
        self.log('Palette calibrated: %d colors (the game has about %d).' % (len(found), len(BUILTIN_PALETTE)))
        if self.scan_steps <= 2:
            self.log('The palette list did not scroll, so only the visible colors were found. '
                     'Click once on the Roblox window title bar, then run "Color palette" again.')
        elif len(found) < len(BUILTIN_PALETTE) - 6:
            self.log('Some colors were missed - check the scan picture (every tile should have a box).')


def calibration_image(shot, s):
    img = Image.fromarray(shot).copy()
    d = ImageDraw.Draw(img)
    boxes = []
    if s.get('corners'):
        cm = CanvasMap(s['corners'], s['grid_w'], s['grid_h'])
        xs, ys = cm.all_centers()
        for x, y in zip(xs.ravel(), ys.ravel()):
            d.rectangle([x - 1, y - 1, x + 1, y + 1], fill=(255, 0, 255))
        poly = cm.outline()
        d.line(poly + [poly[0]], fill=(0, 255, 255), width=2)
        for x, y in s['corners']:
            d.ellipse([x - 6, y - 6, x + 6, y + 6], outline=(0, 255, 255), width=2)
        boxes += poly
    r = s.get('palette_region')
    if r:
        d.rectangle(r, outline=(255, 255, 0), width=2)
        boxes += [(r[0], r[1]), (r[2], r[3])]
    if not boxes:
        return img
    x0 = max(0, int(min(p[0] for p in boxes)) - 30)
    y0 = max(0, int(min(p[1] for p in boxes)) - 30)
    x1 = min(img.width, int(max(p[0] for p in boxes)) + 30)
    y1 = min(img.height, int(max(p[1] for p in boxes)) + 30)
    return img.crop((x0, y0, x1, y1))


def finalize_palette(found):
    for e, paint in zip(found, estimate_paint_colors(found)):
        e['paint'] = BUILTIN_PALETTE[e['known']][1] if 'known' in e else paint
    uniq = []
    for e in found:
        if all(rgb_dist(e['paint'], u['paint']) > 8 for u in uniq):
            uniq.append(e)
    return uniq


def scan_debug_image(views, found):
    """Every palette view the scan saw, with a box on each tile it recognized,
    plus a strip of the colors it will paint with."""
    if not views:
        return None
    tiles = []
    for img, sws in views:
        im = Image.fromarray(img).copy()
        d = ImageDraw.Draw(im)
        for s in sws:
            d.rectangle([s['x'] - s['w'] / 2, s['y'] - s['h'] / 2, s['x'] + s['w'] / 2, s['y'] + s['h'] / 2],
                        outline=(255, 0, 255), width=3)
        tiles.append(im)
    h = max(t.height for t in tiles)
    w = sum(t.width + 6 for t in tiles)
    sheet = Image.new('RGB', (max(w, 40 * len(found)), h + 50), (30, 30, 30))
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0))
        x += t.width + 6
    d = ImageDraw.Draw(sheet)
    cw = sheet.width / max(1, len(found))
    for i, e in enumerate(found):
        d.rectangle([i * cw, h + 8, (i + 1) * cw - 2, h + 48], fill=tuple(e.get('paint', e['rgb'])))
    return sheet


def render_preview(idx, pal_rgb, gw, gh, margin, blank, cell=5):
    full = np.zeros((gh, gw, 3), np.uint8)
    full[:] = blank
    pal = np.array(pal_rgb, np.uint8)
    h, w = idx.shape
    full[margin:margin + h, margin:margin + w] = pal[idx]
    big = np.repeat(np.repeat(full, cell, 0), cell, 1)
    if cell >= 4:
        big[::cell, :] = (big[::cell, :] * 0.75).astype(np.uint8)
        big[:, ::cell] = (big[:, ::cell] * 0.75).astype(np.uint8)
    return Image.fromarray(big)


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
def load_settings():
    s = dict(DEFAULT_SETTINGS)
    try:
        with open(SETTINGS_PATH) as f:
            s.update(json.load(f))
    except Exception:
        pass
    pal = s.get('palette')
    if pal and (len(pal) < 12 or any('paint' not in e for e in pal)):
        s['palette'] = None      # saved by an older version or an incomplete scan: redo it
    return s


def save_settings(s):
    try:
        with open(SETTINGS_PATH, 'w') as f:
            json.dump(s, f, indent=1)
    except Exception:
        pass


# --------------------------------------------------------------------------
# Auto-update
# --------------------------------------------------------------------------
def _vtuple(v):
    try:
        return tuple(int(p) for p in v.strip().split('.'))
    except Exception:
        return (0,)


def self_update(files=None):
    """Download a newer version if one is published. Never breaks the current
    copy: the new file must download fully and compile before it replaces it."""
    import urllib.request
    if not load_settings().get('auto_update', True):
        print('Auto-update is off.')
        return False
    files_wanted = files or UPDATE_FILES
    stamp = int(time.time())

    def fetch(name):
        req = urllib.request.Request(UPDATE_BASE + name + '?t=%d' % stamp,
                                     headers={'Cache-Control': 'no-cache', 'User-Agent': 'CardPainter'})
        with urllib.request.urlopen(req, timeout=8) as r:
            return r.read()

    try:
        latest = fetch('version.txt').decode('utf-8').strip()
    except Exception as e:
        print('Update check skipped (%s).' % e.__class__.__name__)
        return False
    if _vtuple(latest) <= _vtuple(VERSION):
        print('Card Painter %s is up to date.' % VERSION)
        return False
    print('Updating Card Painter %s -> %s ...' % (VERSION, latest))
    try:
        files = {name: fetch(name) for name in files_wanted}
        for name, data in files.items():
            if name.endswith('.py'):
                compile(data, name, 'exec')
        if ("VERSION = '%s'" % latest).encode() not in files['card_painter.py']:
            raise ValueError('version mismatch in downloaded file')
    except Exception as e:
        print('Update failed, keeping the current version (%s).' % e)
        return False
    here = os.path.join(APP_DIR, 'card_painter.py')
    try:
        with open(here, 'rb') as f:
            old = f.read()
        with open(os.path.join(APP_DIR, 'card_painter_backup.py'), 'wb') as f:
            f.write(old)
        for name, data in files.items():
            tmp = os.path.join(APP_DIR, name + '.new')
            with open(tmp, 'wb') as f:
                f.write(data)
            os.replace(tmp, os.path.join(APP_DIR, name))
        print('Updated to %s.' % latest)
        return True
    except Exception as e:
        print('Update failed while saving (%s).' % e)
        return False


# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------
def main():
    if '--update' in sys.argv:
        self_update()
        return
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from PIL import ImageTk

    class App:
        def __init__(self, root):
            self.root = root
            root.title('Card Painter %s - Make Cards' % VERSION)
            self.s = load_settings()
            self.io = WinIO() if IS_WIN else None
            self.q = queue.Queue()
            self.busy = False
            self.src = None
            self.src_path = None
            self.design = None
            self.strokes = None
            self.done_n = 0
            self._tk_imgs = []

            main = ttk.Frame(root, padding=8)
            main.grid(sticky='nsew')
            left = ttk.Frame(main)
            left.grid(row=0, column=0, sticky='n')
            right = ttk.Frame(main)
            right.grid(row=0, column=1, sticky='n', padx=(10, 0))

            self.pv = tk.Canvas(left, width=96 * 5, height=64 * 5, bg='#222', highlightthickness=0)
            self.pv.grid(row=0, column=0)
            self.info = ttk.Label(left, text='Open an image to start.')
            self.info.grid(row=1, column=0, sticky='w', pady=(4, 0))
            self.strip = tk.Canvas(left, width=96 * 5, height=22, highlightthickness=0)
            self.strip.grid(row=2, column=0, pady=(4, 0))

            f1 = ttk.LabelFrame(right, text='1. Image', padding=6)
            f1.grid(row=0, column=0, sticky='ew')
            ttk.Button(f1, text='Open image...', command=self.open_image).grid(row=0, column=0, sticky='w')
            ttk.Button(f1, text='Save preview', command=self.save_preview).grid(row=0, column=1, sticky='e')
            self.mode = tk.StringVar(value='fill')
            ttk.Radiobutton(f1, text='Fill card (crop)', value='fill', variable=self.mode,
                            command=self.rebuild).grid(row=1, column=0, sticky='w')
            ttk.Radiobutton(f1, text='Fit whole image', value='fit', variable=self.mode,
                            command=self.rebuild).grid(row=1, column=1, sticky='w')
            self.contrast = tk.DoubleVar(value=1.15)
            self.sat = tk.DoubleVar(value=1.2)
            for r, (lbl, var) in enumerate((('Contrast', self.contrast), ('Saturation', self.sat)), start=2):
                ttk.Label(f1, text=lbl).grid(row=r, column=0, sticky='w')
                ttk.Scale(f1, from_=0.5, to=2.0, variable=var,
                          command=lambda _v: self.rebuild_later()).grid(row=r, column=1, sticky='ew')
            self.dither = tk.BooleanVar(value=False)
            self.cleanup = tk.BooleanVar(value=True)
            ttk.Checkbutton(f1, text='Dither (more shades, noisier)', variable=self.dither,
                            command=self.rebuild).grid(row=4, column=0, columnspan=2, sticky='w')
            ttk.Checkbutton(f1, text='Clean up stray pixels', variable=self.cleanup,
                            command=self.rebuild).grid(row=5, column=0, columnspan=2, sticky='w')
            ttk.Label(f1, text='Border cells').grid(row=6, column=0, sticky='w')
            self.margin = tk.IntVar(value=int(self.s.get('margin', 2)))
            ttk.Spinbox(f1, from_=0, to=6, width=5, textvariable=self.margin,
                        command=self.rebuild).grid(row=6, column=1, sticky='w')

            f2 = ttk.LabelFrame(right, text='2. Calibrate (one time)', padding=6)
            f2.grid(row=1, column=0, sticky='ew', pady=(8, 0))
            ttk.Button(f2, text='Canvas corners', command=self.cal_canvas).grid(row=0, column=0, sticky='ew')
            ttk.Button(f2, text='Color palette', command=self.cal_palette).grid(row=0, column=1, sticky='ew')
            ttk.Button(f2, text='Show calibration', command=self.show_cal).grid(row=1, column=0,
                                                                                 columnspan=2, sticky='ew')
            self.cal_lbl = ttk.Label(f2, text='')
            self.cal_lbl.grid(row=2, column=0, columnspan=2, sticky='w')

            f3 = ttk.LabelFrame(right, text='3. Paint', padding=6)
            f3.grid(row=2, column=0, sticky='ew', pady=(8, 0))
            ttk.Label(f3, text='Speed').grid(row=0, column=0, sticky='w')
            self.speed = tk.DoubleVar(value=float(self.s.get('speed', 1.0)))
            ttk.Scale(f3, from_=0.5, to=2.0, variable=self.speed,
                      command=lambda _v: self.update_info()).grid(row=0, column=1, sticky='ew')
            ttk.Button(f3, text='Paint from start', command=lambda: self.paint(False)).grid(row=1, column=0,
                                                                                           sticky='ew')
            ttk.Button(f3, text='Resume', command=lambda: self.paint(True)).grid(row=1, column=1, sticky='ew')
            ttk.Button(f3, text='Check & fix only', command=self.check_only).grid(row=2, column=0,
                                                                                columnspan=2, sticky='ew')
            self.bar = ttk.Progressbar(f3, length=220, mode='determinate')
            self.bar.grid(row=3, column=0, columnspan=2, pady=(6, 0), sticky='ew')
            ttk.Label(right, text='F8 stops at any time.\nNever clicks DONE - you finish the card.',
                      foreground='#a33').grid(row=3, column=0, sticky='w', pady=(8, 0))

            self.logbox = tk.Text(main, height=9, width=100, state='disabled', wrap='word')
            self.logbox.grid(row=1, column=0, columnspan=2, pady=(8, 0), sticky='ew')

            self.hud_win = tk.Toplevel(root)
            self.hud_win.overrideredirect(True)
            self.hud_win.attributes('-topmost', True)
            self.hud_lbl = tk.Label(self.hud_win, text='', bg='#111', fg='#fff',
                                    font=('Segoe UI', 12, 'bold'), padx=14, pady=8, wraplength=640, width=60)
            self.hud_lbl.pack()
            self.hud_win.withdraw()

            self._rebuild_job = None
            self.update_cal_label()
            self.draw_strip()
            if not IS_WIN:
                self.log('Not running on Windows: painting is disabled (preview still works).')
            else:
                self.log('Display: ' + self.io.info)
            root.after(60, self.poll)

        # ---- helpers --------------------------------------------------------
        def log(self, msg):
            self.logbox.configure(state='normal')
            self.logbox.insert('end', msg + '\n')
            self.logbox.see('end')
            self.logbox.configure(state='disabled')

        def palette_rgb(self):
            if self.s.get('palette'):
                return [e.get('paint', e['rgb']) for e in self.s['palette']]
            return DEFAULT_PALETTE

        def update_cal_label(self):
            parts = ['Canvas: %s' % ('OK' if self.s.get('corners') else 'not set'),
                     'Palette: %s' % ('%d colors' % len(self.s['palette']) if self.s.get('palette')
                                      else 'not set (preview uses default colors)')]
            self.cal_lbl.configure(text='   '.join(parts))

        def draw_strip(self):
            self.strip.delete('all')
            pal = self.palette_rgb()
            wdt = 96 * 5 / max(1, len(pal))
            for i, c in enumerate(pal):
                self.strip.create_rectangle(i * wdt, 0, (i + 1) * wdt, 22, outline='',
                                            fill='#%02x%02x%02x' % tuple(c))

        def show_hud(self, text):
            # Only change the text while it is showing: re-showing the window
            # could take keyboard focus away from Roblox, and Roblox ignores
            # the scroll wheel when it is not the focused window.
            self.hud_lbl.configure(text=text)
            if self.hud_win.state() != 'normal':
                self.hud_win.update_idletasks()
                sw = self.root.winfo_screenwidth()
                self.hud_win.geometry('+%d+%d' % ((sw - 660) // 2, 0))
                self.hud_win.deiconify()

        def poll(self):
            try:
                while True:
                    kind, val = self.q.get_nowait()
                    if kind == 'log':
                        self.log(val)
                    elif kind == 'hud':
                        self.show_hud(val)
                    elif kind == 'progress':
                        self.done_n = val[0]
                        self.bar.configure(maximum=val[1], value=val[0])
                    elif kind == 'error':
                        self.log('ERROR: ' + val)
                        self.root.deiconify()
                        messagebox.showerror('Card Painter', val[-1500:])
                    elif kind == 'image':
                        self.popup_image(val)
                    elif kind == 'done':
                        self.busy = False
                        self.hud_win.withdraw()
                        self.root.deiconify()
                        save_settings(self.s)
                        self.update_cal_label()
                        self.draw_strip()
                        if getattr(self, '_built_with', None) != tuple(map(tuple, self.palette_rgb())):
                            self.rebuild()
            except queue.Empty:
                pass
            self.root.after(60, self.poll)

        def run_job(self, name, fn):
            if self.busy:
                return
            if not IS_WIN:
                messagebox.showinfo('Card Painter', 'This part only works on Windows with Roblox open.')
                return
            self.busy = True
            self.s['speed'] = float(self.speed.get())
            self.s['margin'] = int(self.margin.get())
            self.root.withdraw()
            self.show_hud(name + '...')

            def target():
                q = self.q
                p = Painter(self.io, self.s,
                            log=lambda m: q.put(('log', m)),
                            hud=lambda m: q.put(('hud', m)))
                try:
                    fn(p)
                    q.put(('log', name + ' finished.'))
                except Stop as e:
                    q.put(('log', '%s stopped: %s' % (name, e)))
                except PaintError as e:
                    q.put(('error', '%s: %s' % (name, e)))
                except Exception:
                    q.put(('error', traceback.format_exc()))
                finally:
                    try:
                        self.io.up()
                    except Exception:
                        pass
                    q.put(('done', None))

            threading.Thread(target=target, daemon=True).start()

        # ---- image ------------------------------------------------------------
        def open_image(self):
            path = filedialog.askopenfilename(filetypes=[('Images', '*.png *.jpg *.jpeg *.bmp *.gif *.webp'),
                                                         ('All files', '*.*')])
            if not path:
                return
            try:
                self.src = Image.open(path)
                self.src.load()
            except Exception as e:
                messagebox.showerror('Card Painter', 'Could not open that image:\n%s' % e)
                return
            self.src_path = path
            self.log('Opened %s (%dx%d)' % (os.path.basename(path), *self.src.size))
            self.rebuild()

        def rebuild_later(self):
            if self._rebuild_job:
                self.root.after_cancel(self._rebuild_job)
            self._rebuild_job = self.root.after(250, self.rebuild)

        def rebuild(self):
            self._rebuild_job = None
            if self.src is None:
                return
            try:
                m = max(0, int(self.margin.get()))
            except Exception:
                m = 2
            gw, gh = self.s['grid_w'], self.s['grid_h']
            tw, th = gw - 2 * m, gh - 2 * m
            self.design = image_to_grid(self.src, tw, th, self.palette_rgb(), self.mode.get(),
                                        self.contrast.get(), self.sat.get(), self.dither.get(),
                                        self.cleanup.get())
            self.strokes = plan_strokes(self.design, offset=m)
            self._built_with = tuple(map(tuple, self.palette_rgb()))
            self.done_n = 0
            self.bar.configure(value=0)
            img = render_preview(self.design, self.palette_rgb(), gw, gh, m,
                                 self.s.get('blank_rgb', DEFAULT_BLANK))
            tkimg = ImageTk.PhotoImage(img)
            self._tk_imgs = [tkimg]
            self.pv.configure(width=img.width, height=img.height)
            self.pv.delete('all')
            self.pv.create_image(0, 0, anchor='nw', image=tkimg)
            self.update_info()

        def update_info(self):
            if not self.strokes:
                return
            secs = estimate_seconds(self.strokes, float(self.speed.get()))
            n_col = len(set(int(v) for v in np.unique(self.design)))
            self.info.configure(text='%d colors  -  %d strokes  -  about %d min %02d s to paint' %
                                (n_col, len(self.strokes), secs // 60, secs % 60))

        def save_preview(self):
            if self.design is None:
                return
            m = int(self.margin.get())
            img = render_preview(self.design, self.palette_rgb(), self.s['grid_w'], self.s['grid_h'], m,
                                 self.s.get('blank_rgb', DEFAULT_BLANK), cell=8)
            base = os.path.splitext(self.src_path or os.path.join(APP_DIR, 'card'))[0]
            out = base + '_card_preview.png'
            img.save(out)
            self.log('Saved preview: %s' % out)

        # ---- calibration ------------------------------------------------------
        def cal_canvas(self):
            def job(p):
                p.calibrate_canvas()
                self.q.put(('image', calibration_image(grab(), p.s)))
            self.run_job('Canvas calibration', job)

        def cal_palette(self):
            if not self.s.get('corners'):
                messagebox.showinfo('Card Painter', 'Calibrate the canvas corners first.')
                return

            def job(p):
                p.calibrate_palette()
                p.goto_step(0)
                sheet = scan_debug_image(getattr(p, 'scan_views', []), p.s['palette'])
                if sheet is not None:
                    sheet.save(os.path.join(APP_DIR, 'palette_scan.png'))
                    self.q.put(('image', sheet))
            self.run_job('Palette calibration', job)

        def show_cal(self):
            if not IS_WIN:
                return
            self.root.withdraw()
            self.root.after(400, lambda: (self.popup_image(calibration_image(grab(), self.s)),
                                          self.root.deiconify()))

        def popup_image(self, img):
            top = tk.Toplevel(self.root)
            top.title('Calibration check - dots should sit in the middle of every tile')
            sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
            scale = min(1.0, (sw * 0.85) / img.width, (sh * 0.8) / img.height)
            if scale < 1.0:
                img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
            tkimg = ImageTk.PhotoImage(img)
            lbl = tk.Label(top, image=tkimg)
            lbl.image = tkimg
            lbl.pack()

        # ---- painting -----------------------------------------------------------
        def ready_to_paint(self):
            if self.design is None:
                messagebox.showinfo('Card Painter', 'Open an image first.')
                return False
            if not (self.s.get('corners') and self.s.get('palette')):
                messagebox.showinfo('Card Painter', 'Calibrate the canvas and the palette first.')
                return False
            return True

        def paint(self, resume):
            if not self.ready_to_paint():
                return
            # the plan must use the calibrated palette
            self.rebuild_if_palette_changed()
            start = self.done_n if resume else 0
            if resume and start >= len(self.strokes):
                messagebox.showinfo('Card Painter', 'Already finished. Use "Check & fix only".')
                return
            strokes, design = self.strokes, self.design

            def job(p):
                p.ensure_roblox()
                if start == 0:
                    p.measure_blank()
                p.paint_strokes(strokes, start,
                                progress=lambda n, t: self.q.put(('progress', (n, t))))
                p.hud('Checking the card...')
                left = p.check_and_fix(design)
                p.goto_step(0)
                p.log('Done. %s' % ('The card matches the plan.' if left == 0 else
                                    '%d cells may still be off.' % left))
            self.run_job('Painting', job)

        def check_only(self):
            if not self.ready_to_paint():
                return
            design = self.design

            def job(p):
                p.ensure_roblox()
                p.check_and_fix(design)
            self.run_job('Check & fix', job)

        def rebuild_if_palette_changed(self):
            if getattr(self, '_built_with', None) != tuple(map(tuple, self.palette_rgb())):
                self.rebuild()

    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == '__main__':
    main()
