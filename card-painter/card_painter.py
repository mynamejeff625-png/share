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

VERSION = '1.7.0'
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

# Card types: tiles across x down. Full-art cards paint the whole card face.
CARD_GRIDS = {'normal': (96, 64), 'full': (96, 136)}
CARD_NAMES = {'normal': 'Normal', 'full': 'Full art'}
# calibration that belongs to one card type (kept separately for each type)
CARD_KEYS = ('corners', 'grid_w', 'grid_h', 'blank_rgb', 'blank_grid', 'blocked')

DEFAULT_SETTINGS = {
    'card': 'normal',
    'cards': {},
    'grid_w': 96, 'grid_h': 64, 'margin': 0,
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


def ciede2000(lab1, lab2):
    """Perceptual color difference (CIEDE2000), vectorized. Plain Lab distance
    over-weights lightness and treats all hues alike; this one matches what
    the eye sees much better, especially for saturated colors and skin."""
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    Cm = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cm ** 7 / (Cm ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dL = L2 - L1
    dC = C2p - C1p
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(C1p * C2p == 0, 0, dh)
    dH = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lm = (L1 + L2) / 2
    Cmp = (C1p + C2p) / 2
    hs = h1p + h2p
    hm = np.where(np.abs(h1p - h2p) > 180, np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2), hs / 2)
    hm = np.where(C1p * C2p == 0, hs, hm)
    T = (1 - 0.17 * np.cos(np.radians(hm - 30)) + 0.24 * np.cos(np.radians(2 * hm))
         + 0.32 * np.cos(np.radians(3 * hm + 6)) - 0.20 * np.cos(np.radians(4 * hm - 63)))
    Sl = 1 + 0.015 * (Lm - 50) ** 2 / np.sqrt(20 + (Lm - 50) ** 2)
    Sc = 1 + 0.045 * Cmp
    Sh = 1 + 0.015 * Cmp * T
    Rt = (-2 * np.sqrt(Cmp ** 7 / (Cmp ** 7 + 25.0 ** 7))
          * np.sin(np.radians(60 * np.exp(-((hm - 275) / 25) ** 2))))
    return np.sqrt((dL / Sl) ** 2 + (dC / Sc) ** 2 + (dH / Sh) ** 2 + Rt * (dC / Sc) * (dH / Sh))


_LUT_CACHE = {}


def palette_lut(pal_rgb):
    """32x32x32 table: for every color, the closest palette entry (CIEDE2000).
    Built once per palette (well under a second), then every pixel of a
    picture is matched by a table lookup - fast even on slow laptops."""
    key = tuple(tuple(int(v) for v in c) for c in pal_rgb)
    if key in _LUT_CACHE:
        return _LUT_CACHE[key]
    g = (np.arange(32) * 8 + 4).astype(float)
    grid = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
    lab = rgb2lab(grid)
    plab = rgb2lab(np.array(pal_rgb, float))
    best = np.zeros(len(grid), np.int32)
    bestd = np.full(len(grid), np.inf)
    for k in range(len(plab)):
        d = ciede2000(lab, np.broadcast_to(plab[k], lab.shape))
        better = d < bestd
        best[better] = k
        bestd[better] = d[better]
    lut = best.reshape(32, 32, 32)
    if len(_LUT_CACHE) > 8:
        _LUT_CACHE.clear()
    _LUT_CACHE[key] = lut
    return lut


def lut_map(rgb, lut):
    q = (np.asarray(rgb).astype(np.int32) >> 3)
    return lut[q[..., 0], q[..., 1], q[..., 2]]


def match_exact(rgb, pal_rgb):
    """Closest palette entry (CIEDE2000) for every pixel, computed exactly for
    each distinct color in the picture (drawings have few, so it is fast)."""
    a = np.asarray(rgb).astype(np.int32)
    flat = a.reshape(-1, 3)
    packed = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
    uniq, inv = np.unique(packed, return_inverse=True)
    if len(uniq) > 60000:          # photos: fall back to the fast table
        return lut_map(a, palette_lut(pal_rgb))
    cols = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255], 1).astype(float)
    lab = rgb2lab(cols)
    plab = rgb2lab(np.array(pal_rgb, float))
    best = np.zeros(len(uniq), np.int32)
    bestd = np.full(len(uniq), np.inf)
    for k in range(len(plab)):
        d = ciede2000(lab, np.broadcast_to(plab[k], lab.shape))
        better = d < bestd
        best[better] = k
        bestd[better] = d[better]
    return best[inv].reshape(a.shape[:-1])


def background_mask(arr, tol=18.0):
    """Pixels of a plain background: the colour along the picture's edge,
    flooded inward. Returns None if the edge isn't one plain colour."""
    h, w, _ = arr.shape
    edge = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]]).astype(float)
    bg = np.median(edge, axis=0)
    near_edge = np.sqrt(((edge - bg) ** 2).sum(1)) < tol
    if near_edge.mean() < 0.6:
        return None, None
    similar = np.sqrt(((arr.astype(float) - bg) ** 2).sum(2)) < tol
    mask = np.zeros((h, w), bool)
    mask[0], mask[-1], mask[:, 0], mask[:, -1] = similar[0], similar[-1], similar[:, 0], similar[:, -1]
    for _ in range(h + w):
        grown = _dilate(mask) & similar
        if (grown == mask).all():
            break
        mask = grown
    return mask, bg


def frame_image(img, tw, th, mode):
    """Cut out the part of the picture that goes on the card.
    smart: find the subject (ignoring a plain background), keep ALL of it and
           make it as big as the card allows; fill: crop to fill the card;
           fit: whole picture with a border."""
    img = img.convert('RGB')
    iw, ih = img.size
    card = tw / th
    pad = None
    if mode == 'smart':
        small = img.copy()
        small.thumbnail((200, 200))
        sa = np.asarray(small)
        mask, bg = background_mask(sa)
        if mask is not None and (~mask).any():
            ys, xs = np.nonzero(~mask)
            sx, sy = iw / sa.shape[1], ih / sa.shape[0]
            x0, x1 = xs.min() * sx, (xs.max() + 1) * sx
            y0, y1 = ys.min() * sy, (ys.max() + 1) * sy
            mx, my = (x1 - x0) * 0.04, (y1 - y0) * 0.04
            x0, x1, y0, y1 = x0 - mx, x1 + mx, y0 - my, y1 + my
            pad = tuple(int(v) for v in bg)
        else:
            x0, y0, x1, y1 = 0, 0, iw, ih
            pad = None
        bw, bh = x1 - x0, y1 - y0
        if bw / bh < card:
            # tall subject on a wide card: keep the top (faces) and trim up to
            # 22% off the bottom, so the subject is bigger on the card
            y1 = y0 + max(bw / card, bh * 0.78)
            bh = y1 - y0
        if bw / bh > card:
            nh = bw / card
            cy = (y0 + y1) / 2
            y0, y1 = cy - nh / 2, cy + nh / 2
        else:
            nw = bh * card
            cx = (x0 + x1) / 2
            x0, x1 = cx - nw / 2, cx + nw / 2
        if pad is None:
            # no plain background: keep the box inside the picture (crop a little)
            bw, bh = x1 - x0, y1 - y0
            if bw > iw or bh > ih:
                return frame_image(img, tw, th, 'fill')
            dx = max(0 - x0, 0) - max(x1 - iw, 0)
            dy = max(0 - y0, 0) - max(y1 - ih, 0)
            x0, x1, y0, y1 = x0 + dx, x1 + dx, y0 + dy, y1 + dy
        canvas = Image.new('RGB', (int(round(x1 - x0)), int(round(y1 - y0))), pad or (255, 255, 255))
        canvas.paste(img, (int(round(-x0)), int(round(-y0))))
        return canvas
    if mode == 'fill':
        if iw / ih > card:
            nw = ih * card
            return img.crop((int((iw - nw) / 2), 0, int((iw + nw) / 2), ih))
        nh = iw / card
        return img.crop((0, int((ih - nh) / 2), iw, int((ih + nh) / 2)))
    # fit
    a = np.asarray(img)
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]).mean(0)
    if iw / ih > card:
        W, H = iw, int(round(iw / card))
    else:
        W, H = int(round(ih * card)), ih
    canvas = Image.new('RGB', (W, H), tuple(int(v) for v in edge))
    canvas.paste(img, ((W - iw) // 2, (H - ih) // 2))
    return canvas


def fit_image(img, tw, th, mode):
    return frame_image(img, tw, th, mode).resize((tw, th), Image.LANCZOS, reducing_gap=3.0)


def image_to_grid(img, tw, th, pal_rgb, mode='smart', contrast=1.0, saturation=1.0,
                  dither=False, cleanup=True, blank_rgb=None, crisp=True, outlines=True):
    """Picture -> grid of palette indexes (-1 = leave the cell blank).

    crisp (for drawings, cartoons, pixel art): each card cell looks at a 4x4
    patch of the picture, matches every pixel to the palette, and takes the
    most common color - so flat areas stay flat instead of turning into muddy
    in-between shades, and thin black outlines win their cell when they
    cover enough of it. smooth (photos): average each cell, then match.
    blank_rgb: the empty canvas counts as a free extra "color" (whites and a
    plain background are simply not painted)."""
    img = img.convert('RGB')
    if contrast != 1.0:
        img = ImageEnhance.Contrast(img).enhance(contrast)
    if saturation != 1.0:
        img = ImageEnhance.Color(img).enhance(saturation)
    framed = frame_image(img, tw, th, mode)
    pal = [list(c) for c in pal_rgb]
    blank_idx = None
    if blank_rgb is not None:
        blank_idx = len(pal)
        pal = pal + [list(blank_rgb)]
    if not crisp:
        small = framed.resize((tw, th), Image.LANCZOS, reducing_gap=3.0)
        if dither:
            idx = fs_dither(rgb2lab(np.asarray(small)), rgb2lab(np.asarray(pal, float)))
        else:
            idx = match_exact(np.asarray(small), pal)
    else:
        s = 4
        big = np.asarray(framed.resize((tw * s, th * s), Image.LANCZOS, reducing_gap=3.0))
        cls = match_exact(big, pal)
        K = len(pal)
        blocks = cls.reshape(th, s, tw, s).transpose(0, 2, 1, 3).reshape(th, tw, s * s)
        counts = np.zeros((th, tw, K), np.int32)
        for i in range(s * s):
            np.add.at(counts, (np.arange(th)[:, None], np.arange(tw)[None, :], blocks[:, :, i]), 1)
        idx = counts.argmax(2)
        if outlines:
            lab_big = rgb2lab(big.reshape(-1, 3)).reshape(th * s, tw * s, 3)
            dark = (lab_big[..., 0] < 22).reshape(th, s, tw, s).transpose(0, 2, 1, 3).reshape(th, tw, s * s)
            frac = dark.mean(2)
            pl = rgb2lab(np.array(pal, float))[:, 0]
            dark_cls = np.array([k for k in range(K) if pl[k] < 30])
            if len(dark_cls):
                dc = counts[:, :, dark_cls]
                pick = dark_cls[dc.argmax(2)]
                win = (frac >= 0.3) & (dc.max(2) > 0)
                idx = np.where(win, pick, idx)
    idx = idx.astype(int)
    if cleanup:
        idx = clean_isolated(idx)
    if blank_idx is not None:
        idx[idx == blank_idx] = -1
    return idx


def color_order(idx):
    v = idx[idx >= 0]
    if not v.size:
        return []
    counts = np.bincount(v.ravel())
    return [int(k) for k in np.argsort(-counts, kind='stable') if counts[k] > 0]


def _seg_ids(allowed):
    """Label each straight run of allowed cells along axis 1 with a unique id (0 = not allowed)."""
    a = allowed.astype(np.int32)
    start = a & (1 - np.pad(a, ((0, 0), (1, 0)))[:, :-1])
    ids = np.cumsum(start, axis=1) * a
    return np.where(a > 0, ids + np.arange(a.shape[0])[:, None] * (a.shape[1] + 1), 0)


def _stroke_count(allowed, is_k):
    """Strokes needed for one color: one per run of allowed cells holding the color.
    Returns (count, axis) for the better direction (0 = rows, 1 = columns)."""
    best = None
    for axis in (0, 1):
        al, ik = (allowed, is_k) if axis == 0 else (allowed.T, is_k.T)
        n = len(np.unique(_seg_ids(al)[ik]))
        if best is None or n < best[0]:
            best = (n, axis)
    return best


def _total_strokes(idx, order, masks):
    rem = np.zeros(idx.shape, bool)
    for k in order:
        rem |= masks[k]
    t = 0
    for k in order:
        t += _stroke_count(rem, masks[k])[0]
        rem &= ~masks[k]
    return t


def _greedy_order(idx, masks):
    """Paint first the color that saves the most strokes by going early."""
    left = color_order(idx)
    rem = np.zeros(idx.shape, bool)
    for k in left:
        rem |= masks[k]
    alone = {k: _stroke_count(masks[k], masks[k])[0] for k in left}
    order = []
    while left:
        k = max(left, key=lambda c: alone[c] - _stroke_count(rem, masks[c])[0])
        order.append(k)
        left.remove(k)
        rem &= ~masks[k]
    return order


def _improve_adjacent(idx, order, masks, t_end):
    def cost_at(p, seq):
        allowed = np.zeros(idx.shape, bool)
        for k in seq[p:]:
            allowed |= masks[k]
        return _stroke_count(allowed, masks[seq[p]])[0]
    costs = [cost_at(p, order) for p in range(len(order))]
    improved = True
    while improved and time.time() < t_end:
        improved = False
        for i in range(len(order) - 1):
            trial = order[:i] + [order[i + 1], order[i]] + order[i + 2:]
            c1, c2 = cost_at(i, trial), cost_at(i + 1, trial)
            if c1 + c2 < costs[i] + costs[i + 1]:
                order, costs[i], costs[i + 1] = trial, c1, c2
                improved = True
    return order


def plan_order(idx, time_budget=1.5):
    """Order the colors so the total number of strokes is small."""
    masks = {k: idx == k for k in color_order(idx)}
    t_end = time.time() + time_budget
    cands = [_improve_adjacent(idx, color_order(idx), masks, t_end),
             _improve_adjacent(idx, _greedy_order(idx, masks), masks, t_end)]
    return min(cands, key=lambda o: _total_strokes(idx, o, masks))


def plan_strokes(idx, offset=0, order=None):
    """Layered strokes: a color may run across cells that a later color paints
    over, and each color goes in whichever direction (rows or columns) needs
    fewer strokes. Returns [(color, r0, c0, r1, c1)] in full-grid cells."""
    h, w = idx.shape
    order = order or plan_order(idx)
    remaining = np.zeros(idx.shape, bool)
    for k in order:
        remaining |= idx == k
    strokes = []
    for k in order:
        is_k = idx == k
        _, axis = _stroke_count(remaining, is_k)
        al, ik = (remaining, is_k) if axis == 0 else (remaining.T, is_k.T)
        for line in range(al.shape[0]):
            runs = []
            row, hit = al[line], ik[line]
            x = 0
            n = row.shape[0]
            while x < n:
                if not row[x]:
                    x += 1
                    continue
                x0 = x
                while x < n and row[x]:
                    x += 1
                hits = np.nonzero(hit[x0:x])[0]
                if len(hits):
                    runs.append((x0 + int(hits[0]), x0 + int(hits[-1])))
            if line % 2:
                runs.reverse()
            for a, b in runs:
                if axis == 0:
                    strokes.append((k, line + offset, a + offset, line + offset, b + offset))
                else:
                    strokes.append((k, a + offset, line + offset, b + offset, line + offset))
        remaining &= ~is_k
    return strokes


def runs_from_cells(cells_by_color, order):
    """cells_by_color: {k: set((row, col))} -> row strokes of consecutive cells."""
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
            strokes.append((k, r, c0, r, c1))
            i += 1
    return strokes


def stroke_cells(st):
    k, r0, c0, r1, c1 = st
    if r0 == r1:
        return [(r0, c) for c in range(min(c0, c1), max(c0, c1) + 1)]
    return [(r, c0) for r in range(min(r0, r1), max(r0, r1) + 1)]


SPEED_PRESETS = {'safe': 0.060, 'auto': 0.025, 'turbo': 0.013}


def estimate_seconds(strokes, frame=0.025):
    t = 0.0
    last = None
    for k, r0, c0, r1, c1 in strokes:
        if k != last:
            t += 1.2
            last = k
        t += frame * (6.5 + max(abs(c1 - c0), abs(r1 - r0)) / 8.0)
    return t * 1.08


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


def _gold_mask(shot):
    a = shot.astype(np.int16)
    return (a[..., 0] > 165) & (a[..., 1] > 120) & (a[..., 2] < 110) & (a[..., 0] - a[..., 2] > 90)


def _robust_line(t, v, tol=1.5):
    """Fit v = k0*t + k1 ignoring outliers (icons sitting on the edge)."""
    t = np.asarray(t, float)
    v = np.asarray(v, float)
    keep = np.ones(len(t), bool)
    for _ in range(8):
        k = np.polyfit(t[keep], v[keep], 1)
        res = np.abs(np.polyval(k, t) - v)
        new = res <= max(tol, 2.5 * np.median(res[keep]))
        if (new == keep).all():
            break
        keep = new
    return k, float(keep.mean())


def detect_card_frame(shot, center=None):
    """Find a FULL-ART card: the light painting area inside the gold card frame,
    around the middle of the screen. Returns (quad, quality) where quad is the
    outer edge of the tile area (TL, TR, BL, BR) - the thin dark line just
    inside the gold."""
    h, w = shot.shape[:2]
    cx, cy = center if center else (w // 2, h // 2)
    gold = _gold_mask(shot)
    gray = shot.astype(np.int32).sum(-1)

    def to_gold(line, start, step):
        i, run, n = start, 0, len(line)
        while 0 <= i < n:
            if line[i]:
                run += 1
                if run >= 3:
                    return i - 3 * step          # last pixel before the gold
            else:
                run = 0
            i += step
        return None

    def edge(line_gold, line_gray, start, step):
        e = to_gold(line_gold, start, step)
        if e is None or abs(e - start) < 30:
            return None
        lo, hi = sorted((e + 2 * step, e - 8 * step))
        lo = max(lo, 0)
        seg = line_gray[lo:hi + 1]
        if not len(seg):
            return None
        j = int(np.argmin(seg))
        inside = line_gray[min(start, e):max(start, e)]
        ref = np.median(inside)
        if seg[j] > 0.6 * ref:
            return None                          # no dark outline there
        # middle of the dark line (it is a few pixels wide)
        thr = seg[j] + 0.35 * (ref - seg[j])
        a = b = j
        while a > 0 and seg[a - 1] < thr:
            a -= 1
        while b < len(seg) - 1 and seg[b + 1] < thr:
            b += 1
        wts = np.clip(thr - seg[a:b + 1], 0, None) + 1e-6
        return lo + float((np.arange(a, b + 1) * wts).sum() / wts.sum())

    top = to_gold(gold[:, cx], cy, -1)
    bot = to_gold(gold[:, cx], cy, 1)
    lef = to_gold(gold[cy], cx, -1)
    rig = to_gold(gold[cy], cx, 1)
    if None in (top, bot, lef, rig) or bot - top < 120 or rig - lef < 80:
        raise PaintError('no gold card frame around the middle of the screen')
    H, W = bot - top, rig - lef
    rows = np.linspace(top + 0.1 * H, bot - 0.1 * H, 70).astype(int)
    cols = np.linspace(lef + 0.1 * W, rig - 0.1 * W, 50).astype(int)
    sides = [[(y, edge(gold[y], gray[y], cx, -1)) for y in rows],
             [(y, edge(gold[y], gray[y], cx, 1)) for y in rows],
             [(x, edge(gold[:, x], gray[:, x], cy, -1)) for x in cols],
             [(x, edge(gold[:, x], gray[:, x], cy, 1)) for x in cols]]
    fits = []
    for pts in sides:
        pts = [p for p in pts if p[1] is not None]
        if len(pts) < 10:
            raise PaintError('could not trace the edges of the card')
        fits.append(_robust_line([p[0] for p in pts], [p[1] for p in pts]))
    (kl, ql), (kr, qr), (kt, qt), (kb, qb) = fits

    def meet(kv, kh):            # x = a*y + b   and   y = c*x + d
        a, b = kv
        c, d = kh
        y = (c * b + d) / (1 - a * c)
        return a * y + b, y
    quad = [meet(kl, kt), meet(kr, kt), meet(kl, kb), meet(kr, kb)]
    return [[float(x), float(y)] for x, y in quad], min(ql, qr, qt, qb)


def _quad_profile(gray, hm, axis, f, n):
    t = (np.arange(n) + 0.5) / n
    uv = np.stack([t, np.full(n, f)], 1) if axis == 0 else np.stack([np.full(n, f), t], 1)
    p = np.c_[uv, np.ones(n)] @ hm.T
    x, y = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
    acc = 0
    for d in (-1.0, 0.0, 1.0):
        xx = np.clip(x + (d if axis == 1 else 0), 0, gray.shape[1] - 1.001)
        yy = np.clip(y + (d if axis == 0 else 0), 0, gray.shape[0] - 1.001)
        x0, y0 = xx.astype(int), yy.astype(int)
        fx, fy = xx - x0, yy - y0
        acc = acc + (gray[y0, x0] * (1 - fx) * (1 - fy) + gray[y0, x0 + 1] * fx * (1 - fy) +
                     gray[y0 + 1, x0] * (1 - fx) * fy + gray[y0 + 1, x0 + 1] * fx * fy)
    return t, acc / 3


def measure_cycles(gray, quad, lo=20, hi=260):
    """How many tile widths fit across and down the quad, found from the
    repeating pattern of tile gaps (works when Make Cards' grid button is on).
    Works in card space, so the perspective tilt does not matter.
    Returns [(cycles_across, strength), (cycles_down, strength)]."""
    hm = fit_h([(0, 0), (1, 0), (0, 1), (1, 1)], quad)
    out = []
    for axis in (0, 1):
        n = 4096
        profs = []
        for f in (0.3, 0.45, 0.55, 0.7):
            t, v = _quad_profile(gray, hm, axis, f, n)
            v = v - np.convolve(v, np.ones(65) / 65, 'same')
            profs.append(v)
        cut = slice(80, n - 80)
        tt = t[cut]
        win = np.hanning(len(tt))
        best = (0.0, 0.0)
        spec = []
        for fr in np.arange(lo, hi, 0.5):
            e = np.exp(-2j * np.pi * fr * tt) * win
            a = float(np.median([abs((pv[cut] * e).sum()) for pv in profs]))
            spec.append(a)
            if a > best[0]:
                best = (a, fr)
        fine = best
        for fr in np.arange(best[1] - 0.6, best[1] + 0.6, 0.02):
            e = np.exp(-2j * np.pi * fr * tt) * win
            a = float(np.median([abs((pv[cut] * e).sum()) for pv in profs]))
            if a > fine[0]:
                fine = (a, fr)
        strength = fine[0] / (np.median(spec) + 1e-9)
        out.append((float(fine[1]), float(strength)))
    return out


def corners_from_quad(quad, gw, gh):
    """Centers of the 4 corner cells from the outer edge of the tile area."""
    hm = fit_h([(0, 0), (gw, 0), (0, gh), (gw, gh)], quad)
    return [list(map(float, apply_h(hm, u, v))) for u, v in
            ((0.5, 0.5), (gw - 0.5, 0.5), (0.5, gh - 0.5), (gw - 0.5, gh - 0.5))]


def detect_full_art(shot, log=print):
    """Full-art card found with no help. Returns (corners, gw, gh, note)."""
    quad, quality = detect_card_frame(shot)
    gray = shot.astype(float).mean(2)
    # the inside of a blank full-art card is light and soft-colored
    hm = fit_h([(0, 0), (1, 0), (0, 1), (1, 1)], quad)
    uu, vv = np.meshgrid(np.linspace(0.08, 0.92, 24), np.linspace(0.08, 0.92, 34))
    pts = np.c_[uu.ravel(), vv.ravel(), np.ones(uu.size)] @ hm.T
    xs = np.clip((pts[:, 0] / pts[:, 2]).astype(int), 0, shot.shape[1] - 1)
    ys = np.clip((pts[:, 1] / pts[:, 2]).astype(int), 0, shot.shape[0] - 1)
    px = shot[ys, xs].astype(int)
    light = ((px.min(1) > 120) & (px.max(1) - px.min(1) < 80)).mean()
    wpx = np.hypot(quad[1][0] - quad[0][0], quad[1][1] - quad[0][1])
    hpx = np.hypot(quad[2][0] - quad[0][0], quad[2][1] - quad[0][1])
    if hpx / max(wpx, 1) < 1.15:
        raise PaintError('the card in the middle is not a full-art card')
    if light < 0.6:
        raise PaintError('the full-art card does not look blank (open a blank card)')
    gw, gh = CARD_GRIDS['full']
    (cw, sw), (ch, sh) = measure_cycles(gray, quad)
    note = 'grid %dx%d (standard full-art size)' % (gw, gh)
    if sw > 15 and sh > 15:
        mw, mh = int(round(cw)), int(round(ch))
        if abs(cw - mw) < 0.35 and abs(ch - mh) < 0.35 and \
                abs(mw - gw) <= 0.15 * gw and abs(mh - gh) <= 0.15 * gh:
            gw, gh = mw, mh
            note = 'grid %dx%d (counted from the grid lines)' % (gw, gh)
    corners = corners_from_quad(quad, gw, gh)
    refined, used = refine_corners(gray, corners, gw, gh)
    if used >= 40:
        moved = max(np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(corners, refined))
        if moved < 0.6 * wpx / gw:
            corners = refined
            note += ', lined up on %d tiles' % used
    return corners, gw, gh, note


def measure_grid_between(gray, corners):
    """Grid size from 4 hovered corner-cell CENTERS, if the grid lines show."""
    (cw, sw), (ch, sh) = measure_cycles(gray, corners, lo=10, hi=260)
    if sw > 15 and sh > 15:
        mw, mh = int(round(cw)), int(round(ch))
        if abs(cw - mw) < 0.35 and abs(ch - mh) < 0.35:
            return mw + 1, mh + 1
    return None


def auto_find_canvas(shot, s, log=print):
    """No-help canvas setup used by the phone version: a full-art card first,
    then a normal card. Updates the settings (card type, grid, corners)."""
    try:
        corners, gw, gh, note = detect_full_art(shot)
        use_card(s, 'full')
        log('Full-art card found: %s.' % note)
    except PaintError as e:
        log('Not a full-art card (%s) - looking for a normal card.' % e)
        use_card(s, 'normal')
        gw, gh = CARD_GRIDS['normal']
        corners, used = detect_canvas(shot, gw, gh)
        log('Normal card found (%d tiles lined up).' % used)
    s['corners'] = [list(map(float, c)) for c in corners]
    s['grid_w'], s['grid_h'] = int(gw), int(gh)
    s['blank_grid'] = None
    s['blocked'] = []
    return CanvasMap(s['corners'], gw, gh)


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
def find_swatches(rgb, step=2, tol=22, whole_only=True, strip=False):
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
            if not strip and (bw > 0.6 * w or bh > 0.45 * h):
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
    try:
        ctypes.windll.winmm.timeBeginPeriod(1)   # precise short sleeps (default is ~16 ms)
    except Exception:
        pass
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
        # 0x8000 = held now, 0x0001 = pressed since the last check (catches quick taps)
        return bool(user32.GetAsyncKeyState(vk) & 0x8001)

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
def read_scrollbar(img):
    """Find the palette's yellow scroll-bar handle in an image of the strip
    beside the palette. Returns {'top': bool, 'bottom': bool} - bottom means the
    handle has reached the end of its track (the list is scrolled all the way
    down) - or None if no handle is visible."""
    a = img.astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    yellow = (r > 220) & (g > 165) & (b < 150) & (r - b > 100)
    cols = yellow.sum(0)
    if cols.max() < 8:
        return None
    strong = np.nonzero(cols >= 0.8 * cols.max())[0]
    cx = int(round(np.median(strong)))          # middle of the handle, over its track
    col = yellow[:, max(0, cx - 1):cx + 2].any(1)
    edges = np.diff(np.r_[0, col.astype(np.int8), 0])
    starts, ends = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]
    if not len(starts):
        return None
    i = int(np.argmax(ends - starts))
    t0, t1 = int(starts[i]), int(ends[i])
    th = t1 - t0
    if th < 12:
        return None
    dark = (a[:, max(0, cx - 2):cx + 3].max(2) < 120).any(1)     # the track is a dark line

    def dark_run(rows):
        n = 0
        skipped = 0
        for y in rows:
            if dark[y]:
                n += 1
            elif n == 0 and skipped < 5:   # handle shading / outline just past its end
                skipped += 1
            else:
                break
        return n
    below = dark_run(range(t1, a.shape[0]))
    above = dark_run(range(t0 - 1, -1, -1))
    lim = max(9, int(0.1 * th))
    return {'top': above <= lim, 'bottom': below <= lim, 'above': above, 'below': below,
            'track_top': t0 - above, 'track_bottom': t1 + below, 'x': cx}


def collect_palette(views, bars=None):
    """Turn the palette views seen while scrolling (top to bottom) into the
    list of real color tiles. Every whole tile inside the scrolling list
    counts - not only colors on the built-in list. Tiles are followed from one
    view to the next, so the same tile seen at several scroll positions is
    counted once, and its color is read where it is most fully in view.
    views: [(step, image)]; bars: scroll-bar readings for those views."""
    per_view = [(step, find_swatches(img)) for step, img in views]
    allc = [t for _, ts in per_view for t in ts]
    if not allc:
        return []
    known_sw = np.array([sw for sw, _ in BUILTIN_PALETTE], float)
    tw = float(np.median([t['w'] for t in allc]))
    th = float(np.median([t['h'] for t in allc]))
    tracks = [b for b in (bars or []) if b]
    bar_x = float(np.median([b['x'] for b in tracks])) if tracks else None
    # palette columns: x positions shared by several tiles (left of the scroll bar)
    bins = {}
    for t in allc:
        if 0.85 * tw <= t['w'] <= 1.18 * tw and 0.85 * th <= t['h'] <= 1.18 * th:
            bins.setdefault(int(round(t['x'] / (0.5 * tw))), []).append(t['x'])
    col_x = sorted(float(np.median(v)) for v in bins.values() if len(v) >= 3)
    if bar_x is not None:
        col_x = [c for c in col_x if c < bar_x - 0.3 * tw]
    if not col_x:
        return []

    def col_of(t):
        d = [abs(t['x'] - c) for c in col_x]
        i = int(np.argmin(d))
        return i if d[i] <= 0.2 * tw else None
    views2 = []
    for step, ts in per_view:
        keep = [t for t in ts if 0.85 * tw <= t['w'] <= 1.18 * tw and 0.85 * th <= t['h'] <= 1.18 * th
                and col_of(t) is not None]
        views2.append((step, keep))
    # where the list is on screen: tiles that move when the list scrolls
    # (background patches stay put)
    offs = [0.0]
    for (s0, a), (s1, b) in zip(views2, views2[1:]):
        dys = []
        for t in b:
            for u in a:
                if col_of(t) == col_of(u) and rgb_dist(t['rgb'], u['rgb']) < 12:
                    dy = u['y'] - t['y']
                    if 0.25 * th < dy < 3 * th:
                        dys.append(dy)
        if dys:
            hist = np.round(np.array(dys) / 4.0)
            vals, cnt = np.unique(hist, return_counts=True)
            best = vals[np.argmax(cnt)] * 4.0
            near = [d for d in dys if abs(d - best) <= 6]
            offs.append(float(np.median(near)))
        else:
            offs.append(0.0)
    cum = np.cumsum(offs)

    def static(vi, t):
        # something that stays put on screen while the list moves is background
        for vj in (vi - 1, vi + 1):
            if 0 <= vj < len(views2):
                moved = abs(cum[max(vi, vj)] - cum[min(vi, vj)]) > 0.25 * th
                if moved and any(col_of(u) == col_of(t) and rgb_dist(u['rgb'], t['rgb']) < 8
                                 and abs(u['y'] - t['y']) <= 3 for u in views2[vj][1]):
                    return True
        return False
    groups = []
    for vi, (step, ts) in enumerate(views2):
        for t in ts:
            if static(vi, t):
                continue
            Y = t['y'] + cum[vi]
            c = col_of(t)
            g = next((g for g in groups if g['col'] == c and abs(g['Y'] - Y) < 0.4 * th), None)
            if g is None:
                g = {'col': c, 'Y': Y, 'items': []}
                groups.append(g)
            g['items'].append((vi, step, t))
    # the list area = where moving tiles appear; take each tile where it is
    # nearest the middle of that area (least likely to be cut off)
    moving = groups
    ys = [it[2]['y'] for g in moving for it in g['items']]
    mid = float(np.median(ys)) if ys else float(np.median([t['y'] for t in allc]))
    top_lim = min(ys) - 0.1 * th if ys else -1e9
    bot_lim = max(ys) + 0.1 * th if ys else 1e9
    out = []
    for g in sorted(moving, key=lambda g: (g['Y'], g['col'])):
        items = [it for it in g['items'] if top_lim <= it[2]['y'] <= bot_lim]
        if not items:
            continue
        vi, step, t = min(items, key=lambda it: abs(it[2]['y'] - mid))
        e = {'rgb': t['rgb'], 'paint_hint': t['paint_hint'], 'step': step,
             'x': t['x'], 'y': t['y'], 'w': t['w'], 'h': t['h']}
        d = np.sqrt(((known_sw - np.array(t['rgb'], float)) ** 2).sum(1))
        if d.min() <= 10:
            e['known'] = int(d.argmin())
        out.append(e)
    return out


def find_tile_fast(img, e, palette):
    """Find one known color tile in a palette view quickly: only the narrow
    strip of its own column is examined, tile by tile."""
    w_img = img.shape[1]
    x0 = int(max(0, e['x'] - e['w'] * 0.75))
    x1 = int(min(w_img, e['x'] + e['w'] * 0.75))
    if x1 - x0 < 8:
        return None
    best = None
    for t in find_swatches(img[:, x0:x1], whole_only=False, strip=True):
        if not (0.85 * e['w'] <= t['w'] <= 1.2 * e['w'] and 0.85 * e['h'] <= t['h'] <= 1.2 * e['h']):
            continue
        d = rgb_dist(t['rgb'], e['rgb'])
        if d > 24 or any(rgb_dist(t['rgb'], o['rgb']) < d for o in palette if o is not e):
            continue
        if best is None or d < best[0]:
            best = (d, x0 + t['x'], t['y'])
    return None if best is None else (best[1], best[2])


class Painter:
    def __init__(self, io, settings, log, hud):
        self.io, self.s, self.log, self.hud = io, settings, log, hud
        self.mode = settings.get('speed_mode', 'auto')
        if self.mode == 'auto':
            self.frame = float(settings.get('frame_auto', SPEED_PRESETS['auto']))
        else:
            self.frame = SPEED_PRESETS.get(self.mode, SPEED_PRESETS['auto'])
        self.time_scale = float(settings.get('_time_scale', 1.0))   # tests only
        self.last_pos = None
        self.cur_step = None
        self.last_cell = None
        self.canvas = None
        self.clean_batches = 0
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
        end = time.perf_counter() + t * self.time_scale
        while True:
            if self.io.key(VK_F8):
                raise Stop('F8 pressed')
            left = end - time.perf_counter()
            if left <= 0:
                return
            time.sleep(min(0.01, left))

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
            self.hud('Click on the Roblox window title bar to start.   F8 = cancel')
            if self.io.key(VK_F8):
                raise Stop('cancelled with F8')
            if time.time() - t0 > 90:
                raise Stop('Roblox never became the active window')
            time.sleep(0.1)
        for n in (3, 2, 1):
            self.hud('Starting in %d...   Hands off the mouse.   F8 = stop' % n)
            end = time.time() + 1 * self.time_scale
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
    def stroke(self, r0, c0, r1, c1):
        """One straight drag. Every pause is one game frame, so this is as fast
        as Roblox can follow; the frame length tunes itself while painting."""
        f = self.frame
        n = max(abs(c1 - c0), abs(r1 - r0))
        pts = []
        for t in list(range(0, n, 8)) + [n]:
            u = t / n if n else 0.0
            pts.append(self.canvas.cell(c0 + (c1 - c0) * u, r0 + (r1 - r0) * u))
        x0, y0 = pts[0]
        self.move(x0 - 1, y0)
        self.wait(f)
        self.move(x0, y0)
        self.wait(f)
        self.guard()
        self.io.down()
        try:
            self.wait(f)
            for x, y in pts[1:]:
                self.move(x, y)
                self.wait(f)
            xe, ye = pts[-1]
            self.move(xe, ye + 1)
            self.wait(f * 0.5)
            self.move(xe, ye)
            self.wait(f)
        finally:
            self.io.up()
        self.last_cell = (r1, c1)

    def hover_palette(self):
        """Rest the mouse on the palette list before scrolling. Roblox ignores
        the wheel if it arrives right after the mouse jumps onto the list
        (measured on a real Make Cards palette: about half the notches were
        lost), so arrive, pause, nudge, pause."""
        r = self.s['palette_region']
        sx, sy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
        self.move(sx - 2, sy)
        self.wait(0.25)
        self.move(sx, sy)
        self.wait(0.15)

    def scroll_to_top(self):
        self.hover_palette()
        self.io.wheel(SCROLL_TOP_NOTCHES)
        self.wait(0.6)

    def scroll_by(self, n):
        """Scroll the palette list n notches (positive = down)."""
        if n == 0:
            return
        self.hover_palette()
        self.io.wheel(-n)
        self.wait(0.35)

    def scroll_down(self, n):
        self.scroll_by(n)

    def goto_step(self, step):
        """Move the palette list to a scroll position. Goes straight there from
        where it is now instead of rewinding to the top every time."""
        if self.cur_step == step:
            return
        if self.cur_step is None:
            self.scroll_to_top()
            self.cur_step = 0
        self.scroll_by(step - self.cur_step)
        self.cur_step = step
        self.park()

    def quick_grab(self, region):
        """Palette view once it has stopped moving (scrolling is animated)."""
        prev = grab(region)
        for _ in range(6):
            self.wait(0.09)
            cur = grab(region)
            if np.abs(cur.astype(np.int16) - prev.astype(np.int16)).mean() < 1.5:
                return cur
            prev = cur
        return prev

    def find_color(self, k):
        e = self.s['palette'][k]
        r = self.s['palette_region']
        pal = self.s['palette']
        # 1) already on screen? (often: about a dozen colors are visible at once)
        if self.cur_step is not None:
            self.park()
            pos = find_tile_fast(self.quick_grab(r), e, pal)
            if pos:
                return r[0] + pos[0], r[1] + pos[1]
        # 2) scroll to where it was seen, and nearby positions
        for st in (e['step'], e['step'] - 1, e['step'] + 1, e['step'] - 2, e['step'] + 2):
            if st < 0:
                continue
            self.goto_step(st)
            pos = find_tile_fast(self.quick_grab(r), e, pal)
            if pos:
                return r[0] + pos[0], r[1] + pos[1]
        # 3) rewind to the top and search carefully
        self.cur_step = None
        for st in (e['step'], e['step'] - 1, e['step'] + 1):
            if st < 0:
                continue
            self.goto_step(st)
            for sw in find_swatches(self.quick_grab(r)):
                if rgb_dist(sw['rgb'], e['rgb']) < 30 and 0.8 * e['w'] <= sw['w'] <= 1.25 * e['w']:
                    return r[0] + sw['x'], r[1] + sw['y']
        raise PaintError('could not find palette color #%d %s on screen' % (k + 1, e['rgb']))

    def select_color(self, k):
        x, y = self.find_color(k)
        f = self.frame
        self.move(x - 2, y)
        self.wait(max(0.03, 2 * f))
        self.move(x, y)
        self.wait(max(0.03, 2 * f))
        self.guard()
        self.io.down()
        try:
            self.wait(max(0.03, 2 * f))
        finally:
            self.io.up()
        self.wait(max(0.06, 3 * f))

    def read_cell(self, row, col):
        x, y = self.canvas.cell(col, row)
        img = grab((x - 4, y - 4, x + 5, y + 5))
        return np.median(img[3:6, 3:6].reshape(-1, 3), axis=0)

    def refs(self):
        pal = [e.get('paint', e['rgb']) for e in self.s['palette']]
        return pal + [self.s.get('blank_rgb', DEFAULT_BLANK)]

    def blocked_mask(self):
        gw, gh = self.s['grid_w'], self.s['grid_h']
        m = np.zeros((gh, gw), bool)
        for r, c in self.s.get('blocked') or []:
            if 0 <= r < gh and 0 <= c < gw:
                m[r, c] = True
        return m

    def blank_map(self):
        """Blank color of every cell. Full-art cards have a soft rainbow
        background, so the blank color changes across the card."""
        gw, gh = self.s['grid_w'], self.s['grid_h']
        bg = self.s.get('blank_grid')
        if bg:
            small = Image.fromarray(np.clip(np.array(bg, float), 0, 255).astype(np.uint8))
            return np.asarray(small.resize((gw, gh), Image.BILINEAR)).astype(float)
        return np.tile(np.array(self.s.get('blank_rgb', DEFAULT_BLANK), float), (gh, gw, 1))

    def classify(self, vals, rr, cc, pal=None):
        """Which palette color each sampled cell shows (-1 = still blank)."""
        if pal is None:
            pal = [e.get('paint', e['rgb']) for e in self.s['palette']]
        vals = np.asarray(vals, float).reshape(-1, 3)
        lab = rgb2lab(vals)
        pl = rgb2lab(np.array(pal, float))
        d = ((lab[:, None, :] - pl[None]) ** 2).sum(-1)
        k = d.argmin(1)
        bl = rgb2lab(self.blank_map()[np.asarray(rr), np.asarray(cc)].reshape(-1, 3))
        db = ((lab - bl) ** 2).sum(-1)
        return np.where(db < d[np.arange(len(k)), k], -1, k)

    def verify_batch(self, k, batch):
        """Look at the strokes just painted: repaint any missed cells right away,
        and tune the speed - slower if the game missed some, faster if not."""
        cells = sorted(set(c for st in batch for c in stroke_cells(st)))
        blocked = self.blocked_mask()
        cells = [c for c in cells if not blocked[c[0], c[1]]]     # under the card's icons
        if self.last_cell is not None:     # the cursor ring can hide the last cell
            lr, lc = self.last_cell
            cells = [c for c in cells if abs(c[0] - lr) > 1 or abs(c[1] - lc) > 1]
        if not cells:
            return
        self.park()
        self.wait(max(0.05, 3 * self.frame))
        obs = self.sample_cells(grab())
        e = self.s['palette'][k]
        rr = np.array([c[0] for c in cells])
        cc = np.array([c[1] for c in cells])
        vals = obs[rr, cc]
        if not e.get('learned'):
            med = np.median(vals, axis=0)
            blank = self.s.get('blank_rgb', DEFAULT_BLANK)
            near = np.sqrt(((vals - med) ** 2).sum(1)) < 20
            if near.mean() > 0.6 and rgb_dist(med, blank) > 18:
                e['paint'] = [int(round(v)) for v in med]
                e['learned'] = True
        got = self.classify(vals, rr, cc)
        miss = [cells[i] for i in np.nonzero(got != k)[0]]
        frac = len(miss) / len(cells)
        if self.mode == 'auto':
            if frac > 0.05:
                self.frame = min(SPEED_PRESETS['safe'], self.frame * (1.6 if frac > 0.2 else 1.25))
                self.clean_batches = 0
            else:
                self.clean_batches += 1
                if self.clean_batches >= 2:
                    self.frame = max(0.012, self.frame * 0.88)
                    self.clean_batches = 0
            self.s['frame_auto'] = round(self.frame, 4)
        if not miss:
            return
        if frac > 0.5:
            self.log('Most of the last strokes did not show up - picking the color again.')
            self.select_color(k)
        for st in runs_from_cells({k: set(miss)}, [k]):
            self.stroke(*st[1:])

    def paint_strokes(self, strokes, start=0, progress=None, check_every=30):
        cur = None
        total = len(strokes)
        batch = []
        for n in range(start, total):
            st = strokes[n]
            k = st[0]
            if k != cur:
                if batch:
                    self.verify_batch(cur, batch)
                    batch = []
                self.hud('Painting %d / %d  -  color %d   (F8 = stop)' % (n, total, k + 1))
                self.select_color(k)
                cur = k
            self.stroke(*st[1:])
            batch.append(st)
            if len(batch) >= check_every:
                self.verify_batch(k, batch)
                batch = []
            if progress:
                progress(n + 1, total)
            if n % 25 == 0:
                self.hud('Painting %d / %d   (F8 = stop)' % (n + 1, total))
        if batch:
            self.verify_batch(cur, batch)

    # ---- reading the canvas -------------------------------------------------
    def sample_cells(self, shot):
        xs, ys = self.canvas.all_centers()
        xi = np.clip(np.round(xs).astype(int), 1, shot.shape[1] - 2)
        yi = np.clip(np.round(ys).astype(int), 1, shot.shape[0] - 2)
        stack = [shot[yi + dy, xi + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        # median, not mean: a sample point near a tile edge must not blend in the gap color
        return np.median(np.stack(stack, 0), axis=0)

    def measure_blank(self):
        """Look at the blank card: its color in every cell (full-art cards have
        a soft rainbow background with sparkles) and which cells are covered by
        the card's own icons (energy bolt, stars, rounded corners) - those
        cells can't be checked, so they are skipped when checking."""
        self.park()
        looks = []
        for _ in range(3):           # sparkles move: take the median of 3 looks
            self.wait(0.25)
            looks.append(self.sample_cells(grab()))
        obs = np.median(np.stack(looks), axis=0)
        gh, gw = obs.shape[:2]
        self.s['blank_rgb'] = [int(v) for v in np.median(obs.reshape(-1, 3), axis=0)]
        f = 4
        small = Image.fromarray(np.clip(obs, 0, 255).astype(np.uint8)).resize(
            (max(2, gw // f), max(2, gh // f)), Image.BOX)
        # smooth background estimate that ignores the icons
        med = np.asarray(Image.fromarray(np.clip(obs, 0, 255).astype(np.uint8)).resize(
            (max(2, gw // 8), max(2, gh // 8)), Image.BOX).resize((gw, gh), Image.BILINEAR)).astype(float)
        smooth_bg = np.median(np.stack([med, np.tile(np.array(self.s['blank_rgb'], float), (gh, gw, 1))]), 0)
        dev = np.abs(obs - smooth_bg).max(2)
        blocked = dev > 45
        if blocked.mean() > 0.12:     # not a blank card (or something is covering it)
            self.log('The card does not look blank (%d%% of cells differ) - not marking icons.' %
                     int(100 * blocked.mean()))
            blocked[:] = False
        else:
            # background map without the icons
            fill = obs.copy()
            fill[blocked] = smooth_bg[blocked]
            small = Image.fromarray(np.clip(fill, 0, 255).astype(np.uint8)).resize(
                (max(2, gw // f), max(2, gh // f)), Image.BOX)
        self.s['blank_grid'] = np.asarray(small).astype(int).tolist()
        self.s['blocked'] = [[int(r), int(c)] for r, c in np.argwhere(blocked)]
        spread = float(np.abs(obs - np.array(self.s['blank_rgb'])).max(2)[~blocked].mean()) if (~blocked).any() else 0
        self.log('Blank card measured: %s%s, %d cells under icons/frame skipped when checking.' %
                 (self.s['blank_rgb'], ' (rainbow background)' if spread > 6 else '', int(blocked.sum())))

    def check_and_fix(self, design, passes=3):
        m = int(self.s['margin'])
        h, w = design.shape
        order = color_order(design)
        for p in range(passes + 1):
            self.park()
            self.wait(0.3)
            obs = self.sample_cells(grab())[m:m + h, m:m + w]
            pal = [e.get('paint', e['rgb']) for e in self.s['palette']]
            refs = [list(c) for c in pal]
            for k in order:
                cells = obs[design == k]
                med = np.median(cells, axis=0)
                if len(cells) >= 8 and rgb_dist(med, refs[k]) > 15 and \
                        all(rgb_dist(med, pal[j]) > 25 for j in range(len(pal)) if j != k):
                    refs[k] = [float(v) for v in med]
                    self.s['palette'][k]['paint'] = [int(v) for v in med]
            rr, cc = np.mgrid[m:m + h, m:m + w]
            got = self.classify(obs.reshape(-1, 3), rr.ravel(), cc.ravel(), refs).reshape(h, w)
            ok_cells = ~self.blocked_mask()[m:m + h, m:m + w]
            wrong = np.argwhere((got != design) & (design >= 0) & ok_cells)   # blank cells are left alone
            skipped = 0
            if self.last_cell is not None:
                lr, lc = self.last_cell
                keep = []
                for r, c in wrong:
                    if abs(r + m - lr) <= 1 and abs(c + m - lc) <= 1:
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
            self.paint_strokes(runs_from_cells(by_color, order), check_every=10 ** 9)
        return 0

    def learn_all_colors(self, progress=None):
        """Paint one cell of every palette color along the bottom row(s) of a
        blank card and read back exactly what each one paints. After this the
        preview and the color matching use the real paint colors. (Start a
        new card afterwards.)"""
        pal = self.s['palette']
        gw, gh = self.s['grid_w'], self.s['grid_h']
        self.measure_blank()
        blocked = _dilate(self.blocked_mask())
        blank = self.blank_map()
        spots = [(r, c) for r in range(gh - 1, -1, -2) for c in range(1, gw - 1, 2) if not blocked[r, c]]
        if len(spots) < len(pal):
            raise PaintError('not enough free space on the card to test the colors')
        pending = None

        def read(cell, k):
            r, c = cell
            got = self.read_cell(r, c)
            if rgb_dist(got, blank[r, c]) > 12:
                pal[k]['paint'] = [int(round(v)) for v in got]
                pal[k]['learned'] = True
            else:
                self.log('  color %d did not show up - keeping its estimate' % (k + 1))
        for k in range(len(pal)):
            cell = spots[k]        # every other cell, so neighbours never touch
            self.hud('Learning colors %d / %d   (F8 = stop)' % (k + 1, len(pal)))
            self.select_color(k)
            self.stroke(cell[0], cell[1], cell[0], cell[1])
            if pending is not None:       # read the previous one (the cursor ring sits on the newest)
                self.park()
                self.wait(max(0.08, 3 * self.frame))
                read(*pending)
            pending = (cell, k)
            if progress:
                progress(k + 1, len(pal))
        if pending is not None:
            self.park()
            self.wait(0.3)
            read(*pending)
        n = sum(1 for e in pal if e.get('learned'))
        self.log('Learned the real painted color of %d of %d palette colors.' % (n, len(pal)))

    # ---- calibration ----------------------------------------------------------
    def set_canvas(self, corners, gw, gh):
        self.s['corners'] = [list(map(float, c)) for c in corners]
        self.s['grid_w'], self.s['grid_h'] = int(gw), int(gh)
        self.s['blank_grid'] = None
        self.s['blocked'] = []
        self.canvas = CanvasMap(self.s['corners'], gw, gh)

    def try_full_art(self, shot):
        """Look for a blank full-art card. True if found and set up."""
        try:
            corners, gw, gh, note = detect_full_art(shot)
        except PaintError as e:
            self.log('Full-art check: %s' % e)
            return False
        use_card(self.s, 'full')
        self.set_canvas(corners, gw, gh)
        self.log('Full-art card found: %s.' % note)
        return True

    def calibrate_canvas(self):
        kind = self.s.get('card', 'normal')
        self.hud('Looking for the card...   Hands off the mouse.   F8 = cancel')
        self.wait(0.3)
        shot = grab()
        if self.try_full_art(shot):
            if kind != 'full':
                self.log('This is a FULL-ART card - switched to Full art.')
            return
        if kind == 'full':
            self.log('Could not find the full-art card by itself - hover its corners instead.')
        names = ['TOP-LEFT', 'TOP-RIGHT', 'BOTTOM-LEFT', 'BOTTOM-RIGHT']
        pts = []
        for nm in names:
            self.hud('Hover the CENTER of the %s corner cell of the canvas, then press F6.   F8 = cancel' % nm)
            self.wait_key(VK_F6)
            pts.append(self.io.cursor())
            self.log('%s corner: %s' % (nm, pts[-1]))
        gw, gh = CARD_GRIDS[kind]
        if rgb_dist(pts[0], pts[1]) < 3 * (gw - 1):
            raise PaintError('the corners are too close together - hover the four outer corner cells')
        gray = grab().astype(float).mean(2)
        found = measure_grid_between(gray, [list(p) for p in pts])
        if found:
            gw, gh = found
            self.log('Counted the grid: %d x %d tiles.' % (gw, gh))
        else:
            self.log('Using the %s grid size %d x %d (turn on the game\'s grid button to have it counted).' %
                     (CARD_NAMES[kind], gw, gh))
        refined, used = refine_corners(gray, [list(p) for p in pts], gw, gh)
        moved = max(rgb_dist(a, b) for a, b in zip(pts, refined))
        self.log('Fine-tuned the corners using %d tiles (moved up to %.1f px).' % (used, moved))
        self.set_canvas(refined, gw, gh)

    def stable_grab(self, region, tries=6):
        """Grab the palette once it has stopped moving (scrolling is animated)."""
        prev = grab(region).astype(np.int16)
        for _ in range(tries):
            self.wait(0.15)
            cur = grab(region).astype(np.int16)
            if np.abs(cur - prev).mean() < 1.5:
                return cur.astype(np.uint8)
            prev = cur
        return prev.astype(np.uint8)

    def scan_palette(self, region):
        """Scroll the palette list from the top ALL the way to the bottom (until
        the yellow scroll-bar handle reaches the end of its track and the list
        stops moving), then read every color tile seen on the way."""
        self.hud('Scanning the palette...   Hands off the mouse.   F8 = cancel')
        self.scan_views = []
        views, bars = [], []
        self.cur_step = None
        self.goto_step(0)
        step = 0
        img = self.stable_grab(region)
        self.scan_steps = 1
        first = find_swatches(img)
        tw0 = float(np.median([t['w'] for t in first])) if first else (region[2] - region[0]) / 3.0
        sb_box = [region[2] - 0.6 * tw0, region[1], region[2] + 0.9 * tw0, region[3]]
        if hasattr(self.io, 'sw'):
            sb_box[2] = min(sb_box[2], self.io.sw)
        bar_seen = False
        while True:
            sb = read_scrollbar(grab(sb_box))
            if sb is not None:
                bar_seen = True
                sb['x'] += sb_box[0] - region[0]          # into palette-view coordinates
            views.append((step, img))
            bars.append(sb)
            if step >= 150:
                break
            at_bottom = sb is not None and sb['bottom']
            tries = 4 if at_bottom else (12 if sb is not None else 5)
            moved = False
            for attempt in range(tries):
                self.scroll_down(1)
                self.park()
                if attempt >= 3:
                    self.wait(0.4)
                nxt = self.stable_grab(region)
                if np.abs(nxt.astype(np.int16) - img.astype(np.int16)).mean() >= 1.0:
                    moved = True
                    break
            if not moved:
                if at_bottom:
                    self.log('Scroll bar is at the bottom and the list stopped - every color is in view.')
                elif bar_seen:
                    self.log('Warning: the list stopped scrolling before the scroll bar reached the bottom.')
                break
            step += 1
            self.cur_step = step
            self.scan_steps = step + 1
            img = nxt
        self.log('Scrolled %d notches to the bottom of the list.' % step)
        out = collect_palette(views, bars)
        if len(out) < 4:
            raise PaintError('found only %d colors - is the palette list visible next to the canvas?' % len(out))
        for i, e in enumerate(out):
            self.log('  color %d: rgb%s (scroll %d)' % (i + 1, tuple(e['rgb']), e['step']))
        # pictures for the check sheet: views where new colors were first taken
        steps_used = sorted(set(e['step'] for e in out))
        self.scan_views = [(v, find_swatches(v)) for s, v in views if s in steps_used]
        return out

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
        self.log('Palette calibrated: %d colors.' % len(found))
        if self.scan_steps <= 2:
            self.log('The palette list did not scroll, so only the visible colors were found. '
                     'Click once on the Roblox window title bar, then run "Color palette" again.')
        elif len(found) < 20:
            self.log('Fewer colors than expected - check the scan picture (every tile should have a box).')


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
    """Give each tile its painted color: the measured one for tiles on the
    built-in list, otherwise a prediction from the tile's shading (refined
    automatically the first time the color is painted)."""
    for e in found:
        if 'known' in e:
            e['paint'] = list(BUILTIN_PALETTE[e['known']][1])
        else:
            hint = np.array(e.get('paint_hint', e['rgb']), float)
            e['paint'] = [int(round(v)) for v in np.clip(np.append(hint, 1.0) @ SWATCH_TO_PAINT, 0, 255)]
    return found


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
    pal = np.array(list(pal_rgb) + [blank], np.uint8)
    h, w = idx.shape
    full[margin:margin + h, margin:margin + w] = pal[np.where(idx < 0, len(pal) - 1, idx)]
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
    if s.get('card') not in CARD_GRIDS:
        s['card'] = 'normal'
    if not s.get('cards'):       # settings from 1.6 or older: that setup was a normal card
        s['cards'] = {'normal': {k: s.get(k) for k in CARD_KEYS}}
    return s


def stash_card(s):
    """Remember the calibration of the card type in use."""
    kind = s.get('card', 'normal')
    s.setdefault('cards', {})[kind] = {k: s.get(k) for k in CARD_KEYS}


def use_card(s, kind):
    """Switch between Normal and Full-art cards, each with its own canvas setup."""
    if kind not in CARD_GRIDS:
        kind = 'normal'
    if s.get('card', 'normal') != kind:
        stash_card(s)
    s['card'] = kind
    saved = s.setdefault('cards', {}).get(kind) or {}
    gw, gh = CARD_GRIDS[kind]
    s['corners'] = saved.get('corners')
    s['grid_w'] = saved.get('grid_w') or gw
    s['grid_h'] = saved.get('grid_h') or gh
    s['blank_rgb'] = saved.get('blank_rgb') or DEFAULT_BLANK
    s['blank_grid'] = saved.get('blank_grid')
    s['blocked'] = saved.get('blocked') or []


def save_settings(s):
    stash_card(s)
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

    BG, CARD, LINE = '#14161b', '#1d2027', '#2a2e37'
    TEXT, MUTED, ACCENT, OK = '#eceef2', '#8b929e', '#4c8dff', '#34d399'
    PREVIEW_CELL = 5

    def apply_theme(root):
        st = ttk.Style(root)
        st.theme_use('clam')
        base = ('Segoe UI', 10)
        root.configure(bg=BG)
        root.option_add('*Font', base)
        st.configure('.', background=BG, foreground=TEXT, fieldbackground=CARD, bordercolor=LINE,
                     lightcolor=CARD, darkcolor=CARD, troughcolor=LINE, focuscolor=ACCENT, font=base)
        st.configure('TFrame', background=BG)
        st.configure('Card.TFrame', background=CARD)
        st.configure('TLabel', background=BG, foreground=TEXT)
        st.configure('Card.TLabel', background=CARD, foreground=TEXT)
        st.configure('Muted.TLabel', background=CARD, foreground=MUTED, font=('Segoe UI', 9))
        st.configure('Head.TLabel', background=CARD, foreground=MUTED, font=('Segoe UI', 9, 'bold'))
        st.configure('Title.TLabel', background=BG, foreground=TEXT, font=('Segoe UI Semibold', 15))
        st.configure('Ver.TLabel', background=BG, foreground=MUTED, font=('Segoe UI', 9))
        st.configure('Chip.TLabel', background=CARD, foreground=MUTED, padding=(10, 3), font=('Segoe UI', 9))
        st.configure('ChipOk.TLabel', background=CARD, foreground=OK, padding=(10, 3), font=('Segoe UI', 9, 'bold'))
        st.configure('TButton', background=LINE, foreground=TEXT, borderwidth=0, padding=(12, 7), relief='flat')
        st.map('TButton', background=[('pressed', '#3a3f4b'), ('active', '#343945')])
        st.configure('Accent.TButton', background=ACCENT, foreground='#ffffff', font=('Segoe UI Semibold', 11),
                     padding=(14, 10))
        st.map('Accent.TButton', background=[('pressed', '#3a74d6'), ('active', '#5f9bff')])
        st.configure('Link.TButton', background=CARD, foreground=MUTED, padding=(4, 2), font=('Segoe UI', 9))
        st.map('Link.TButton', background=[('active', CARD)], foreground=[('active', TEXT)])
        st.configure('Seg.TRadiobutton', background=LINE, foreground=MUTED, padding=(10, 6), anchor='center')
        st.layout('Seg.TRadiobutton', [('Radiobutton.padding', {'sticky': 'nswe', 'children': [
            ('Radiobutton.label', {'sticky': 'nswe'})]})])
        st.map('Seg.TRadiobutton', background=[('selected', ACCENT), ('active', '#343945')],
               foreground=[('selected', '#ffffff'), ('active', TEXT)])
        st.configure('TCheckbutton', background=CARD, foreground=TEXT, indicatorbackground=LINE,
                     indicatorforeground=TEXT)
        st.map('TCheckbutton', background=[('active', CARD)], indicatorbackground=[('selected', ACCENT)])
        st.configure('Horizontal.TScale', background=CARD, troughcolor=LINE, sliderthickness=14)
        st.configure('TSpinbox', fieldbackground=LINE, foreground=TEXT, arrowcolor=TEXT, padding=2)
        st.configure('Horizontal.TProgressbar', background=ACCENT, troughcolor=LINE, thickness=6,
                     borderwidth=0)

    class App:
        def __init__(self, root):
            self.root = root
            root.title('Card Painter')
            apply_theme(root)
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
            self._rebuild_job = None
            self._built_with = None

            outer = ttk.Frame(root, padding=14)
            outer.grid(sticky='nsew')

            # header
            head = ttk.Frame(outer)
            head.grid(row=0, column=0, columnspan=2, sticky='ew', pady=(0, 10))
            ttk.Label(head, text='Card Painter', style='Title.TLabel').pack(side='left')
            ttk.Label(head, text='  v' + VERSION, style='Ver.TLabel').pack(side='left', pady=(6, 0))
            self.chip_pal = ttk.Label(head, style='Chip.TLabel')
            self.chip_pal.pack(side='right', padx=(6, 0))
            self.chip_can = ttk.Label(head, style='Chip.TLabel')
            self.chip_can.pack(side='right')

            # preview card
            left = ttk.Frame(outer, style='Card.TFrame', padding=12)
            left.grid(row=1, column=0, sticky='nsew')
            self.pv = tk.Canvas(left, width=96 * PREVIEW_CELL, height=64 * PREVIEW_CELL, bg=BG,
                                highlightthickness=0, cursor='hand2')
            self.pv.grid(row=0, column=0)
            self.pv.bind('<Button-1>', lambda _e: self.open_image())
            self.info = ttk.Label(left, text='', style='Muted.TLabel')
            self.info.grid(row=1, column=0, sticky='w', pady=(8, 0))
            self.strip = tk.Canvas(left, width=96 * PREVIEW_CELL, height=10, bg=CARD, highlightthickness=0)
            self.strip.grid(row=2, column=0, pady=(6, 0))

            # controls card
            right = ttk.Frame(outer, style='Card.TFrame', padding=14)
            right.grid(row=1, column=1, sticky='ns', padx=(12, 0))
            right.columnconfigure(0, weight=1)
            right.columnconfigure(1, weight=1)
            r = 0
            ttk.Label(right, text='PICTURE', style='Head.TLabel').grid(row=r, column=0, columnspan=2, sticky='w')
            r += 1
            ttk.Button(right, text='Open picture...', command=self.open_image).grid(
                row=r, column=0, columnspan=2, sticky='ew', pady=(6, 6))
            r += 1
            self.mode = tk.StringVar(value='smart')
            seg = ttk.Frame(right, style='Card.TFrame')
            seg.grid(row=r, column=0, columnspan=2, sticky='ew')
            for i, (val, txt) in enumerate((('smart', 'Smart'), ('fill', 'Fill'), ('fit', 'Fit'))):
                seg.columnconfigure(i, weight=1)
                ttk.Radiobutton(seg, text=txt, value=val, variable=self.mode, style='Seg.TRadiobutton',
                                command=self.rebuild).grid(row=0, column=i, sticky='ew', padx=(0 if i == 0 else 2, 0))
            r += 1
            self.adj_btn = ttk.Button(right, text='Adjust  \u25b8', style='Link.TButton', command=self.toggle_adjust)
            self.adj_btn.grid(row=r, column=0, sticky='w', pady=(6, 0))
            r += 1
            self.adj = ttk.Frame(right, style='Card.TFrame')
            self.adj.grid(row=r, column=0, columnspan=2, sticky='ew')
            self.adj.columnconfigure(1, weight=1)
            self.contrast = tk.DoubleVar(value=1.0)
            self.sat = tk.DoubleVar(value=1.0)
            for i, (lbl, var) in enumerate((('Contrast', self.contrast), ('Color', self.sat))):
                ttk.Label(self.adj, text=lbl, style='Muted.TLabel').grid(row=i, column=0, sticky='w', padx=(0, 8))
                ttk.Scale(self.adj, from_=0.5, to=2.0, variable=var,
                          command=lambda _v: self.rebuild_later()).grid(row=i, column=1, sticky='ew', pady=2)
            self.photo = tk.BooleanVar(value=False)
            self.outlines = tk.BooleanVar(value=True)
            self.useblank = tk.BooleanVar(value=True)
            self.dither = tk.BooleanVar(value=False)
            self.cleanup = tk.BooleanVar(value=True)
            opts = (('Keep black outlines', self.outlines), ('Leave white areas blank', self.useblank),
                    ('Photo mode (smooth shading)', self.photo), ('Photo: more shades (dither)', self.dither),
                    ('Clean up stray pixels', self.cleanup))
            for i, (txt, var) in enumerate(opts):
                ttk.Checkbutton(self.adj, text=txt, variable=var, command=self.rebuild).grid(
                    row=2 + i, column=0, columnspan=2, sticky='w', pady=(4 if i == 0 else 0, 0))
            ttk.Label(self.adj, text='Border', style='Muted.TLabel').grid(row=8, column=0, sticky='w', pady=(4, 0))
            self.margin = tk.IntVar(value=int(self.s.get('margin', 0)))
            ttk.Spinbox(self.adj, from_=0, to=6, width=4, textvariable=self.margin,
                        command=self.rebuild).grid(row=8, column=1, sticky='w', pady=(4, 0))
            self.adj.grid_remove()
            r += 1

            ttk.Label(right, text='SETUP  (once)', style='Head.TLabel').grid(row=r, column=0, columnspan=2,
                                                                         sticky='w', pady=(16, 0))
            r += 1
            self.card = tk.StringVar(value=self.s.get('card', 'normal'))
            seg3 = ttk.Frame(right, style='Card.TFrame')
            seg3.grid(row=r, column=0, columnspan=2, sticky='ew', pady=(6, 0))
            for i, (val, txt) in enumerate((('normal', 'Normal card'), ('full', 'Full art'))):
                seg3.columnconfigure(i, weight=1)
                ttk.Radiobutton(seg3, text=txt, value=val, variable=self.card, style='Seg.TRadiobutton',
                                command=self.switch_card).grid(row=0, column=i, sticky='ew',
                                                               padx=(0 if i == 0 else 2, 0))
            r += 1
            self.btn_can = ttk.Button(right, text='Canvas', command=self.cal_canvas)
            self.btn_can.grid(row=r, column=0, sticky='ew', pady=(6, 0), padx=(0, 3))
            self.btn_pal = ttk.Button(right, text='Palette', command=self.cal_palette)
            self.btn_pal.grid(row=r, column=1, sticky='ew', pady=(6, 0), padx=(3, 0))
            r += 1
            self.btn_learn = ttk.Button(right, text='Learn exact colors', command=self.learn_colors)
            self.btn_learn.grid(row=r, column=0, columnspan=2, sticky='ew', pady=(6, 0))
            r += 1
            ttk.Button(right, text='Check setup', style='Link.TButton', command=self.show_cal).grid(
                row=r, column=0, sticky='w', pady=(4, 0))
            r += 1

            ttk.Label(right, text='PAINT', style='Head.TLabel').grid(row=r, column=0, columnspan=2,
                                                                  sticky='w', pady=(16, 0))
            r += 1
            self.speed = tk.StringVar(value=self.s.get('speed_mode', 'auto'))
            seg2 = ttk.Frame(right, style='Card.TFrame')
            seg2.grid(row=r, column=0, columnspan=2, sticky='ew', pady=(6, 0))
            for i, (val, txt) in enumerate((('safe', 'Safe'), ('auto', 'Auto'), ('turbo', 'Turbo'))):
                seg2.columnconfigure(i, weight=1)
                ttk.Radiobutton(seg2, text=txt, value=val, variable=self.speed, style='Seg.TRadiobutton',
                                command=self.update_info).grid(row=0, column=i, sticky='ew',
                                                               padx=(0 if i == 0 else 2, 0))
            r += 1
            self.paint_btn = ttk.Button(right, text='Paint', style='Accent.TButton', command=self.paint_click)
            self.paint_btn.grid(row=r, column=0, columnspan=2, sticky='ew', pady=(10, 0))
            r += 1
            row2 = ttk.Frame(right, style='Card.TFrame')
            row2.grid(row=r, column=0, columnspan=2, sticky='ew')
            self.restart_btn = ttk.Button(row2, text='Start over', style='Link.TButton',
                                          command=lambda: self.paint(False))
            ttk.Button(row2, text='Fix only', style='Link.TButton', command=self.check_only).pack(side='right')
            r += 1
            self.bar = ttk.Progressbar(right, mode='determinate')
            self.bar.grid(row=r, column=0, columnspan=2, sticky='ew', pady=(8, 0))
            r += 1
            self.status = ttk.Label(right, text='F8 stops at any time', style='Muted.TLabel')
            self.status.grid(row=r, column=0, columnspan=2, sticky='w', pady=(4, 0))

            # details (log) live under the preview, hidden by default
            left.rowconfigure(3, weight=1)
            self.det_btn = ttk.Button(left, text='Details  \u25b8', style='Link.TButton', command=self.toggle_log)
            self.det_btn.grid(row=3, column=0, sticky='sw', pady=(10, 0))
            self.logbox = tk.Text(left, height=7, width=60, bg=BG, fg=MUTED, insertbackground=TEXT, relief='flat',
                                  font=('Consolas', 9), state='disabled', wrap='word', highlightthickness=0)
            self.logbox.grid(row=4, column=0, sticky='ew', pady=(4, 0))
            self.logbox.grid_remove()
            ttk.Label(outer, text='Never clicks DONE \u2014 you finish the card.', style='Ver.TLabel').grid(
                row=2, column=0, columnspan=2, sticky='e', pady=(8, 0))

            self.hud_win = tk.Toplevel(root)
            self.hud_win.overrideredirect(True)
            self.hud_win.attributes('-topmost', True)
            self.hud_lbl = tk.Label(self.hud_win, text='', bg='#0d0f13', fg=TEXT, font=('Segoe UI Semibold', 11),
                                    padx=16, pady=8, wraplength=640, width=60)
            self.hud_lbl.pack()
            self.hud_win.withdraw()

            use_card(self.s, self.s.get('card', 'normal'))
            self.size_preview()
            self.refresh_state()
            self.draw_strip()
            if not IS_WIN:
                self.log('Not running on Windows: painting is disabled (preview still works).')
            else:
                self.log('Display: ' + self.io.info)
            root.resizable(False, False)
            root.after(60, self.poll)

        # ---- small helpers ---------------------------------------------------
        def toggle_adjust(self):
            if self.adj.winfo_ismapped():
                self.adj.grid_remove()
                self.adj_btn.configure(text='Adjust  \u25b8')
            else:
                self.adj.grid()
                self.adj_btn.configure(text='Adjust  \u25be')

        def toggle_log(self):
            if self.logbox.winfo_ismapped():
                self.logbox.grid_remove()
                self.det_btn.configure(text='Details  \u25b8')
            else:
                self.logbox.grid()
                self.det_btn.configure(text='Details  \u25be')

        def log(self, msg):
            self.logbox.configure(state='normal')
            self.logbox.insert('end', msg + '\n')
            self.logbox.see('end')
            self.logbox.configure(state='disabled')

        def set_status(self, msg):
            self.status.configure(text=msg)

        def palette_rgb(self):
            if self.s.get('palette'):
                return [e.get('paint', e['rgb']) for e in self.s['palette']]
            return DEFAULT_PALETTE

        def refresh_state(self):
            can = bool(self.s.get('corners'))
            pal = bool(self.s.get('palette'))
            self.chip_can.configure(text=('\u2713 Canvas' if can else '\u25cb Canvas'),
                                    style='ChipOk.TLabel' if can else 'Chip.TLabel')
            self.chip_pal.configure(text=('\u2713 Palette %d' % len(self.s['palette']) if pal else '\u25cb Palette'),
                                    style='ChipOk.TLabel' if pal else 'Chip.TLabel')
            self.btn_can.configure(text='\u2713 Canvas' if can else 'Canvas')
            self.btn_pal.configure(text='\u2713 Palette' if pal else 'Palette')
            nl = sum(1 for e in (self.s.get('palette') or []) if e.get('learned'))
            tot = len(self.s.get('palette') or [])
            self.btn_learn.configure(text=('\u2713 Exact colors (%d/%d)' % (nl, tot)) if tot and nl == tot
                                     else ('Learn exact colors (%d/%d known)' % (nl, tot) if tot else 'Learn exact colors'))
            resumable = self.strokes and 0 < self.done_n < len(self.strokes)
            self.paint_btn.configure(text='Resume' if resumable else 'Paint')
            if resumable:
                self.restart_btn.pack(side='left')
            else:
                self.restart_btn.pack_forget()

        def preview_cell(self):
            gh = self.s['grid_h']
            return PREVIEW_CELL if gh * PREVIEW_CELL <= 340 else max(2, min(PREVIEW_CELL, 540 // gh))

        def size_preview(self):
            c = self.preview_cell()
            w, h = self.s['grid_w'] * c, self.s['grid_h'] * c
            self.pv.configure(width=w, height=h)
            self.strip.configure(width=w)
            self._pv_size = (self.s['grid_w'], self.s['grid_h'])
            if self.src is None:
                self.pv.delete('all')
                self.pv.create_text(w // 2, h // 2, fill=MUTED, font=('Segoe UI', 12),
                                    text='Click to open a picture')

        def switch_card(self):
            if self.busy:
                self.card.set(self.s.get('card', 'normal'))
                return
            use_card(self.s, self.card.get())
            save_settings(self.s)
            self.log('%s card selected (%d x %d tiles)%s.' %
                     (CARD_NAMES[self.s['card']], self.s['grid_w'], self.s['grid_h'],
                      '' if self.s.get('corners') else ' - set up its Canvas'))
            self.after_grid_change()

        def after_grid_change(self):
            self.card.set(self.s.get('card', 'normal'))
            if getattr(self, '_pv_size', None) != (self.s['grid_w'], self.s['grid_h']):
                self.size_preview()
                self.draw_strip()
                self.rebuild()
            self.refresh_state()

        # kept for older callers
        def update_cal_label(self):
            self.refresh_state()

        def draw_strip(self):
            self.strip.delete('all')
            pal = self.palette_rgb()
            wdt = self.s['grid_w'] * self.preview_cell() / max(1, len(pal))
            for i, c in enumerate(pal):
                self.strip.create_rectangle(i * wdt, 0, (i + 1) * wdt, 10, outline='',
                                            fill='#%02x%02x%02x' % tuple(int(v) for v in c))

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
                        self.set_status(val.split('   ')[0])
                    elif kind == 'progress':
                        self.done_n = val[0]
                        self.bar.configure(maximum=val[1], value=val[0])
                    elif kind == 'status':
                        self.set_status(val)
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
                        self.draw_strip()
                        if self._built_with != tuple(map(tuple, self.palette_rgb())):
                            self.rebuild()
                        self.after_grid_change()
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
            self.s['speed_mode'] = self.speed.get()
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
                    if name != 'Painting':
                        q.put(('status', name + ' finished.'))
                except Stop as e:
                    q.put(('log', '%s stopped: %s' % (name, e)))
                    q.put(('status', 'Stopped: %s' % e))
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
            if self.busy:
                return
            path = filedialog.askopenfilename(filetypes=[('Pictures', '*.png *.jpg *.jpeg *.bmp *.gif *.webp'),
                                                         ('All files', '*.*')])
            if not path:
                return
            try:
                self.src = Image.open(path)
                self.src.load()
            except Exception as e:
                messagebox.showerror('Card Painter', 'Could not open that picture:\n%s' % e)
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
            self.design = image_to_grid(self.src, gw - 2 * m, gh - 2 * m, self.palette_rgb(), self.mode.get(),
                                        self.contrast.get(), self.sat.get(), self.dither.get(),
                                        self.cleanup.get(),
                                        blank_rgb=self.s.get('blank_rgb', DEFAULT_BLANK) if self.useblank.get() else None,
                                        crisp=not self.photo.get(), outlines=self.outlines.get())
            self.strokes = plan_strokes(self.design, offset=m)
            self._built_with = tuple(map(tuple, self.palette_rgb()))
            self.done_n = 0
            self.bar.configure(value=0)
            img = render_preview(self.design, self.palette_rgb(), gw, gh, m,
                                 self.s.get('blank_rgb', DEFAULT_BLANK), cell=self.preview_cell())
            tkimg = ImageTk.PhotoImage(img)
            self._tk_imgs = [tkimg]
            self.pv.delete('all')
            self.pv.create_image(0, 0, anchor='nw', image=tkimg)
            self.update_info()
            self.refresh_state()

        def update_info(self):
            if not self.strokes:
                return
            mode = self.speed.get()
            frame = float(self.s.get('frame_auto', SPEED_PRESETS['auto'])) if mode == 'auto' \
                else SPEED_PRESETS.get(mode, SPEED_PRESETS['auto'])
            secs = estimate_seconds(self.strokes, frame)
            n_col = len(np.unique(self.design[self.design >= 0]))
            self.info.configure(text='%d colors  \u00b7  %d strokes  \u00b7  about %d min %02d s' %
                                (n_col, len(self.strokes), secs // 60, secs % 60))

        # ---- setup ------------------------------------------------------------
        def cal_canvas(self):
            def job(p):
                p.calibrate_canvas()
                self.q.put(('image', calibration_image(grab(), p.s)))
            self.run_job('Canvas setup', job)

        def cal_palette(self):
            if not self.s.get('corners'):
                messagebox.showinfo('Card Painter', 'Set up the canvas first.')
                return

            def job(p):
                p.calibrate_palette()
                p.goto_step(0)
                sheet = scan_debug_image(getattr(p, 'scan_views', []), p.s['palette'])
                if sheet is not None:
                    sheet.save(os.path.join(APP_DIR, 'palette_scan.png'))
                    self.q.put(('image', sheet))
            self.run_job('Palette setup', job)

        def learn_colors(self):
            if not (self.s.get('corners') and self.s.get('palette')):
                messagebox.showinfo('Card Painter', 'Set up the canvas and the palette first.')
                return
            if not messagebox.askokcancel('Learn exact colors',
                                          'Use a BLANK card. Card Painter paints one small dot of every '
                                          'color along the bottom of the card and reads back the real '
                                          'color (about a minute).\n\nAfterwards start a NEW card before '
                                          'painting your picture.'):
                return

            def job(p):
                p.ensure_roblox()
                p.learn_all_colors(progress=lambda n, t: self.q.put(('progress', (n, t))))
                self.q.put(('status', 'Colors learned - start a new card, then Paint.'))
            self.run_job('Learning colors', job)

        def show_cal(self):
            if not IS_WIN:
                return
            self.root.withdraw()
            self.root.after(400, lambda: (self.popup_image(calibration_image(grab(), self.s)),
                                          self.root.deiconify()))

        def popup_image(self, img):
            top = tk.Toplevel(self.root)
            top.title('Setup check - dots should sit in the middle of every tile')
            top.configure(bg=BG)
            sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
            scale = min(1.0, (sw * 0.85) / img.width, (sh * 0.8) / img.height)
            if scale < 1.0:
                img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
            tkimg = ImageTk.PhotoImage(img)
            lbl = tk.Label(top, image=tkimg, bg=BG)
            lbl.image = tkimg
            lbl.pack(padx=8, pady=8)

        # ---- painting -----------------------------------------------------------
        def ready_to_paint(self):
            if self.design is None:
                messagebox.showinfo('Card Painter', 'Open a picture first.')
                return False
            if not (self.s.get('corners') and self.s.get('palette')):
                messagebox.showinfo('Card Painter', 'Set up the canvas and the palette first.')
                return False
            return True

        def paint_click(self):
            self.paint(bool(self.strokes) and 0 < self.done_n < len(self.strokes))

        def paint(self, resume):
            if not self.ready_to_paint():
                return
            if self._built_with != tuple(map(tuple, self.palette_rgb())):
                self.rebuild()
            start = self.done_n if resume else 0
            strokes, design = self.strokes, self.design

            def job(p):
                p.ensure_roblox()
                if start == 0:
                    p.measure_blank()
                t0 = time.time()
                p.paint_strokes(strokes, start,
                                progress=lambda n, t: self.q.put(('progress', (n, t))))
                p.hud('Checking the card...')
                left = p.check_and_fix(design)
                p.goto_step(0)
                mins = (time.time() - t0) / 60
                msg = ('Done in %.1f min \u2014 the card matches.' % mins if left == 0 else
                       'Done in %.1f min \u2014 %d cells may be off.' % (mins, left))
                p.log(msg)
                self.q.put(('status', msg))
            self.run_job('Painting', job)

        def check_only(self):
            if not self.ready_to_paint():
                return
            design = self.design

            def job(p):
                p.ensure_roblox()
                left = p.check_and_fix(design)
                self.q.put(('status', 'Fix done \u2014 %d cells may be off.' % left if left else 'Fix done.'))
            self.run_job('Fixing', job)

    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == '__main__':
    main()
