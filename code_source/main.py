#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TD7 – Noel

Features
- Webcam capture + face detection (Haar cascades)
- 2 filters: Sepia / Bordure RG (asymmetric red/green frame)
- Accessories (PNG alpha overlay): hat, glasses, beard+nose (can be stacked)
- Background: snowflakes fall; change color when intersecting the face
- Easter egg: on smile, spawn a runner (reindeer/santa) moving across the screen
- Minimal GUI: left panel buttons + bottom-right accessory icons
- Debug: FPS, counts, mouth ROI + smile box

Notes
- Smile detection: mouth ROI + Haar + geometry gates + history voting to reduce jitter
- Runner sprites (masks) are resized once at spawn time for performance
- Border filter is applied to the video area (right of the panel) and is very fast

Controls
- Click buttons/icons to toggle effects
- Press 'q' or 'Esc' to quit
"""

import os
import time
import random
import cv2
import numpy as np
from collections import deque

# ---------------- UI / perf ----------------
PANEL_W = 240  # runtime panel width (will be recomputed after first frame)
PANEL_FRAC = 0.19
PANEL_MIN = 180
PANEL_MAX = 300
DETECT_EVERY_N = 2  # run detectors every N frames (speed/quality tradeoff)

PANEL_BG = (20, 20, 170)
BTN_OFF_BG = (245, 245, 245)
BTN_ON_BG = (30, 170, 30)
BTN_ACT_BG = (245, 245, 245)
TXT_ON = (255, 255, 255)
TXT_OFF = (30, 30, 170)

FACE_SMOOTH = 0.70
EYE_SMOOTH = 0.65
BOX_SMOOTH = 0.72

# ---------------- Hat (anchor-based) ----------------
HAT_W_SCALE = 1.45
HAT_ANCHOR_NORM_X = 0.5824
HAT_ANCHOR_NORM_Y = 0.7076
HAT_FACE_Y_REL = 0.06
HAT_X_OFF = 0.00
HAT_Y_OFF = 0.00

# ---------------- Glasses ----------------
GLASSES_MID_NORM = (0.49968, 0.76680)
GLASSES_LENS_DIST_NORM = 0.49548
GLASSES_X_OFF = 0.00
GLASSES_Y_OFF = 0.00

# ---------------- Beard ----------------
BEARD_NOSE_NORM = (0.49740, 0.26367)
BEARD_W_SCALE = 0.95 * 0.75
NOSE_Y_REL = 0.56
BEARD_X_OFF = 0.00
BEARD_Y_OFF = 0.00

# ---------------- Snow ----------------
SNOW_MAX = 10
SNOW_SPEED_MIN = 6.0
SNOW_SPEED_MAX = 12.0
SNOW_HIT_COLOR_BGR = (255, 235, 180)

# ---------------- Runners ----------------
SANTA_PROB = 0.20
RUNNER_SCALE = 0.55
RUNNER_ALPHA = 0.78
REINDEER_W_REL = 0.26 * RUNNER_SCALE
SANTA_W_REL = 0.34 * RUNNER_SCALE

REINDEER_SPEED = 7.5
SANTA_SPEED = 6.2
MAX_RUNNERS = 5
RUNNER_START_INSIDE = 0.30

# ---------------- Smile detection ----------------
SMILE_SCALE_FACTOR = 1.45
SMILE_MIN_NEIGHBORS = 30

# Geometry checks
AR_TH = 1.5
CENTER_TOL = 0.28  # fraction of ROI width

# History voting
SMILE_HIST_LEN = 4
SMILE_SCORE_ON = 4  # activation threshold (sum of history votes)
SMILE_SCORE_OFF = 1

SMILE_COOLDOWN_S = 0.6

# ---------------- Filter Bordure RG ----------------

# ---------------- cache ----------------
_RESIZE_CACHE = {}
_RESIZE_CACHE_MAX = 256


def _script_dir():  # directory of this script (for relative assets)
    return os.path.dirname(os.path.abspath(__file__))


def asset_path(filename):  # resolve an asset path (./assets/, script dir, or direct)
    candidates = [
        os.path.join(_script_dir(), "assets", filename),
        os.path.join(_script_dir(), filename),
        filename,
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return candidates[0]


def load_png_bgra(filename):  # load PNG and ensure BGRA (alpha channel present)
    p = asset_path(filename)
    img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError("Cannot load image: %s" % p)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        a = np.full((img.shape[0], img.shape[1], 1), 255, dtype=img.dtype)
        img = np.concatenate([img, a], axis=2)
    return img


def tint_bgra(img_bgra, bgr):  # tint a BGRA sprite while preserving alpha mask
    out = img_bgra.copy()
    alpha = out[:, :, 3:4].astype(np.float32) / 255.0
    mask = (alpha > 0).astype(np.float32)
    color = np.array([[bgr]], dtype=np.float32)
    rgb = out[:, :, :3].astype(np.float32)
    tinted = 0.15 * rgb + 0.85 * color
    rgb2 = rgb * (1.0 - mask) + tinted * mask
    out[:, :, :3] = np.clip(rgb2, 0, 255).astype(np.uint8)
    return out


def resize_bgra_cached(img_bgra, w, h):  # resize sprite with a simple cache
    key = (id(img_bgra), int(w), int(h))
    if key in _RESIZE_CACHE:
        return _RESIZE_CACHE[key]
    resized = cv2.resize(img_bgra, (int(w), int(h)), interpolation=cv2.INTER_AREA)
    _RESIZE_CACHE[key] = resized
    if len(_RESIZE_CACHE) > _RESIZE_CACHE_MAX:
        _RESIZE_CACHE.clear()
    return resized


def overlay_bgra(frame_bgr, sprite_bgra, x, y, w, h, alpha_mul=1.0):  # alpha-blend BGRA sprite onto BGR frame (with clipping)
    H, W = frame_bgr.shape[:2]
    if w <= 0 or h <= 0:
        return
    sprite = sprite_bgra if (sprite_bgra.shape[0] == h and sprite_bgra.shape[1] == w) else resize_bgra_cached(sprite_bgra, w, h)

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(W, x + w)
    y2 = min(H, y + h)
    if x1 >= x2 or y1 >= y2:
        return

    sx1 = x1 - x
    sy1 = y1 - y
    sx2 = sx1 + (x2 - x1)
    sy2 = sy1 + (y2 - y1)

    roi = frame_bgr[y1:y2, x1:x2]
    sp = sprite[sy1:sy2, sx1:sx2]

    alpha = (sp[:, :, 3:4].astype(np.float32) / 255.0) * float(alpha_mul)
    alpha = np.clip(alpha, 0.0, 1.0)
    inv_alpha = 1.0 - alpha
    roi[:] = (alpha * sp[:, :, :3].astype(np.float32) + inv_alpha * roi.astype(np.float32)).astype(np.uint8)


def filter_sepia(frame_bgr):  # apply a simple sepia transform to the full frame
    # reuse the noyau from TD5
    kernel = np.array([[0.272, 0.534, 0.131],
                       [0.349, 0.686, 0.168],
                       [0.393, 0.769, 0.189]], dtype=np.float32)
    out = cv2.transform(frame_bgr, kernel)
    return np.clip(out, 0, 255).astype(np.uint8)


# Noel border filter:
# - Top band: red-only
# - Bottom band: red-only (shifted to keep a green corner)
# - Left band: green-only (starts below the top red band)
# - Right band: green-only (ends above the bottom red band)
BORDER_FRAC = 0.075  # 7.5% of ROI

def filter_noel_border_rg(frame_bgr, x0=0):  # asymmetric red/green border
    """Draw an asymmetric Noël red/green border on the video area [x0:W].

    Layout (within the ROI):
      - Top red:    x in [0 .. 1-lr], y in [0 .. tb]
      - Bottom red: x in [lr .. 1],   y in [1-tb .. 1]
      - Left green: x in [0 .. lr],   y in [tb .. 1]
      - Right green:x in [1-lr .. 1], y in [0 .. 1-tb]

    Corners:
      - top-left: red
      - top-right: green
      - bottom-left: green
      - bottom-right: red
    """
    out = frame_bgr  # modify in-place
    H, W = out.shape[:2]
    x0 = int(max(0, min(x0, W - 1)))
    roi_w = W - x0
    if roi_w <= 2:
        return out    # Use one pixel thickness for both directions so corners are square
    # (otherwise tb based on H and lr based on W makes rectangular corners)
    t = int(BORDER_FRAC * roi_w)
    t = max(1, min(t, H // 2, roi_w // 2))
    tb = t
    lr = t
    tb = max(tb, 1)
    lr = max(lr, 1)

    xL = x0
    xR = W

    # Left green: y from tb -> H (leave top band for red)
    out[tb:H, xL:xL + lr, 0] = 0
    out[tb:H, xL:xL + lr, 2] = 0

    # Right green: y from 0 -> H-tb (leave bottom band for red)
    out[0:H - tb, xR - lr:xR, 0] = 0
    out[0:H - tb, xR - lr:xR, 2] = 0

    # Top red: x from xL -> xR-lr (leave right corner for green)
    out[0:tb, xL:xR - lr, 0:2] = 0

    # Bottom red: x from xL+lr -> xR (leave left corner for green)
    out[H - tb:H, xL + lr:xR, 0:2] = 0

    return out


def load_cascade(local_path, fallback_name):  # load Haar cascade from ./haarcascades/ or OpenCV default
    if os.path.exists(local_path):
        return cv2.CascadeClassifier(local_path)
    return cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, fallback_name))


def detect_largest_face(gray, face_cascade):  # detect faces and return the largest one
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return None
    faces = sorted(faces, key=lambda r: r[2] * r[3], reverse=True)
    x, y, w, h = faces[0]
    return (int(x), int(y), int(w), int(h))


def detect_eyes(gray_face, eye_cascade):  # detect up to 2 eyes within the face
    eyes = eye_cascade.detectMultiScale(gray_face, scaleFactor=1.12, minNeighbors=6, minSize=(18, 18))
    if len(eyes) == 0:
        return []
    eyes = sorted(eyes, key=lambda r: r[2] * r[3], reverse=True)[:4]
    eyes = sorted(eyes, key=lambda r: r[0])
    return [(int(a), int(b), int(c), int(d)) for (a, b, c, d) in eyes[:2]]


def detect_smile_mouth_balanced(gray_face, smile_cascade):  # mouth ROI + Haar + geometry gates
    """
    Returns:
      ok (bool): passes Haar + simple geometry gates
      mouth_rect (x, y, w, h) inside face
      smile_rect (x, y, w, h) inside face for the largest detected smile (or None)
    """
    h, w = gray_face.shape[:2]

    # slightly less tight than strict version
    x0 = int(0.20 * w)
    x1 = int(0.80 * w)
    y0 = int(0.66 * h)

    mouth_rect = (x0, y0, max(0, x1 - x0), max(0, h - y0))

    roi = gray_face[y0:h, x0:x1]
    if roi.size == 0:
        return False, mouth_rect, None

    roi = cv2.GaussianBlur(roi, (5, 5), 0)

    rw = x1 - x0
    rh = h - y0

    minw = max(32, int(0.50 * rw))
    minh = max(16, int(0.20 * rh))
    maxw = int(0.98 * rw)
    maxh = int(0.60 * rh)

    smiles = smile_cascade.detectMultiScale(
        roi,
        scaleFactor=SMILE_SCALE_FACTOR,
        minNeighbors=SMILE_MIN_NEIGHBORS,
        minSize=(minw, minh),
        maxSize=(maxw, maxh),
    )
    if len(smiles) == 0:
        return False, mouth_rect, None

    sx, sy, sw, sh = max(smiles, key=lambda r: r[2] * r[3])
    smile_rect = (x0 + int(sx), y0 + int(sy), int(sw), int(sh))
    if sh <= 0:
        return False, mouth_rect, smile_rect

    ar = sw / float(sh)
    if ar < AR_TH:
        return False, mouth_rect, smile_rect

    cx = sx + sw / 2.0
    if abs(cx - rw / 2.0) > CENTER_TOL * rw:
        return False, mouth_rect, smile_rect

    return True, mouth_rect, smile_rect



def smooth_rect(prev, cur, a):  # EMA smoothing for rectangles (reduces jitter)
    if cur is None:
        return prev
    if prev is None:
        return cur
    px, py, pw, ph = prev
    cx, cy, cw, ch = cur
    return (int(a * px + (1 - a) * cx),
            int(a * py + (1 - a) * cy),
            int(a * pw + (1 - a) * cw),
            int(a * ph + (1 - a) * ch))


def smooth_point(prev, cur, a):  # EMA smoothing for points (x,y)
    if cur is None:
        return prev
    if prev is None:
        return cur
    return (a * prev[0] + (1 - a) * cur[0], a * prev[1] + (1 - a) * cur[1])


def smooth_value(prev, cur, a):  # EMA smoothing for scalar values
    if cur is None:
        return prev
    if prev is None:
        return cur
    return a * prev + (1 - a) * cur


def in_rect(x, y, rect):  # point-in-rectangle hit test (UI clicks)
    rx, ry, rw, rh = rect
    return rx <= x <= rx + rw and ry <= y <= ry + rh


def draw_text(frame, text, x, y, scale=0.55, thickness=1, color=(255, 255, 255)):  # wrapper for cv2.putText (anti-aliased)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def fit_icon(sprite_bgra, size):  # fit a sprite into a square icon canvas
    h, w = sprite_bgra.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(sprite_bgra, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    x0 = (size - nw) // 2
    y0 = (size - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def make_gray_icon(icon_bgra):  # make a disabled/gray version of an icon
    bgr = icon_bgra[:, :, :3]
    a = icon_bgra[:, :, 3:4]
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g3 = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    out = np.concatenate([g3, a], axis=2)
    out[:, :, :3] = (out[:, :, :3].astype(np.float32) * 0.85).astype(np.uint8)
    return out

def draw_left_panel(frame, buttons, states, mouse_xy):  # draw the left control panel (buttons + titles)
    H, W = frame.shape[:2]
    panel_w = min(PANEL_W, W)
    cv2.rectangle(frame, (0, 0), (panel_w, H), PANEL_BG, -1)

    draw_text(frame, "TD7 - Noel", 16, 30, scale=0.78, thickness=2, color=TXT_ON)
    cv2.line(frame, (12, 42), (panel_w - 12, 42), (255, 255, 255), 1)
    draw_text(frame, "Filtres", 16, 70, scale=0.62, thickness=1, color=TXT_ON)

    mx, my = mouse_xy
    for b in buttons:
        x, y, w, h = b["rect"]
        hovered = in_rect(mx, my, b["rect"])
        is_on = states.get(b["key"], False) if b["kind"] == "toggle" else False

        if b["kind"] == "toggle":
            bg = BTN_ON_BG if is_on else BTN_OFF_BG
            tc = TXT_ON if is_on else TXT_OFF
        else:
            bg = BTN_ACT_BG
            tc = TXT_OFF

        if hovered:
            bg = tuple(min(255, c + 15) for c in bg)

        cv2.rectangle(frame, (x, y), (x + w, y + h), bg, -1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 1)
        draw_text(frame, b["label"], x + 10, y + int(h * 0.68), scale=0.54, thickness=1, color=tc)

    draw_text(frame, "Q / Esc: Quitter", 16, H - 22, scale=0.50, thickness=1, color=TXT_ON)


def draw_debug_box(frame, lines):  # draw the debug info box in the panel area
    H, W = frame.shape[:2]
    panel_w = min(PANEL_W, W)
    box_h = 18 * max(4, len(lines)) + 14
    y0 = H - box_h - 40
    cv2.rectangle(frame, (10, y0), (panel_w - 10, y0 + box_h), (255, 255, 255), -1)
    cv2.rectangle(frame, (10, y0), (panel_w - 10, y0 + box_h), (50, 50, 50), 1)
    yy = y0 + 24
    for line in lines[:12]:
        draw_text(frame, line, 16, yy, scale=0.48, thickness=1, color=(20, 20, 20))
        yy += 18


def draw_accessory_icons(frame, icons, states):  # draw bottom-right accessory toggle icons
    for ic in icons:
        x, y, w, h = ic["rect"]
        on = states.get(ic["key"], False)
        sprite = ic["on"] if on else ic["off"]
        bg = (30, 170, 30) if on else (240, 240, 240)
        border = (255, 255, 255) if on else (220, 220, 220)
        cv2.rectangle(frame, (x - 3, y - 3), (x + w + 3, y + h + 3), bg, -1)
        cv2.rectangle(frame, (x - 3, y - 3), (x + w + 3, y + h + 3), border, 1)
        overlay_bgra(frame, sprite, x, y, w, h, alpha_mul=1.0 if on else 0.75)


def rects_intersect(a, b):  # axis-aligned rectangle intersection test
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and ax + aw > bx and ay < by + bh and ay + ah > by


def main():  # capture loop + detection + effects + UI
    cv2.setUseOptimized(True)  # enable OpenCV optimizations
    # ---- Init detectors + assets ----
    face_cascade = load_cascade("haarcascades/haarcascade_frontalface_default.xml",  # Haar: face detector
                                "haarcascade_frontalface_default.xml")
    eye_cascade = load_cascade("haarcascades/haarcascade_eye_tree_eyeglasses.xml",  # Haar: eyes detector (eyeglasses-friendly)
                               "haarcascade_eye_tree_eyeglasses.xml")
    smile_cascade = load_cascade("haarcascades/haarcascade_smile.xml",  # Haar: smile detector
                                 "haarcascade_smile.xml")
    # ---- Init UI state + buttons ----
    hat = load_png_bgra("christmas_hat.png")  # accessory sprites (with alpha)
    glasses = load_png_bgra("glasses.png")
    beard = load_png_bgra("beard.png")
    # ---- Init runtime state (tracks/snow/runners) ----
    snow_imgs = [load_png_bgra("snowflake1.png"),  # snowflake sprites (3 variants)
                 load_png_bgra("snowflake2.png"),
                 load_png_bgra("snowflake3.png")]
    snow_hit = [tint_bgra(s, SNOW_HIT_COLOR_BGR) for s in snow_imgs]
    # ---- Per-frame: handle input + run detection ----
    reindeer_img = load_png_bgra("reindeer.png")
    santa_img = load_png_bgra("santa.png")
    # ---- Per-frame: render effects + UI ----
    states = {"sepia": False, "border": False,  # UI state (all OFF by default)
              "hat": False, "glasses": False, "beard": False,
              "smile": False, "debug": False}

    cap = cv2.VideoCapture(0)  # open default webcam
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam (index 0).")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    win = "TD7 - Noel"
    cv2.namedWindow(win)  # create display window

    mouse_xy = (0, 0)
    clicks = []

    def on_mouse(event, x, y, flags, userdata):  # collect clicks + mouse position
        nonlocal mouse_xy, clicks
        mouse_xy = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x, y))

    cv2.setMouseCallback(win, on_mouse)  # mouse callback for UI clicks

    # Prime one frame to know (H,W), then size the left panel accordingly
    ok, frame0 = cap.read()
    if not ok:
        cap.release()
        return
    H0, W0 = frame0.shape[:2]
    global PANEL_W
    PANEL_W = int(max(PANEL_MIN, min(PANEL_MAX, PANEL_FRAC * W0)))
    bx, bw, bh, gap = 12, PANEL_W - 24, 42, 10
    y = 92
    buttons = [{"key": "sepia", "label": "Sepia", "rect": (bx, y, bw, bh), "kind": "toggle"}]
    y += bh + gap
    buttons.append({"key": "border", "label": "Bordure RG", "rect": (bx, y, bw, bh), "kind": "toggle"})
    y += bh + gap + 8
    buttons.append({"key": "snow", "label": "Ajouter flocon", "rect": (bx, y, bw, bh), "kind": "action"})
    y += bh + gap
    buttons.append({"key": "smile", "label": "Smile detection", "rect": (bx, y, bw, bh), "kind": "toggle"})
    y += bh + gap + 8
    buttons.append({"key": "debug", "label": "Debug", "rect": (bx, y, bw, bh), "kind": "toggle"})
    y += bh + gap
    buttons.append({"key": "quit", "label": "Quitter", "rect": (bx, y, bw, bh), "kind": "action"})

    pending_frame = frame0  # first frame already captured

    icons = []
    icons_ready = False

    snow = []
    runners = []

    frame_i = 0
    face_s = None
    eyes_full = []
    eyes_mid_s = None
    eye_dist_s = None
    hat_box = None
    glasses_box = None
    beard_box = None

    smile_hist = deque([0] * SMILE_HIST_LEN, maxlen=SMILE_HIST_LEN)  # last N frames votes (1=smile_raw, 0=no) for history voting
    smile_active = False
    last_smile_raw = False
    last_mouth_rect = None
    last_smile_rect = None
    last_trigger_t = 0.0
    smile_events = 0

    last_fps_t = time.time()
    fps = 0.0
    fps_frames = 0

    def build_icons(W, H):  # prepare bottom-right icon sprites (once)
        nonlocal icons_ready
        size = 44
        gap = 10
        margin = 16
        x0 = W - margin - (size * 3 + gap * 2)
        y0 = H - margin - size

        hat_ic = fit_icon(hat, size)
        glasses_ic = fit_icon(glasses, size)
        beard_ic = fit_icon(beard, size)

        icons[:] = [
            {"key": "hat", "rect": (x0 + 0 * (size + gap), y0, size, size), "on": hat_ic, "off": make_gray_icon(hat_ic)},
            {"key": "glasses", "rect": (x0 + 1 * (size + gap), y0, size, size), "on": glasses_ic, "off": make_gray_icon(glasses_ic)},
            {"key": "beard", "rect": (x0 + 2 * (size + gap), y0, size, size), "on": beard_ic, "off": make_gray_icon(beard_ic)},
        ]
        icons_ready = True

    def spawn_snowflake(W, H):  # spawn one falling snowflake (limited count)
        if len(snow) >= SNOW_MAX:
            return
        idx = random.randrange(len(snow_imgs))
        sprite = snow_imgs[idx]
        h0, w0 = sprite.shape[:2]
        base = random.uniform(0.06, 0.10) * W
        scale = base / w0
        w = int(w0 * scale)
        h = int(h0 * scale)
        x = random.randint(PANEL_W + 8, max(PANEL_W + 8, W - w - 8))
        y = -h
        speed = random.uniform(SNOW_SPEED_MIN, SNOW_SPEED_MAX)
        snow.append({"x": x, "y": y, "w": w, "h": h, "v": speed, "idx": idx, "hit": False})

    def spawn_runner(W, H, kind):  # spawn reindeer/santa runner (resized once for speed)
        if len(runners) >= MAX_RUNNERS:
            return
        sprite = santa_img if kind == "santa" else reindeer_img
        h0, w0 = sprite.shape[:2]
        target_w = int((SANTA_W_REL if kind == "santa" else REINDEER_W_REL) * W)
        scale = target_w / max(1, w0)
        w = int(w0 * scale)
        h = int(h0 * scale)
        y = int(0.12 * H) if kind == "santa" else int(random.uniform(0.14, 0.32) * H)
        start_x = -int(RUNNER_START_INSIDE * w)
        v = (SANTA_SPEED if kind == "santa" else REINDEER_SPEED)
        sprite_resized = resize_bgra_cached(sprite, w, h)
        runners.append({"x": float(start_x), "y": y, "w": w, "h": h, "v": v, "sprite": sprite_resized, "kind": kind})

    running = True
    while running:  # main loop: capture -> detect -> render -> UI
        if pending_frame is not None:
            frame = pending_frame
            pending_frame = None
            ok = True
        else:
            ok, frame = cap.read()  # read webcam frame
        if not ok:
            break

        frame = cv2.flip(frame, 1)  # mirror view (selfie)
        H, W = frame.shape[:2]
        if not icons_ready:
            build_icons(W, H)
            icons_ready = True

        while clicks:  # handle queued mouse clicks (panel + icons)
            cx, cy = clicks.pop(0)

            clicked = False
            for ic in icons:
                if in_rect(cx, cy, ic["rect"]):
                    states[ic["key"]] = not states.get(ic["key"], False)
                    clicked = True
                    break
            if clicked:
                continue

            for b in buttons:
                if in_rect(cx, cy, b["rect"]):
                    if b["kind"] == "toggle":
                        states[b["key"]] = not states.get(b["key"], False)
                        '''
                        if b["key"] == "sepia" and states["sepia"]:
                            states["border"] = False
                        if b["key"] == "border" and states["border"]:
                            states["sepia"] = False
                        '''
                        if b["key"] == "smile" and not states["smile"]:
                            smile_hist = deque([0] * SMILE_HIST_LEN, maxlen=SMILE_HIST_LEN)
                            smile_active = False
                            last_smile_raw = False
                    else:
                        if b["key"] == "snow":
                            spawn_snowflake(W, H)
                        elif b["key"] == "quit":
                            running = False
                    break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # grayscale for Haar detectors

        just_activated = False  # becomes True when score crosses ON threshold (edge trigger)
        if frame_i % DETECT_EVERY_N == 0:  # run detectors every N frames for speed
            face_raw = detect_largest_face(gray, face_cascade)
            face_s = smooth_rect(face_s, face_raw, FACE_SMOOTH)

            eyes_full = []
            if face_s is not None:  # overlay accessories using smoothed face/eyes anchors
                fx, fy, fw, fh = face_s
                roi = gray[fy:fy + fh, fx:fx + fw]
                eyes = detect_eyes(roi, eye_cascade)
                for ex, ey, ew, eh in eyes:
                    eyes_full.append((fx + ex, fy + ey, ew, eh))

            if len(eyes_full) >= 2:
                ex1, ey1, ew1, eh1 = eyes_full[0]
                ex2, ey2, ew2, eh2 = eyes_full[1]
                c1 = (ex1 + ew1 / 2.0, ey1 + eh1 / 2.0)
                c2 = (ex2 + ew2 / 2.0, ey2 + eh2 / 2.0)
                mid = ((c1[0] + c2[0]) / 2.0, (c1[1] + c2[1]) / 2.0)
                dist = max(1.0, ((c2[0] - c1[0]) ** 2 + (c2[1] - c1[1]) ** 2) ** 0.5)
                eyes_mid_s = smooth_point(eyes_mid_s, mid, EYE_SMOOTH)
                eye_dist_s = smooth_value(eye_dist_s, dist, EYE_SMOOTH)

            if states.get("smile", False) and face_s is not None:
                fx, fy, fw, fh = face_s
                face_roi = gray[fy:fy + fh, fx:fx + fw]
                last_smile_raw, mouth_rect, smile_rect = detect_smile_mouth_balanced(face_roi, smile_cascade)
                last_mouth_rect = (fx + mouth_rect[0], fy + mouth_rect[1], mouth_rect[2], mouth_rect[3]) if mouth_rect is not None else None
                last_smile_rect = (fx + smile_rect[0], fy + smile_rect[1], smile_rect[2], smile_rect[3]) if smile_rect is not None else None
                smile_hist.append(1 if last_smile_raw else 0)  # push current vote into history
            else:
                last_smile_raw = False
                last_mouth_rect = None
                last_smile_rect = None
                smile_hist.append(0)

            score = int(sum(smile_hist))  # sum of last N votes (e.g. 0..HIST_LEN)
            if (not smile_active) and score >= SMILE_SCORE_ON:
                smile_active = True
                just_activated = True
            elif smile_active and score <= SMILE_SCORE_OFF:
                smile_active = False

        frame_i += 1

        out = frame.copy()  # render target
        if states.get("sepia", False):  # apply selected filter
            out = filter_sepia(out)
        # change to elif if we want the filters to be mutually exclusive
        if states.get("border", False):
            panel_w = min(PANEL_W, out.shape[1])
            out = filter_noel_border_rg(out, x0=panel_w)

        if face_s is not None:
            fx, fy, fw, fh = face_s
            face_cx = fx + fw / 2.0
            anchor_x = eyes_mid_s[0] if eyes_mid_s is not None else face_cx

            if states.get("hat", False):
                hat_w = int(HAT_W_SCALE * fw)
                hh0, hw0 = hat.shape[:2]
                hat_h = int(hh0 * (hat_w / hw0))
                face_anchor_x = anchor_x
                face_anchor_y = fy + HAT_FACE_Y_REL * fh
                hx = int(face_anchor_x - HAT_ANCHOR_NORM_X * hat_w + HAT_X_OFF * hat_w)
                hy = int(face_anchor_y - HAT_ANCHOR_NORM_Y * hat_h + HAT_Y_OFF * hat_h)
                hat_box = smooth_rect(hat_box, (hx, hy, hat_w, hat_h), BOX_SMOOTH)
                if hat_box is not None:
                    hx, hy, hat_w, hat_h = hat_box
                    overlay_bgra(out, hat, hx, hy, hat_w, hat_h)

            if states.get("glasses", False) and eyes_mid_s is not None and eye_dist_s is not None:
                gh0, gw0 = glasses.shape[:2]
                sprite_lens_dist = GLASSES_LENS_DIST_NORM * gw0
                scale = (eye_dist_s / max(1.0, sprite_lens_dist)) * 1.05
                g_w = int(gw0 * scale)
                g_h = int(gh0 * scale)
                midx = GLASSES_MID_NORM[0] * g_w
                midy = GLASSES_MID_NORM[1] * g_h
                gx = int(eyes_mid_s[0] - midx + GLASSES_X_OFF * g_w)
                gy = int(eyes_mid_s[1] - midy + GLASSES_Y_OFF * g_h)
                glasses_box = smooth_rect(glasses_box, (gx, gy, g_w, g_h), BOX_SMOOTH)
                if glasses_box is not None:
                    gx, gy, g_w, g_h = glasses_box
                    overlay_bgra(out, glasses, gx, gy, g_w, g_h)

            if states.get("beard", False):
                nose_x = eyes_mid_s[0] if eyes_mid_s is not None else face_cx
                nose_y = fy + NOSE_Y_REL * fh
                bh0, bw0 = beard.shape[:2]
                b_w = int(BEARD_W_SCALE * fw)
                b_h = int(bh0 * (b_w / bw0))
                mx = int(nose_x - BEARD_NOSE_NORM[0] * b_w + BEARD_X_OFF * b_w)
                my = int(nose_y - BEARD_NOSE_NORM[1] * b_h + BEARD_Y_OFF * b_h)
                beard_box = smooth_rect(beard_box, (mx, my, b_w, b_h), BOX_SMOOTH)
                if beard_box is not None:
                    mx, my, b_w, b_h = beard_box
                    overlay_bgra(out, beard, mx, my, b_w, b_h)

        new_snow = []  # update snow: fall + hit-test + draw
        for s in snow:
            s["y"] = int(s["y"] + s["v"])
            if s["y"] > H:
                continue
            if face_s is not None and rects_intersect((s["x"], s["y"], s["w"], s["h"]), face_s):  # hit-test snow vs face box -> swap to tinted sprite
                s["hit"] = True
            sprite = snow_hit[s["idx"]] if s["hit"] else snow_imgs[s["idx"]]
            overlay_bgra(out, sprite, s["x"], s["y"], s["w"], s["h"])
            new_snow.append(s)
        snow = new_snow

        now = time.time()
        if states.get("smile", False) and just_activated and (now - last_trigger_t) >= SMILE_COOLDOWN_S:  # on smile trigger: spawn a runner
            last_trigger_t = now
            smile_events += 1
            kind = "santa" if (random.random() < SANTA_PROB) else "reindeer"
            spawn_runner(W, H, kind)  # add a moving sprite (reindeer/santa) into runners list

        new_runners = []  # update runners: move + draw + remove off-screen
        for r in runners:  # per-frame animate runners list
            r["x"] += r["v"]
            overlay_bgra(out, r["sprite"], int(r["x"]), r["y"], r["w"], r["h"], alpha_mul=RUNNER_ALPHA)  # draw runner sprite (pre-resized) with alpha
            if r["x"] < W + r["w"] + 40:  # keep runner until it fully exits the right side
                new_runners.append(r)
        runners = new_runners

        fps_frames += 1
        dt = now - last_fps_t
        if dt >= 0.5:
            fps = fps_frames / dt
            fps_frames = 0
            last_fps_t = now

        # UI
        draw_accessory_icons(out, icons, states)  # UI: bottom-right accessory icons
        draw_left_panel(out, buttons, states, mouse_xy)  # UI: left control panel

        
        # Debug: draw smile ROI + detection box
        if states.get("debug", False) and states.get("smile", False) and last_mouth_rect is not None:
            mx, my, mw, mh = last_mouth_rect
            cv2.rectangle(out, (mx, my), (mx + mw, my + mh), (0, 255, 255), 2)
            if last_smile_rect is not None:
                sx, sy, sw, sh = last_smile_rect
                color = (255, 255, 0) if last_smile_raw else (0, 0, 255)
                cv2.rectangle(out, (sx, sy), (sx + sw, sy + sh), color, 2)

        if states.get("debug", False):  # debug overlay (optional)
            score = int(sum(smile_hist))
            dbg = [
                "FPS: %.1f" % fps,
                "Snow: %d/%d" % (len(snow), SNOW_MAX),
                "Runners: %d/%d" % (len(runners), MAX_RUNNERS),
                "Smile raw: %s" % ("true" if last_smile_raw else "false"),
                "Smile score: %d/%d" % (score, SMILE_HIST_LEN),
                "Smile active: %s" % ("yes" if smile_active else "no"),
                "Smile events: %d" % smile_events,
            ]
            draw_debug_box(out, dbg)

        cv2.imshow(win, out)  # show frame
        key = cv2.waitKey(1) & 0xFF  # keyboard input
        if key in (ord('q'), 27):
            running = False

    cap.release()  # release webcam
    cv2.destroyAllWindows()  # close windows


if __name__ == "__main__":
    main()
