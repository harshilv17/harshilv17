# /// script
# dependencies = ["numpy", "pillow"]
# ///
"""Draws the README art. Every frame is a grid of text characters.

Roots are first principles, branches are the system, blossoms are the product.
Light starts at the roots and travels up.

uv run art/scene.py               renders every scene to .avif, plus a .webp still
uv run art/scene.py garden        renders one scene (garden reads the public GitHub profile)
uv run art/scene.py still 0.1     renders one still per scene to preview-*.png
"""
import re
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent
CW, CH = 8, 11  # one character cell, in pixels
BG = np.array([8, 10, 14], float)
RAMP = " .:-=+*oxO#&8@"
WATER = " .-~=~+=*#"
EXTRA = "'`,/|"
GLYPHS = "".join(dict.fromkeys(RAMP + WATER + EXTRA))
SECONDS = 8  # every scene loops
FPS = {"tree": 10, "garden": 8}
TAU = 2 * np.pi

FONT = next(p for p in ("/System/Library/Fonts/Menlo.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf") if Path(p).exists())


def atlas():
    font = ImageFont.truetype(FONT, 11, index=1 if FONT.endswith("ttc") else 0)
    tiles = []
    for g in GLYPHS:
        im = Image.new("L", (CW, CH), 0)
        ImageDraw.Draw(im).text((CW / 2, CH / 2), g, 255, font=font, anchor="mm")
        tiles.append(np.asarray(im, float) / 255)
    return np.stack(tiles)


ATLAS = atlas()
IDX = lambda s: np.array([GLYPHS.index(c) for c in s])
RAMP_I, WATER_I = IDX(RAMP), IDX(WATER)


def noise(x, y, seed, wrap=0):
    """Smooth value noise. `wrap` makes it repeat every `wrap` units of x."""
    xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - xi, y - yi
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)

    def h(a, b):
        a = a % wrap if wrap else a
        n = np.sin(a * 127.1 + b * 311.7 + seed * 74.7) * 43758.5453
        return n - np.floor(n)

    top = h(xi, yi) * (1 - fx) + h(xi + 1, yi) * fx
    bot = h(xi, yi + 1) * (1 - fx) + h(xi + 1, yi + 1) * fx
    return top * (1 - fy) + bot * fy


def smooth(a, b, x):
    k = np.clip((x - a) / (b - a), 0, 1)
    return k * k * (3 - 2 * k)


class Canvas:
    """Colour per cell (0..1 rgb). The glyph is chosen from its brightness."""

    def __init__(self, cols, rows):
        self.cols, self.rows = cols, rows
        c, r = np.meshgrid(np.arange(cols), np.arange(rows))
        self.x, self.y = (c + 0.5) * CW, (r + 0.5) * CH
        self.rgb = np.zeros((rows, cols, 3))
        self.water = np.zeros((rows, cols), bool)
        self.force = {}  # (row, col) -> glyph

    def add(self, lum, color):
        self.rgb += lum[..., None] * np.asarray(color, float) / 255

    def over(self, alpha, lum, color):
        a = alpha[..., None]
        self.rgb = self.rgb * (1 - a) + a * lum[..., None] * np.asarray(color, float) / 255

    def dot(self, x, y, lum, color, glyph):
        c, r = int(x // CW), int(y // CH)
        if 0 <= c < self.cols and 0 <= r < self.rows and lum > 0.05:
            self.rgb[r, c] = np.maximum(self.rgb[r, c], lum * np.asarray(color, float) / 255)
            self.force[r, c] = glyph

    def image(self):
        rgb = np.clip(self.rgb, 0, 1.15)
        lum = rgb.max(-1)
        g = RAMP_I[np.clip((lum ** 0.8 * (len(RAMP) - 1)).round().astype(int), 0, len(RAMP) - 1)]
        w = WATER_I[np.clip((lum ** 0.8 * (len(WATER) - 1)).round().astype(int), 0, len(WATER) - 1)]
        g = np.where(self.water, w, g)
        for (r, c), ch in self.force.items():
            g[r, c] = GLYPHS.index(ch)
        mask = ATLAS[g].transpose(0, 2, 1, 3).reshape(self.rows * CH, self.cols * CW)
        ink = np.repeat(np.repeat(np.clip(rgb * 1.25, 0, 1), CH, 0), CW, 1)
        glow = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype("uint8")).resize((self.cols * CW, self.rows * CH), Image.BICUBIC)
        out = BG + np.asarray(glow, float) * 0.2 + mask[..., None] * ink * 255
        return Image.fromarray(np.clip(out, 0, 255).astype("uint8"))


# ---------------------------------------------------------------- pieces

PINK, IVORY, AMBER = (255, 158, 196), (255, 236, 205), (255, 188, 110)
TEAL, VIOLET, GOLD = (64, 240, 190), (176, 96, 255), (255, 200, 120)


def stars(cv, t, horizon, n=260, seed=3):
    rng = np.random.default_rng(seed)
    for x, y, p, b in zip(rng.uniform(0, cv.cols * CW, n), rng.uniform(0, horizon, n) ** 1.0, rng.random(n), rng.uniform(0.15, 0.6, n)):
        k = b * (0.65 + 0.35 * np.sin(TAU * (t * (1 + int(p * 3)) + p)))
        if cv.rgb[int(y // CH), int(x // CW)].max() < 0.07:
            cv.dot(x, y, k, (205, 215, 235), "+" if b > 0.5 else ".")


def moon(cv, t, cx, cy, rad):
    dx, dy = (cv.x - cx) / rad, (cv.y - cy) / rad
    d = np.hypot(dx, dy)
    z = np.sqrt(np.clip(1 - d * d, 0, 1))
    lon, lat = np.arctan2(dx, z + 1e-6), np.arcsin(np.clip(dy, -1, 1))
    u = lon / (TAU / 6) * 4 + t * 4  # surface repeats every 60 degrees, so the loop closes
    tex = 0.6 * noise(u, lat * 3.4 + 9, 5, 4) + 0.4 * noise(u * 3, lat * 8 + 5, 8, 12)
    light = np.clip(dx * 0.35 - dy * 0.45 + z * 0.85, 0, 1)
    lum = light * (0.38 + 0.85 * smooth(0.28, 0.72, tex))
    warm = np.array(IVORY)[None, None] * smooth(0.3, 0.6, tex)[..., None] + np.array(AMBER)[None, None] * (1 - smooth(0.3, 0.6, tex))[..., None]
    a = (d < 1).astype(float)
    cv.rgb = cv.rgb * (1 - a[..., None]) + a[..., None] * lum[..., None] * warm / 255
    cv.add(np.where(d >= 1, 0.20 * np.exp(-(d - 1) * 4.5), 0), AMBER)


def aurora(cv, t, horizon, clear=None):
    fade = np.ones_like(cv.x)
    if clear:
        cx = clear
        fade = fade * (1 - 0.97 * np.exp(-(((cv.x - cx) / 470) ** 4)))
    for i, (base, amp, col, tall) in enumerate([(0.74, 0.09, TEAL, 105), (0.52, 0.12, VIOLET, 150), (0.86, 0.05, (90, 190, 255), 70)]):
        yb = horizon * (base + amp * np.sin(cv.x / (150 + 40 * i) + TAU * t + i * 2) + 0.045 * np.sin(cv.x / 47 - TAU * t + i))
        up = yb - cv.y
        body = np.where(up > 0, 0.75 * np.exp(-up / tall) + 0.6 * np.exp(-up / 22), np.exp(up / 9))
        sway = cv.x + 16 * np.sin(TAU * t + cv.x / 90 + i)
        rays = 0.18 + 1.05 * noise(sway / 15, np.full_like(cv.x, i * 7.0), 11 + i) ** 1.5
        cv.add(0.85 * fade * body * rays * smooth(0, 0.15 * horizon, cv.y), col)


def limbs(x, y, ang, length, width, depth, spread, seed, down=False):
    """Forking strokes from one point. Each keeps its distance from that point."""
    rng = np.random.default_rng(seed)
    segs, tips = [], []

    def grow(x, y, ang, length, width, depth, dist):
        x2, y2 = x + np.cos(ang) * length, y - np.sin(ang) * length * (0.62 if down else 0.86)
        segs.append((x, y, x2, y2, width, dist, length))
        if depth == 0:
            tips.append((x2, y2, dist + length))
            return
        for f in (-1, 0.1, 1) if depth >= 3 else (-1, 1):
            grow(x2, y2, ang + f * rng.uniform(*spread), length * rng.uniform(0.7, 0.86), width * 0.6, depth - 1, dist + length)

    grow(x, y, ang, length, width, depth, 0)
    return segs, tips


BASE = (840, 446)
BRANCHES, TIPS = limbs(*BASE, np.pi / 2 + 0.03, 122, 30, 4, (0.38, 0.70), 12)
ROOTS = [s for i, (a, size) in enumerate(((-0.30, 138), (-0.82, 98), (-1.50, 124), (-2.25, 92), (-2.86, 130))) for s in limbs(BASE[0] + (2 - i) * 9, BASE[1] - 4, a, size, 10, 3, (0.2, 0.5), 30 + i, down=True)[0]]


def pulse(dist, t):
    """Light moving up the tree. `dist` is negative in the roots."""
    return np.clip(np.cos(TAU * (dist / 380 - 2 * t)), 0, 1) ** 7


def stroke(cv, seg, t, sign, base, lift, color):
    x1, y1, x2, y2, w, dist, length = seg
    dx, dy = x2 - x1, y2 - y1
    k = np.clip(((cv.x - x1) * dx + (cv.y - y1) * dy) / (dx * dx + dy * dy), 0, 1)
    ox = cv.x - x1 - k * dx
    d = np.hypot(ox, cv.y - y1 - k * dy)
    hit = d < np.maximum(w * (1 - 0.4 * k), 4.6)
    grain = 0.55 + 0.6 * noise(cv.x / 6, cv.y / 30, 31)
    lit = pulse(sign * (dist + k * length), t)
    lum = base * grain * (0.6 + 0.8 * np.clip(0.5 + ox / (2 * w), 0, 1)) + lift * lit
    warm = np.array(color)[None, None] * (1 - lit[..., None]) + np.array(GOLD)[None, None] * lit[..., None]
    a = hit[..., None]
    cv.rgb = np.where(a, lum[..., None] * warm / 255, cv.rgb)
    cv.water &= ~hit


def tree(cv, t, horizon):
    for seg in BRANCHES:
        stroke(cv, seg, t, 1, 0.74, 0.55, (196, 138, 112))
    rng = np.random.default_rng(5)
    for bx, by, dist in TIPS:
        for _ in range(6):
            ox, oy, r, p = rng.normal(0, 34), rng.normal(0, 24), rng.uniform(11, 27), rng.random()
            x = bx + ox + 5 * np.sin(TAU * t + p * 3 + by / 90)
            y = by + oy + 2 * np.sin(TAU * t + p * TAU)
            dx, dy = (cv.x - x) / r, (cv.y - y) / (r * 0.85)
            lum = np.clip(0.46 + 0.32 * dx - 0.34 * dy, 0.12, 1.1) * (0.72 + 0.4 * noise(cv.x / 9, cv.y / 9, 40))
            lum = lum * (0.92 + 0.45 * pulse(dist + 30, t))
            tint = np.array(PINK) * (1 - 0.35 * p) + np.array([255, 226, 238]) * 0.35 * p
            cv.over((np.hypot(dx, dy) < 1).astype(float), lum, tint)
    bank = horizon - 20 * np.exp(-(((cv.x - BASE[0]) / 190) ** 2)) - 4 * noise(cv.x / 18, np.zeros_like(cv.x), 44)
    cv.over(((cv.y > bank) & (cv.y < horizon + 4) & (abs(cv.x - BASE[0]) < 420)).astype(float), 0.16 + 0.3 * noise(cv.x / 10, cv.y / 8, 45), (190, 130, 140))


def roots(cv, t):
    for seg in ROOTS:
        stroke(cv, seg, t, -1, 0.44, 0.62, (214, 156, 104))


def petals(cv, t, x0, y0, horizon, n):
    """Blown off the tree, across the sky, onto the water."""
    rng = np.random.default_rng(9)
    for _ in range(n):
        px, py, p, s = rng.uniform(*x0), rng.uniform(*y0), rng.random(), rng.uniform(0.5, 1)
        k = (t + p) % 1
        x = px + k * 820 * s + 16 * np.sin(TAU * (2 * k + p))
        y = py + (horizon + 60 * s - py) * k ** 1.35 + 14 * np.sin(TAU * (3 * k + p))
        cv.dot(x, y, 0.95 * np.sin(np.pi * min(k * 1.05, 1)) ** 0.6, PINK, "*'`,o"[int(p * 5)])


def water(cv, t, horizon, strength=1.0):
    """Mirror whatever is above the horizon, broken up by moving ripples."""
    first = int(horizon // CH)
    src = cv.rgb.copy()
    for r in range(first, cv.rows):
        depth = r - first
        up = max(first - 1 - int(depth * 2.6), 0)
        y = cv.y[r]
        wob = (1.5 + depth * 0.55) * np.sin(cv.x[r] / 38 + depth * 1.9 + TAU * t * (1 + depth % 2))
        cols = np.clip(np.arange(cv.cols) + wob.round().astype(int), 0, cv.cols - 1)
        ripple = 0.5 + 0.5 * np.sin(cv.x[r] / (23 + depth * 2.2) - TAU * t * (1 + depth % 3) + depth * 2.7 + 2.2 * noise(cv.x[r] / 60, y / 14, 50))
        gain = strength * (0.35 + 0.85 * smooth(0.25, 0.8, ripple)) * (1 - 0.035 * depth)
        cv.rgb[r] = src[up, cols] * gain[:, None]
        cv.rgb[r] += (0.13 * smooth(0.55, 1, ripple))[:, None] * np.array([110, 165, 205]) / 255
        cv.water[r] = True
    cv.force = {k: v for k, v in cv.force.items() if k[0] < first}


# ---------------------------------------------------------------- scenes


def hero(t):
    cv, horizon = Canvas(210, 62), 41 * CH
    aurora(cv, t, horizon, clear=840)
    cv.rgb *= 0.5
    moon(cv, t, 1400, 132, 84)
    tree(cv, t, horizon)
    stars(cv, t, horizon)
    water(cv, t, horizon, 0.5)
    roots(cv, t)
    petals(cv, t, (560, 1120), (80, 330), horizon, 130)
    return cv.image()


def calendar():
    """The last year of contributions by week, read from the public profile so the total matches it."""
    with urllib.request.urlopen("https://github.com/users/harshilv17/contributions", timeout=30) as reply:
        page = reply.read().decode()
    dates = {}
    for cell in re.findall(r"<td[^>]*data-date=[^>]*>", page):
        dates[re.search(r' id="([^"]+)"', cell)[1]] = re.search(r'data-date="([^"]+)"', cell)[1]
    counts = {}
    for cell, n in re.findall(r'<tool-tip[^>]*for="([^"]+)"[^>]*>\s*(No|[\d,]+) contribution', page):
        counts[dates[cell]] = 0 if n == "No" else int(n.replace(",", ""))
    total = int(re.search(r"([\d,]+)\s+contributions?\s+in the last year", page)[1].replace(",", ""))
    if sum(counts.values()) != total:
        raise SystemExit(f"days add up to {sum(counts.values())}, but GitHub says {total}: the page layout changed")
    weeks = []
    for day in sorted(counts):
        weekday = date.fromisoformat(day).isoweekday() % 7
        if weekday == 0 or not weeks:
            weeks.append([])
        weeks[-1].append({"date": day, "weekday": weekday, "contributionCount": counts[day]})
    return weeks


def garden(t, weeks):
    """Every week is a plant on the shore, every day a blossom on it. Busier means taller and brighter."""
    cv, shore = Canvas(210, 47), 35 * CH
    step, left = 1640 / len(weeks), 20
    aurora(cv, t, shore, clear=1050)
    cv.rgb *= 0.3
    moon(cv, t, 330, 178, 62)
    totals = [sum(d["contributionCount"] for d in w) for w in weeks]
    peak = max(totals)
    ground = shore - 5 - 6 * noise(cv.x / 30, np.zeros_like(cv.x), 71)
    cv.over(((cv.y > ground) & (cv.y < shore + 2 * CH)).astype(float), 0.10 + 0.16 * noise(cv.x / 9, cv.y / 7, 72), (150, 140, 150))
    month, labels = "", []
    for i, (week, total) in enumerate(zip(weeks, totals)):
        cx = left + (i + 0.5) * step
        if week[0]["date"][5:7] != month and i < len(weeks) - 1:
            month = week[0]["date"][5:7]
            labels.append((cx - 14, shore + 3, "JanFebMarAprMayJunJulAugSepOctNovDec"[int(month) * 3 - 3 : int(month) * 3], 17, (186, 190, 206)))
        if not total:
            cv.dot(cx, shore - CH, 0.3, (130, 170, 130), ",")
            continue
        tall = 34 + 250 * (total / peak) ** 0.5
        wind = lambda h: (h / 250) ** 1.5 * 9 * np.sin(TAU * (t - i / 26)) + 5 * np.sin(i * 2.3) * h / 200
        up = np.clip(shore - cv.y, 0, tall)
        stem = (abs(cv.x - cx - wind(up)) < 4.5) & (cv.y > shore - tall) & (cv.y < shore)
        light = np.clip(np.cos(TAU * (i / len(weeks) - t)), 0, 1) ** 30
        cv.over(stem.astype(float), 0.34 + 0.5 * light * np.ones_like(cv.x), np.array((120, 170, 130)) * (1 - light) + np.array(GOLD) * light)
        for d in week:
            n, k = d["contributionCount"], d["weekday"]
            if not n:
                continue
            level = min(np.log1p(n) / np.log1p(40), 1)
            h = tall * (0.30 + 0.70 * k / 6)
            x, y, r = cx + wind(h) + (7 if k % 2 else -7) * (k < 6), shore - h, 6 + 7 * level + tall / 38
            dx, dy = (cv.x - x) / r, (cv.y - y) / (r * 0.95)
            lum = np.clip((0.34 + 0.52 * level) + 0.26 * dx - 0.30 * dy, 0.1, 1.1) * (0.78 + 0.35 * noise(cv.x / 8, cv.y / 8, 40)) + 0.3 * light
            tint = np.array(PINK) * (1 - 0.5 * level**3) + np.array([255, 236, 244]) * 0.5 * level**3
            cv.over((np.hypot(dx, dy) < 1).astype(float), lum, tint * (1 - 0.7 * light) + np.array(GOLD) * 0.7 * light)
    stars(cv, t, shore - 60, 150)
    water(cv, t, shore + 2 * CH, 0.85)
    petals(cv, t, (300, 1500), (120, 320), shore, 46)
    active = sum(d["contributionCount"] > 0 for w in weeks for d in w)
    labels.append((22, 14, f"{sum(totals):,} contributions in the last year", 26, IVORY))
    labels.append((22, 48, f"{active} active days. Each plant is a week, each blossom a day.", 18, (160, 168, 188)))
    im = cv.image()
    for x, y, string, size, color in labels:
        ImageDraw.Draw(im).text((x, y), string, color, font=ImageFont.truetype(FONT, size))
    return im


SCENES = {"tree": hero, "garden": garden}


def frame(job):
    name, t, extra = job
    return SCENES[name](t, *extra)


if __name__ == "__main__":
    args = sys.argv[1:]
    still = float(args[1]) if args[:1] == ["still"] else None
    names = list(SCENES) if still is not None or not args else args
    extra = {n: (calendar(),) if n == "garden" else () for n in names}
    with ProcessPoolExecutor(max_workers=6) as pool:
        if still is not None:
            for n, im in zip(names, pool.map(frame, [(n, still, extra[n]) for n in names])):
                im.save(OUT / f"preview-{n}.png")
            sys.exit()
        for n in names:
            count = SECONDS * FPS[n]
            ims = list(pool.map(frame, [(n, i / count, extra[n]) for i in range(count)], chunksize=4))
            ims[0].save(OUT / f"{n}.webp", quality=70, method=6)
            # speed 4 takes longer than the default 6, but the file is smaller and sharper
            ims[0].save(OUT / f"{n}.avif", save_all=True, append_images=ims[1:], duration=1000 // FPS[n], quality=30, speed=4)
            print(n, ims[0].size, f"{(OUT / f'{n}.avif').stat().st_size / 1e3:.0f} KB")
