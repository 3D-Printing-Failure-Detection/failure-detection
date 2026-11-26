"""Shared look for the simulation videos: 1080p dark theme, fonts, panels, tags, animated text and bars, and a
writer that holds, cross-fades and eases between frames."""
import textwrap

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS = 1920, 1080, 30
BG0, BG1 = (9, 12, 20), (20, 27, 43)                          # background gradient, top -> bottom
PANEL, PANEL2, EDGE = (24, 30, 44), (32, 40, 58), (52, 62, 84)
TEXT, MUTED, DIM = (238, 241, 246), (150, 160, 178), (92, 102, 122)
OK, WARN, ALARM, BLUE = (58, 205, 125), (246, 180, 60), (240, 72, 72), (96, 156, 255)
TEAL, VIOLET, PINK = (56, 196, 168), (160, 120, 255), (255, 110, 170)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
_fonts = {}


def font(size, bold=False, mono=False):
    k = (size, bold, mono)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(MONO if mono else (BOLD if bold else FONT), size)
    return _fonts[k]


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


_bg = None


def background():
    """Vertical gradient with a soft glow, as a fresh RGB image."""
    global _bg
    if _bg is None:
        y = np.linspace(0, 1, H)[:, None, None]
        g = np.array(BG0) * (1 - y) + np.array(BG1) * y
        g = np.repeat(g, W, 1)
        yy, xx = np.mgrid[0:H, 0:W]
        glow = np.exp(-(((xx - W * 0.78) / 700) ** 2 + ((yy - H * 0.1) / 420) ** 2))[..., None]
        g = g + glow * np.array([30, 40, 80])
        _bg = Image.fromarray(g.clip(0, 255).astype(np.uint8))
    return _bg.copy()


def center_text(d, y, t, f, fill, x0=0, x1=W):
    d.text(((x0 + x1 - d.textlength(t, font=f)) / 2, y), t, font=f, fill=fill)


def panel(d, box, fill=PANEL, r=18, edge=EDGE):
    d.rounded_rectangle(box, r, fill=fill, outline=edge, width=2)


def tag(d, xy, text, color, size=18, fg=(10, 12, 18)):
    """A pill with text; returns its right edge."""
    f = font(size, True)
    x, y = xy
    tw = d.textlength(text, font=f)
    d.rounded_rectangle((x, y, x + tw + 2 * size * 0.7, y + size * 1.6), size * 0.8, fill=color)
    d.text((x + size * 0.7, y + size * 0.27), text, font=f, fill=fg)
    return x + tw + 2 * size * 0.7


def wrap(d, xy, text, f, fill, width_px, gap=8, max_chars=None):
    """Word-wrapped text; returns the y after the last line."""
    x, y = xy
    for para in text.split("\n"):
        line = ""
        for w in para.split():
            t = (line + " " + w).strip()
            if d.textlength(t, font=f) > width_px and line:
                d.text((x, y), line, font=f, fill=fill)
                y += f.size + gap
                line = w
            else:
                line = t
        d.text((x, y), line, font=f, fill=fill)
        y += f.size + gap
    return y


def typed(text, t, cps=60):
    """The first part of text, as typed after t seconds at cps characters per second."""
    return text[:max(0, int(t * cps))]


def chapter(d, num, title, sub=None, t=1.0):
    """Top-left chapter header: number chip and title, sliding in during the first 0.5 s."""
    a = ease(t / 0.5)
    x = 60 - 40 * (1 - a)
    col = tuple(int(c * a + b * (1 - a)) for c, b in zip(TEXT, BG0))
    tag(d, (x, 44), f"{num:02d}", BLUE, 22)
    d.text((x + 84, 38), title, font=font(42, True), fill=col)
    if sub:
        d.text((x + 86, 94), sub, font=font(24), fill=tuple(int(c * a + b * (1 - a)) for c, b in zip(MUTED, BG0)))


def paste_fit(img, im, box, radius=14, border=None):
    """Paste im scaled to fill box (cropped to aspect), with rounded corners."""
    x0, y0, x1, y1 = map(int, box)
    bw, bh = x1 - x0, y1 - y0
    if isinstance(im, np.ndarray):
        im = Image.fromarray(im)
    s = max(bw / im.width, bh / im.height)
    im = im.resize((max(bw, int(round(im.width * s))), max(bh, int(round(im.height * s)))), Image.LANCZOS)
    l, t = (im.width - bw) // 2, (im.height - bh) // 2
    im = im.crop((l, t, l + bw, t + bh)).convert("RGB")
    m = Image.new("L", (bw, bh), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, bw - 1, bh - 1), radius, fill=255)
    img.paste(im, (x0, y0), m)
    if border:
        ImageDraw.Draw(img).rounded_rectangle((x0, y0, x1, y1), radius, outline=border, width=3)


def shadow_box(img, box, r=18, blur=18, alpha=140):
    x0, y0, x1, y1 = map(int, box)
    pad = blur * 2
    sh = Image.new("L", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), 0)
    ImageDraw.Draw(sh).rounded_rectangle((pad, pad + 8, pad + x1 - x0, pad + y1 - y0 + 8), r, fill=alpha)
    sh = sh.filter(ImageFilter.GaussianBlur(blur))
    img.paste((0, 0, 0), (x0 - pad, y0 - pad), sh)


def bars(d, box, items, t, maxv=None, fmt="{:g}", label_w=520, size=30):
    """Horizontal bars growing in over t in [0, 1]: items = [(label, value, color, note)]."""
    x0, y0, x1, y1 = box
    maxv = maxv or max(v for _, v, _, _ in items)
    rowh = (y1 - y0) / len(items)
    for k, (lab, v, c, note) in enumerate(items):
        y = y0 + k * rowh
        a = ease(t * 1.6 - k * 0.12)
        d.text((x0, y + rowh / 2 - size * 0.62), lab, font=font(size - 4), fill=TEXT)
        bx0, bx1 = x0 + label_w, x1 - 190
        bh = min(rowh * 0.56, 54)
        d.rounded_rectangle((bx0, y + (rowh - bh) / 2, bx1, y + (rowh + bh) / 2), bh / 2, fill=(36, 44, 62))
        wv = (bx1 - bx0) * v / maxv * a
        if wv > bh:
            d.rounded_rectangle((bx0, y + (rowh - bh) / 2, bx0 + wv, y + (rowh + bh) / 2), bh / 2, fill=c)
        d.text((bx1 + 20, y + rowh / 2 - size * 0.62), fmt.format(v * a if a < 1 else v), font=font(size, True), fill=c)
        if note and a >= 1:
            d.text((bx0 + 18, y + rowh / 2 - 12), note, font=font(19, True), fill=(12, 14, 20))


class Writer:
    """mp4 writer with hold / cross-fade helpers. scenes are functions t -> frame (np.uint8 HxWx3)."""

    def __init__(self, path, fps=FPS, crf=23):
        self.w = imageio.get_writer(path, fps=fps, codec="libx264", quality=None, pixelformat="yuv420p",
                                    macro_block_size=8, output_params=["-crf", str(crf), "-preset", "medium"])
        self.fps, self.last, self.n = fps, None, 0

    def add(self, frame):
        f = np.asarray(frame.convert("RGB") if isinstance(frame, Image.Image) else frame, dtype=np.uint8)
        self.w.append_data(f)
        self.last, self.n = f, self.n + 1

    def scene(self, fn, secs, fade_in=0.4):
        """Render fn(t) for t in [0, secs); the first fade_in seconds cross-fade from the previous frame."""
        n = max(1, int(round(secs * self.fps)))
        prev = self.last
        for i in range(n):
            t = i / self.fps
            f = fn(t)
            f = np.asarray(f.convert("RGB") if isinstance(f, Image.Image) else f, dtype=np.uint8)
            if prev is not None and t < fade_in:
                a = ease(t / fade_in)
                f = (prev.astype(np.float32) * (1 - a) + f.astype(np.float32) * a).astype(np.uint8)
            self.add(f)

    def close(self):
        self.w.close()
        return self.n / self.fps


def title_card(title, sub, chips, t, chip_colors=None):
    """Opening card: big title, subtitle, and a flow of chips joined by arrows that appear one by one."""
    img = background()
    d = ImageDraw.Draw(img)
    a = ease(t / 0.6)
    center_text(d, 300 - 20 * (1 - a), title, font(76, True), tuple(int(c * a) for c in TEXT))
    center_text(d, 410, sub, font(30), tuple(int(c * a) for c in MUTED))
    f = font(28, True)
    ws = [d.textlength(c, font=f) + 60 for c in chips]
    gap = 70
    x = (W - sum(ws) - gap * (len(chips) - 1)) / 2
    cols = chip_colors or [BLUE] * len(chips)
    for k, (c, w) in enumerate(zip(chips, ws)):
        b = ease((t - 0.6 - 0.35 * k) / 0.35)
        if b <= 0:
            break
        y = 560 + 20 * (1 - b)
        col = tuple(int(v * b + q * (1 - b)) for v, q in zip(cols[k], BG1))
        d.rounded_rectangle((x, y, x + w, y + 72), 36, fill=col)
        d.text((x + 30, y + 19), c, font=f, fill=(10, 12, 18))
        if k:
            ax = x - gap
            d.line((ax + 14, y + 36, x - 16, y + 36), fill=MUTED, width=4)
            d.polygon([(x - 14, y + 36), (x - 28, y + 26), (x - 28, y + 46)], fill=MUTED)
        x += w + gap
    return img


def end_card(lines, sub, t):
    img = background()
    d = ImageDraw.Draw(img)
    y = 330
    for k, (txt, c, sz) in enumerate(lines):
        a = ease((t - 0.25 * k) / 0.5)
        center_text(d, y + 16 * (1 - a), txt, font(sz, True), tuple(int(v * a + q * (1 - a)) for v, q in zip(c, BG0)))
        y += sz + 26
    y += 30
    a = ease((t - 0.25 * len(lines)) / 0.6)
    for para in sub:
        for ln in textwrap.wrap(para, 100):
            center_text(d, y, ln, font(26), tuple(int(v * a + q * (1 - a)) for v, q in zip(MUTED, BG0)))
            y += 40
        y += 10
    return img
