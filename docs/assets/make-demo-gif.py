#!/usr/bin/env python3
"""Render the README assets from real `mcpscope demo` output.

Nothing here is mocked: the script executes the built binary, parses the ANSI
it emits, and paints it into a terminal frame. Run from the repo root:

    go build -o /tmp/mcpscope .
    python3 docs/assets/make-demo-gif.py /tmp/mcpscope
"""
import os
import re
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
MONO_B = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

BG = (11, 15, 20)
PANEL = (14, 20, 28)
CHROME = (18, 26, 36)
BORDER = (30, 42, 56)
FG = (201, 214, 227)
WHITE = (255, 255, 255)
DIM = (107, 125, 144)
COLORS = {
    "31": (255, 107, 107),
    "32": (61, 220, 151),
    "33": (255, 200, 87),
    "36": (79, 209, 197),
}

FONT_SIZE = 15
LINE_H = 21
PAD = 26
CHROME_H = 40

SGR = re.compile(r"\x1b\[([0-9;]*)m")


def parse_line(raw):
    """Split one ANSI-coloured line into (text, rgb) segments."""
    segs, pos, cur = [], 0, FG
    for m in SGR.finditer(raw):
        text = raw[pos:m.start()]
        if text:
            segs.append((text, cur))
        codes = m.group(1).split(";") if m.group(1) else ["0"]
        for c in codes:
            if c in ("0", ""):
                cur = FG
            elif c == "1":
                cur = WHITE
            elif c == "2":
                cur = DIM
            elif c in COLORS:
                cur = COLORS[c]
        pos = m.end()
    tail = raw[pos:]
    if tail:
        segs.append((tail, cur))
    return segs


def run_demo(binary):
    env = dict(os.environ, MCPSCOPE_FORCE_COLOR="1", TERM="xterm-256color")
    out = subprocess.run(
        [binary, "demo"], capture_output=True, env=env, text=True, timeout=120
    )
    return out.stdout.splitlines()


def split_sections(lines):
    doctor, proxy, mode = [], [], "doctor"
    for line in lines:
        plain = SGR.sub("", line)
        if "now proxying one server" in plain:
            mode = "proxy"
        if "────" in plain:
            continue
        (doctor if mode == "doctor" else proxy).append(line)
    return doctor, proxy


def measure(lines, font):
    width = max((sum(font.getlength(t) for t, _ in parse_line(l)) for l in lines), default=0)
    return int(width) + 4


def frame(lines, cols, rows, font, bold_font, title):
    char_w = font.getlength("M")
    img_w = int(PAD * 2 + cols * char_w)
    img_h = int(CHROME_H + PAD * 1.2 + rows * LINE_H + PAD)
    img = Image.new("RGB", (img_w, img_h), BG)
    d = ImageDraw.Draw(img)

    d.rounded_rectangle([8, 8, img_w - 8, img_h - 8], radius=12, fill=PANEL, outline=BORDER)
    d.rounded_rectangle([8, 8, img_w - 8, 8 + CHROME_H], radius=12, fill=CHROME)
    d.rectangle([8, 8 + CHROME_H - 12, img_w - 8, 8 + CHROME_H], fill=CHROME)

    for i, color in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        cx = 28 + i * 18
        d.ellipse([cx, 24, cx + 10, 34], fill=color)

    tw = bold_font.getlength(title)
    d.text(((img_w - tw) / 2, 21), title, font=bold_font, fill=DIM)

    y = CHROME_H + 20
    for line in lines:
        x = PAD
        for text, color in parse_line(line):
            d.text((x, y), text, font=font, fill=color)
            x += font.getlength(text)
        y += LINE_H
    return img


def main():
    binary = sys.argv[1] if len(sys.argv) > 1 else "/tmp/mcpscope"
    lines = run_demo(binary)
    doctor, proxy = split_sections(lines)

    font = ImageFont.truetype(MONO, FONT_SIZE)
    bold = ImageFont.truetype(MONO_B, FONT_SIZE)
    char_w = font.getlength("M")

    # --- doctor: progressive reveal, this is the hero GIF
    cols = int(measure(doctor, font) / char_w) + 1
    rows = len(doctor)
    frames = []
    step = 2
    for n in range(4, rows + 1, step):
        frames.append(frame(doctor[:n], cols, rows, font, bold, "mcpscope doctor — demo"))
    frames.append(frame(doctor, cols, rows, font, bold, "mcpscope doctor — demo"))
    for _ in range(6):
        frames.append(frames[-1])

    gif = os.path.join(HERE, "demo.gif")
    frames[0].save(
        gif,
        save_all=True,
        append_images=frames[1:],
        duration=110,
        loop=0,
        optimize=True,
        disposal=2,
    )
    print("wrote", gif, os.path.getsize(gif) // 1024, "KB", len(frames), "frames")

    # --- proxy session: static shot
    cols = int(measure(proxy, font) / char_w) + 1
    shot = frame(proxy, cols, len(proxy), font, bold, "mcpscope proxy — live call log")
    png = os.path.join(HERE, "proxy.png")
    shot.save(png)
    print("wrote", png, os.path.getsize(png) // 1024, "KB")


if __name__ == "__main__":
    main()
