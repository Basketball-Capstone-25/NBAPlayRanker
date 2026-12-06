"""Build the illustrative play-type animations shown under the Baseline court map.

Run from the repository root:  python backend/data/etl/build_playtype_animations.py

Each play type gets a looping GIF, public/playtype-animations/<PLAY_TYPE>.gif: a simplified
sequence on the SportyPy NBA court with its steps, plus <PLAY_TYPE>-court.gif, the court alone
for narrow cards. The movement is hand-scripted to explain the play;
it is not tracking data or model output.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch
from PIL import Image
from sportypy.surfaces.basketball import NBACourt

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "public" / "playtype-animations"

FPS = 15
BLUE, RED, BALL, INK, MUTED = "#1f4e9c", "#c0392b", "#f08a24", "#1d2433", "#6b7588"
HOOP = (41.75, 0.0)          # SportyPy offense basket: x toward the baseline, y across the court


def court_xy(lateral: float, from_baseline: float) -> np.ndarray:
    """Convert (feet across, feet from the baseline) into SportyPy court coordinates."""
    return np.array([47.0 - from_baseline, -lateral])


def ease(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def along(keys, t):
    """Eased position along (time, lateral, from_baseline) keyframes, in court coordinates."""
    if t <= keys[0][0]:
        return court_xy(*keys[0][1:])
    for (t0, a0, b0), (t1, a1, b1) in zip(keys, keys[1:]):
        if t <= t1:
            u = ease((t - t0) / (t1 - t0))
            return court_xy(a0 + (a1 - a0) * u, b0 + (b1 - b0) * u)
    return court_xy(*keys[-1][1:])


def to_gif(frames, path: Path) -> None:
    """Write frames as a looping GIF with a shared palette and a pure white background."""
    pal = frames[len(frames) // 2].quantize(colors=200, method=Image.Quantize.MEDIANCUT)
    p = pal.getpalette()
    for i in range(0, len(p), 3):
        if min(p[i:i + 3]) >= 240:
            p[i:i + 3] = [255, 255, 255]
    pal.putpalette(p)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=int(1000 / FPS), loop=0, optimize=True)
    print(f"wrote {path.relative_to(ROOT)} ({len(frames)} frames)")


def grab(fig) -> Image.Image:
    fig.canvas.draw()
    return Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")


# ---------------------------------------------------------------------------
# Court sequence (SportyPy)
# ---------------------------------------------------------------------------
PNR_HANDLER = {
    "title": "Pick-and-Roll Ball Handler",
    "steps": [
        "Ball handler brings it up; his defender is in front",
        "A teammate sets a screen on that defender",
        "Handler drives off the screen; defender is stuck behind it",
        "Screener rolls to the rim and pulls the big defender back",
        "Handler finishes: pull-up, floater or layup (or hits the roller)",
    ],
    "step_times": [0.0, 1.5, 3.2, 4.8, 6.6],
    "duration": 10.0,
    "shot": (6.8, 7.8),          # release and arrival times
    "shooter": "1",
    "offense": {                 # label -> keyframes (time, feet across, feet from baseline)
        "1": [(0, 0, 32), (1.5, 0, 30), (3.2, 0, 30), (4.6, 6, 25), (5.8, 8, 20), (6.6, 8, 18.5)],
        "5": [(0, 9, 20), (1.5, 9, 20), (3.0, 2.4, 27.2), (4.6, 2.4, 27.2), (6.0, 2, 13), (7.0, 1.5, 9)],
        "2": [(0, -20, 24)], "3": [(0, 21, 4)], "4": [(0, -21, 4)],
    },
    "defense": [
        [(0, 0, 29), (1.5, 0, 27.5), (3.2, 0.5, 27.5), (4.6, 2.2, 27), (5.8, 5, 23.5), (6.6, 6, 21.5)],
        [(0, 7, 16), (3.0, 5, 18), (4.6, 5, 17), (6.0, 3.5, 12), (7.0, 2.5, 10)],
        [(0, -17, 21)], [(0, 18, 6)], [(0, -18, 6)],
    ],
    "screen": ("5", 1.5, 3.6),   # who screens, from, to
    "arrows": [(3.2, (0, 30), (8, 18.5), -0.25), (4.8, (2.4, 27.2), (1.5, 9), 0.0)],
}


PNR_ROLL_MAN = {
    "title": "Pick-and-Roll Roll Man",
    "steps": [
        "Ball handler brings it up; a big comes up to screen",
        "The big sets the screen on the handler's defender",
        "Handler attacks and draws both defenders",
        "Screener rolls hard to the rim behind the defence",
        "Handler passes to the roller for a layup or dunk",
    ],
    "step_times": [0.0, 1.5, 3.2, 4.8, 6.0],
    "duration": 10.0,
    "handler": "1",
    "shooter": "5",
    "pass": (6.0, 6.5),
    "shot": (6.8, 7.3),
    "offense": {
        "1": [(0, 0, 32), (1.5, 0, 30), (3.2, 0, 30), (4.6, 6, 25), (5.8, 7.5, 22)],
        "5": [(0, 9, 20), (1.5, 9, 20), (3.0, 2.4, 27.2), (4.6, 2.4, 27.2), (6.0, 1.5, 12), (6.6, 1, 8.5)],
        "2": [(0, -20, 24)], "3": [(0, 21, 4)], "4": [(0, -21, 4)],
    },
    "defense": [
        [(0, 0, 29), (1.5, 0, 27.5), (3.2, 0.5, 27.5), (4.6, 2.2, 27), (5.8, 5.5, 24)],
        [(0, 7, 16), (3.0, 5, 18), (4.6, 6.5, 23), (5.8, 6.5, 21), (7.0, 3, 12)],
        [(0, -17, 21)], [(0, 18, 6)], [(0, -18, 6)],
    ],
    "screen": ("5", 1.5, 3.6),
    "arrows": [(3.2, (0, 30), (7.5, 22), -0.25), (4.8, (2.4, 27.2), (1, 8.5), 0.0)],
}

SPOT_UP = {
    "title": "Spot-Up",
    "steps": [
        "Ball handler attacks the defence off the dribble",
        "The corner defender leaves his man to help on the drive",
        "Handler kicks the ball out to the open corner",
        "Shooter catches with feet set and shoots before the closeout",
    ],
    "step_times": [0.0, 1.5, 3.6, 4.6],
    "duration": 9.0,
    "handler": "1",
    "shooter": "2",
    "pass": (4.6, 5.2),
    "shot": (5.6, 6.6),
    "offense": {
        "1": [(0, 0, 32), (1.5, 0, 30), (3.2, -4, 18), (4.4, -5, 15)],
        "2": [(0, -22, 4)], "3": [(0, 21, 4)], "4": [(0, -20, 24)], "5": [(0, 8, 12)],
    },
    "defense": [
        [(0, 0, 29), (1.5, 0, 27.5), (3.2, -2, 16), (4.4, -3.5, 13)],
        [(0, -19, 6), (2.6, -18, 7), (3.6, -10, 10), (4.8, -11, 9.5), (5.8, -18.5, 6)],
        [(0, 18, 6)], [(0, -17, 21)], [(0, 6, 10)],
    ],
    "arrows": [(1.5, (0, 30), (-5, 15), 0.15), (4.6, (-5, 15), (-22, 4), 0.0)],
}


def build_court_animation(spec: dict, path: Path) -> None:
    fig = plt.figure(figsize=(11.5, 4.6), dpi=100, facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 0.33, 1.0])
    NBACourt().draw(ax=ax, display_range="offense")
    ax.set_xlim(13.5, 48.5)
    ax.set_ylim(-26.5, 26.5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("")
    txt = fig.add_axes([0.355, 0.04, 0.635, 0.92])
    txt.axis("off")
    txt.set_xlim(0, 1)
    txt.set_ylim(0, 1)

    frames, dynamic = [], []
    for k in range(int(spec["duration"] * FPS)):
        t = k / FPS
        for artist in dynamic:
            artist.remove()
        dynamic = []

        def add(artist):
            dynamic.append(artist)
            return artist

        def player(xy, label, color):
            add(ax.add_patch(Circle(xy, 1.6, fc=color, ec="white", lw=1.5, zorder=60)))
            if label:
                add(ax.text(*xy, label, color="white", ha="center", va="center", fontsize=10, weight="bold", zorder=61))

        def ball(xy, scale=1.0):
            add(ax.add_patch(Circle(xy, 0.8 * scale, fc=BALL, ec=INK, lw=1, zorder=70)))

        for start, a, b, rad in spec["arrows"]:
            if t >= start:
                add(ax.add_patch(FancyArrowPatch(court_xy(*a), court_xy(*b), connectionstyle=f"arc3,rad={rad}",
                                                 arrowstyle="-|>", mutation_scale=13, color=BLUE, lw=1.5,
                                                 ls="--", alpha=0.65, zorder=55)))
        who, s0, s1 = spec.get("screen", (None, -1, -1))
        if s0 <= t < s1:
            p = along(spec["offense"][who], t)
            add(ax.plot([p[0] - 2.0, p[0] - 2.0], [p[1] - 1.8, p[1] + 1.8], color=INK, lw=3, zorder=58)[0])
        for keys in spec["defense"]:
            player(along(keys, t), "", RED)
        for label, keys in spec["offense"].items():
            player(along(keys, t), label, BLUE)

        shooter = along(spec["offense"][spec["shooter"]], t)
        handler = along(spec["offense"][spec.get("handler", spec["shooter"])], t)
        p0, p1 = spec.get("pass", (None, None))
        rel, arr = spec["shot"]
        if p0 is not None and t < p0:
            ball(handler + np.array([-1.4, -1.4 + 0.5 * abs(np.sin(t * 9))]))
        elif p0 is not None and t < p1:
            u = (t - p0) / (p1 - p0)
            ball(handler + (shooter - handler) * u)
        elif t < rel:
            bob = 0.5 * abs(np.sin(t * 9)) if p0 is None else 0.0
            ball(shooter + np.array([-1.4, -1.4 + bob]))
        elif t < arr:
            u = (t - rel) / (arr - rel)
            p = shooter + (np.array(HOOP) - shooter) * u
            ball(p, 1.0 + 0.45 * np.sin(np.pi * u))
        else:
            ball(HOOP)
            add(ax.text(HOOP[0] - 5, HOOP[1] - 6, "Score", fontsize=11, weight="bold", color=INK, ha="center",
                        zorder=80, bbox=dict(fc="white", ec="none", pad=1.5)))

        active = sum(t >= s for s in spec["step_times"]) - 1
        add(txt.text(0, 0.97, f"Play type: {spec['title']}", fontsize=18, weight="bold", color=INK, va="top"))
        add(txt.text(0, 0.84, "How the possession is created · illustrative sequence, not tracking data",
                     fontsize=11, color=MUTED, va="top"))
        y = 0.68
        for i, step in enumerate(spec["steps"]):
            color = BLUE if i == active else (INK if i < active else "#c3c9d4")
            add(txt.text(0.018, y - 0.025, str(i + 1), color="white", fontsize=10, weight="bold", ha="center",
                         va="center", bbox=dict(boxstyle="circle,pad=0.3", fc=color, ec="none")))
            add(txt.text(0.05, y, step, fontsize=13.5, color=color, va="top", weight="bold" if i == active else "normal"))
            y -= 0.125
        add(txt.text(0, 0.0, "Blue = our team · Red = opponent · Court drawn with SportyPy",
                     fontsize=10.5, color=MUTED, va="bottom", style="italic"))
        frames.append(grab(fig))
    plt.close(fig)
    to_gif(frames, path)
    # Court-only crop for narrow cards, such as the #1 play card on Game context.
    court_px = int(0.33 * frames[0].width)
    to_gif([f.crop((0, 0, court_px, f.height)) for f in frames], path.with_name(f"{path.stem}-court.gif"))


PLAYS = {   # play type key -> court sequence
    "PRBallHandler": PNR_HANDLER,
    "PRRollMan": PNR_ROLL_MAN,
    "Spotup": SPOT_UP,
}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for key, spec in PLAYS.items():
        build_court_animation(spec, OUT / f"{key}.gif")
