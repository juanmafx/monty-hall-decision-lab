# Generates the two illustrative figures of the experimental CUDA Possibility Engine:
# docs/figures/snake-iterations.svg and docs/figures/possibility-sphere.svg.
# Usage: make_experimental_figures.py [--out DIR] [--check]
#
# The figures are schematic. They are built from exact Monty Hall arithmetic and a fixed
# SplitMix64 stream, so every run writes the same bytes, but they are not part of the
# cross-language contract.
import argparse
import math
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "docs" / "figures"
SEED = 2026
TICKS = 64
TICK_SECONDS = 0.3
HOLD_SECONDS = 3.0
BASE_DOORS = 3
MAX_VECTORS = 9
MASK = (1 << 64) - 1

STYLE = """
.surface { fill: #fcfcfb; }
.panel { fill: #f4f3ef; stroke: #e1e0d9; stroke-width: 1; }
.title { fill: #0b0b0b; font: 600 17px sans-serif; }
.subtitle { fill: #52514e; font: 13px sans-serif; }
.h { fill: #0b0b0b; font: 600 14px sans-serif; }
.label { fill: #52514e; font: 12px sans-serif; }
.small { fill: #52514e; font: 11px sans-serif; }
.big { fill: #0b0b0b; font: 600 22px sans-serif; }
.mid { fill: #0b0b0b; font: 600 15px sans-serif; }
.tick { fill: #898781; font: 11px sans-serif; }
.grid { stroke: #e1e0d9; stroke-width: 1; }
.axis { stroke: #898781; stroke-width: 1.2; fill: none; }
.ref { stroke: #898781; stroke-width: 1.5; stroke-dasharray: 5 4; fill: none; }
.door { fill: #ffffff; stroke: #52514e; stroke-width: 1.5; }
.opened { fill: #e1e0d9; stroke: #b5b4ac; stroke-width: 1.2; }
.cross { stroke: #a3a29a; stroke-width: 2; }
.pick { fill: none; stroke: #0b0b0b; stroke-width: 2; stroke-dasharray: 3 2; }
.head { fill: #2a78d6; stroke: #0d366b; stroke-width: 1.5; }
.ok { fill: #1baf7a; stroke: #1baf7a; }
.miss { fill: #eb6834; stroke: #eb6834; }
.vec { fill: #6250d6; stroke: #6250d6; }
.know { fill: none; stroke: #2a78d6; stroke-width: 2.5; stroke-linejoin: round; }
.bar { fill: #9ec5f4; }
.body { stroke: #6250d6; stroke-width: 4; stroke-linecap: round; opacity: 0.55; }
.ring { fill: none; stroke: #0b0b0b; stroke-width: 2.5; }
.ink { fill: #0b0b0b; } .inkline { stroke: #0b0b0b; }
.white { fill: #ffffff; font: 600 11px sans-serif; }
.sphere { fill: #eaf2fc; stroke: #2a78d6; stroke-width: 2; }
.face { fill: #eaf2fc; stroke: #2a78d6; stroke-width: 2; }
.edge { stroke: #1baf7a; stroke-width: 6; stroke-linecap: round; opacity: 0.6; }
@media (prefers-color-scheme: dark) {
  .surface { fill: #1a1a19; } .panel { fill: #232322; stroke: #383835; }
  .title, .h, .big, .mid { fill: #f0efec; } .subtitle, .label, .small { fill: #c3c2b7; }
  .grid { stroke: #2c2c2a; } .axis { stroke: #898781; }
  .door { fill: #2c2c2a; stroke: #c3c2b7; } .opened { fill: #383835; stroke: #52514e; }
  .cross { stroke: #6b6a64; } .pick { stroke: #f0efec; }
  .head { fill: #3987e5; stroke: #b7d3f6; }
  .ok { fill: #199e70; stroke: #199e70; } .miss { fill: #d95926; stroke: #d95926; }
  .vec { fill: #9085e9; stroke: #9085e9; } .know { stroke: #5598e7; } .bar { fill: #2a4f7d; }
  .body { stroke: #9085e9; } .ring { stroke: #f0efec; }
  .ink { fill: #f0efec; } .inkline { stroke: #f0efec; }
  .sphere, .face { fill: #1d2f45; stroke: #5598e7; }
}
"""


def splitmix64(seed: int) -> Iterator[int]:
    state = seed & MASK
    while True:
        state = (state + 0x9E3779B97F4A7C15) & MASK
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        yield z ^ (z >> 31)


def draw(stream: Iterator[int], bound: int) -> int:
    # Rejection sampling keeps the draw uniform; the bias of a plain modulo is avoided.
    limit = (1 << 64) - ((1 << 64) % bound)
    while True:
        value = next(stream)
        if value < limit:
            return value % bound


def h2(p: float) -> float:
    if p in (0.0, 1.0):
        return 0.0
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


@dataclass(frozen=True)
class Tick:
    index: int
    doors: int
    prize: int
    kept: int
    hit: bool
    margin: float
    total: float
    hits: int
    vectors_before: int
    vectors_after: int


def run_ticks() -> list[Tick]:
    """One room per tick. The engine bets on door 0, the informed host opens every door but
    the bet and one other, and the engine switches. A hit adds one information vector, which
    adds one door to the next room; a miss collapses the vectors and the next room is the base
    three-door room again. The margin over chance is 1 - H2(1/N) bits whatever the outcome:
    it is earned from the host's constraint, not from luck."""
    stream = splitmix64(SEED)
    vectors = 0
    total = 0.0
    hits = 0
    ticks: list[Tick] = []
    for index in range(TICKS):
        doors = BASE_DOORS + vectors
        prize = draw(stream, doors)
        kept = prize if prize != 0 else 1 + draw(stream, doors - 1)
        hit = prize != 0
        margin = 1.0 - h2(1.0 / doors)
        total += margin
        hits += hit
        after = min(vectors + 1, MAX_VECTORS) if hit else 0
        ticks.append(Tick(index, doors, prize, kept, hit, margin, total, hits, vectors, after))
        vectors = after
    return ticks


def num(value: float) -> str:
    text = f"{value:.2f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def visible(start: float | None, end: float | None, total: float) -> str:
    """A discrete opacity animation that shows an element from start to end (seconds)."""
    values: list[str] = []
    times: list[str] = []
    if start is None or start <= 0:
        values.append("1")
        times.append("0")
    else:
        values += ["0", "1"]
        times += ["0", f"{start / total:.5f}"]
    if end is not None and end < total:
        values.append("0")
        times.append(f"{end / total:.5f}")
    initial = "1" if start is None or start <= 0 else "0"
    return (
        f'opacity="{initial}"><animate attributeName="opacity" calcMode="discrete" '
        f'values="{";".join(values)}" keyTimes="{";".join(times)}" dur="{num(total)}s" '
        f'repeatCount="indefinite"/>'
    )


def snake_svg(ticks: list[Tick]) -> str:
    width, height = 980, 700
    total_time = TICKS * TICK_SECONDS + HOLD_SECONDS
    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Snake in possibility space: 64 ticks of the engine">',
        "<title>Snake in possibility space: 64 ticks of the engine</title>",
        f"<style>{STYLE}</style>",
        f'<rect class="surface" width="{width}" height="{height}"/>',
        '<text x="24" y="32" class="title">Snake in possibility space: '
        f"{TICKS} ticks, {num(TICK_SECONDS)} s each</text>",
        '<text x="24" y="54" class="subtitle">Each tick is one room. The engine bets on a door, '
        "the informed host opens every door but one, the engine switches. A hit (OK) adds an "
        "information</text>",
        '<text x="24" y="72" class="subtitle">vector, and every vector adds a door to the next '
        "room. A miss collapses the vectors back to three doors. Knowledge is earned from the "
        "host's constraint.</text>",
    ]

    # Panel A: the current room.
    ax, ay, aw, ah = 24, 90, 420, 290
    out.append(f'<rect class="panel" x="{ax}" y="{ay}" width="{aw}" height="{ah}" rx="8"/>')
    out.append(
        f'<text x="{ax + 16}" y="{ay + 26}" class="h">A. The room of the current tick</text>'
    )
    slot_w, gap = 28, 6
    door_h = 64
    for tick in ticks:
        start = tick.index * TICK_SECONDS
        end = None if tick.index == TICKS - 1 else start + TICK_SECONDS
        out.append(f"<g {visible(start, end, total_time)}")
        row_w = tick.doors * slot_w + (tick.doors - 1) * gap
        x0 = ax + (aw - row_w) / 2
        dy = ay + 80
        out.append(
            f'<text x="{ax + 16}" y="{ay + 50}" class="mid">tick {tick.index + 1} · '
            f"{tick.doors} doors · {tick.vectors_before} vectors in</text>"
        )
        for door in range(tick.doors):
            x = x0 + door * (slot_w + gap)
            if door == tick.kept:
                cls = "head"
            elif door == 0:
                cls = "door"
            else:
                cls = "opened"
            out.append(
                f'<rect class="{cls}" x="{x:.1f}" y="{dy}" width="{slot_w}" height="{door_h}" '
                'rx="3"/>'
            )
            if cls == "opened":
                out.append(
                    f'<line class="cross" x1="{x + 6:.1f}" y1="{dy + 20}" '
                    f'x2="{x + slot_w - 6:.1f}" y2="{dy + 44}"/>'
                    f'<line class="cross" x1="{x + slot_w - 6:.1f}" '
                    f'y1="{dy + 20}" x2="{x + 6:.1f}" y2="{dy + 44}"/>'
                )
            if door == 0:
                out.append(
                    f'<rect class="pick" x="{x - 3:.1f}" y="{dy - 3}" width="{slot_w + 6}" '
                    f'height="{door_h + 6}" rx="4"/>'
                )
            if door == tick.prize:
                out.append(
                    f'<circle class="{"ok" if tick.hit else "miss"}" cx="{x + slot_w / 2:.1f}" '
                    f'cy="{dy + door_h + 14}" r="6"/>'
                )
        result = "OK" if tick.hit else "miss"
        cls = "ok" if tick.hit else "miss"
        out.append(
            f'<rect class="{cls}" x="{ax + 16}" y="{dy + 100}" width="64" height="30" rx="6"/>'
            f'<text x="{ax + 48}" y="{dy + 120}" class="white" text-anchor="middle" '
            f'style="font-size:14px">{result}</text>'
        )
        if tick.hit:
            detail = (
                f"switch won ({tick.doors - 1}/{tick.doors}): +1 vector, next room "
                f"{BASE_DOORS + tick.vectors_after} doors"
            )
        else:
            detail = f"prize was the first bet (1/{tick.doors}): vectors reset, next room 3 doors"
        out.append(f'<text x="{ax + 92}" y="{dy + 113}" class="label">{detail}</text>')
        out.append(
            f'<text x="{ax + 92}" y="{dy + 129}" class="label">margin over chance this tick: '
            f"1 - H2(1/{tick.doors}) = {tick.margin:.3f} bits</text>"
        )
        vec_y = dy + 160
        for v in range(tick.vectors_after):
            vx = ax + 30 + v * 22
            out.append(
                f'<path class="vec" d="M {vx} {vec_y + 18} L {vx + 7} {vec_y} '
                f'L {vx + 14} {vec_y + 18} z"/>'
            )
        out.append(
            f'<text x="{ax + 30 + max(tick.vectors_after, 1) * 22 + 8}" y="{vec_y + 15}" '
            f'class="small">{tick.vectors_after} information vectors out</text>'
        )
        out.append("</g>")
    legend_y = ay + ah - 14
    out.append(
        f'<rect class="door" x="{ax + 16}" y="{legend_y - 11}" width="10" height="13"/>'
        f'<text x="{ax + 31}" y="{legend_y}" class="small">first bet</text>'
        f'<rect class="opened" x="{ax + 92}" y="{legend_y - 11}" width="10" height="13"/>'
        f'<text x="{ax + 107}" y="{legend_y}" class="small">opened by host</text>'
        f'<rect class="head" x="{ax + 200}" y="{legend_y - 11}" width="10" height="13"/>'
        f'<text x="{ax + 215}" y="{legend_y}" class="small">switch (head)</text>'
        f'<circle class="ok" cx="{ax + 312}" cy="{legend_y - 4}" r="5"/>'
        f'<text x="{ax + 321}" y="{legend_y}" class="small">prize</text>'
    )

    # Panel B: the snake path over all ticks.
    bx, by, bw, bh = 460, 90, 496, 290
    out.append(f'<rect class="panel" x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="8"/>')
    out.append(
        f'<text x="{bx + 16}" y="{by + 26}" class="h">B. The snake: one node per tick</text>'
    )
    out.append(
        f'<text x="{bx + 16}" y="{by + 46}" class="small">Number = doors in that room. '
        "Green = OK, orange = miss. The ring is the head.</text>"
    )
    cols, rows = 16, 4
    cell = 29
    gx0, gy0 = bx + 30, by + 80

    def node(i: int) -> tuple[float, float]:
        row, col = divmod(i, cols)
        if row % 2:
            col = cols - 1 - col
        return gx0 + col * cell, gy0 + row * (bh - 110) / (rows - 1)

    for tick in ticks[1:]:
        x1, y1 = node(tick.index - 1)
        x2, y2 = node(tick.index)
        start = tick.index * TICK_SECONDS
        out.append(
            f'<line class="body" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f"{visible(start, None, total_time)}</line>"
        )
    for tick in ticks:
        x, y = node(tick.index)
        start = tick.index * TICK_SECONDS
        cls = "ok" if tick.hit else "miss"
        out.append(
            f"<g {visible(start, None, total_time)}"
            f'<circle class="{cls}" cx="{x:.1f}" cy="{y:.1f}" r="10"/>'
            f'<text x="{x:.1f}" y="{y + 4:.1f}" class="white" text-anchor="middle">'
            f"{tick.doors}</text></g>"
        )
    xs = ";".join(f"{node(t.index)[0]:.1f}" for t in ticks)
    ys = ";".join(f"{node(t.index)[1]:.1f}" for t in ticks)
    times = ";".join(f"{t.index * TICK_SECONDS / total_time:.5f}" for t in ticks)
    hx, hy = node(0)
    out.append(
        f'<circle class="ring" cx="{hx:.1f}" cy="{hy:.1f}" r="15">'
        f'<animate attributeName="cx" calcMode="discrete" values="{xs}" keyTimes="{times}" '
        f'dur="{num(total_time)}s" repeatCount="indefinite"/>'
        f'<animate attributeName="cy" calcMode="discrete" values="{ys}" keyTimes="{times}" '
        f'dur="{num(total_time)}s" repeatCount="indefinite"/></circle>'
    )

    # Panel C: knowledge gained.
    cx, cy, cw, ch = 24, 396, 932, 286
    out.append(f'<rect class="panel" x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="8"/>')
    out.append(
        f'<text x="{cx + 16}" y="{cy + 26}" class="h">C. Knowledge gained, tick by tick</text>'
    )
    px0, px1 = cx + 64, cx + cw - 230
    py0, py1 = cy + 236, cy + 56
    top = math.ceil(ticks[-1].total / 5) * 5
    bar_top = 1.0

    def sx(i: float) -> float:
        return px0 + (px1 - px0) * i / TICKS

    def sy(bits: float) -> float:
        return py0 - (py0 - py1) * bits / top

    for k in range(0, top + 1, 5):
        out.append(
            f'<line class="grid" x1="{px0}" y1="{sy(k):.1f}" x2="{px1}" y2="{sy(k):.1f}"/>'
            f'<text x="{px0 - 8}" y="{sy(k) + 4:.1f}" class="tick" text-anchor="end">{k}</text>'
        )
    for k in range(0, TICKS + 1, 8):
        out.append(
            f'<text x="{sx(k):.1f}" y="{py0 + 18}" class="tick" text-anchor="middle">{k}</text>'
        )
    out.append(
        f'<text x="{(px0 + px1) / 2:.1f}" y="{py0 + 38}" class="label" text-anchor="middle">'
        "tick</text>"
        f'<text x="{cx + 20}" y="{(py0 + py1) / 2:.1f}" class="label" text-anchor="middle" '
        f'transform="rotate(-90 {cx + 20} {(py0 + py1) / 2:.1f})">bits</text>'
    )
    out.append(f'<path class="axis" d="M {px0} {py1 - 6} L {px0} {py0} L {px1} {py0}"/>')
    out.append(
        f'<line class="ref" x1="{px0}" y1="{py0 - 1}" x2="{px1}" y2="{py0 - 1}"/>'
        f'<text x="{px0 + 6}" y="{py0 - 8}" class="small">random host (Monty '
        "Fall): the same openings earn 0 bits</text>"
    )
    bar_h = 40
    for tick in ticks:
        start = tick.index * TICK_SECONDS
        x = sx(tick.index)
        h = bar_h * tick.margin / bar_top
        cls = "ok" if tick.hit else "miss"
        out.append(
            f"<g {visible(start, None, total_time)}"
            f'<rect class="bar" x="{x + 1.5:.1f}" y="{py0 - h:.1f}" '
            f'width="{(px1 - px0) / TICKS - 3:.1f}" height="{h:.1f}"/>'
            f'<line class="know" x1="{x:.1f}" y1="{sy(tick.total - tick.margin):.1f}" '
            f'x2="{sx(tick.index + 1):.1f}" y2="{sy(tick.total):.1f}"/>'
            f'<circle class="{cls}" cx="{sx(tick.index + 0.5):.1f}" cy="{py0 + 4}" r="2.5"/>'
            "</g>"
        )
    # Counters on the right.
    rx = px1 + 24
    out.append(
        f'<text x="{rx}" y="{cy + 66}" class="label">cumulative margin</text>'
        f'<text x="{rx}" y="{cy + 140}" class="label">hit rate (switch)</text>'
        f'<text x="{rx}" y="{cy + 206}" class="label">information vectors</text>'
    )
    for tick in ticks:
        start = tick.index * TICK_SECONDS
        end = None if tick.index == TICKS - 1 else start + TICK_SECONDS
        out.append(
            f"<g {visible(start, end, total_time)}"
            f'<text x="{rx}" y="{cy + 96}" class="big">{tick.total:.2f} bits</text>'
            f'<text x="{rx}" y="{cy + 114}" class="small">+{tick.margin:.3f} this tick</text>'
            f'<text x="{rx}" y="{cy + 170}" class="big">{tick.hits}/{tick.index + 1}</text>'
        )
        for v in range(tick.vectors_after):
            vx = rx + v * 18
            out.append(
                f'<path class="vec" d="M {vx} {cy + 236} L {vx + 6} {cy + 220} '
                f'L {vx + 12} {cy + 236} z"/>'
            )
        out.append("</g>")
    out.append(
        f'<text x="{px0}" y="{cy + 44}" class="small">Bars: bits earned in each room. '
        "Line: total knowledge. Dots under the axis: OK (green) or miss (orange).</text>"
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def sphere_svg() -> str:
    width, height = 980, 532
    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Possibility sphere: where the bet sits before and after a door opens">',
        "<title>Possibility sphere: where the bet sits before and after a door opens</title>",
        f"<style>{STYLE}</style>",
        '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="12" '
        'markerHeight="12" markerUnits="userSpaceOnUse" orient="auto">'
        '<path class="ink" d="M 0 0 L 10 5 L 0 10 z"/></marker>'
        '<marker id="arr-b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="12" '
        'markerHeight="12" markerUnits="userSpaceOnUse" orient="auto">'
        '<path class="head" d="M 0 0 L 10 5 L 0 10 z"/></marker>'
        "</defs>",
        f'<rect class="surface" width="{width}" height="{height}"/>',
        '<text x="24" y="32" class="title">Possibility sphere: where the bet sits, and how '
        "the host's door moves it</text>",
        '<text x="24" y="54" class="subtitle">Every point is a bet over the doors. A corner is '
        "certainty, the centre is chance. Opening a door moves the bet; how far depends on the "
        "host's constraint.</text>",
    ]

    # Right panel: three doors, the probability triangle.
    out.append('<rect class="panel" x="500" y="72" width="456" height="444" rx="8"/>')
    out.append('<text x="516" y="98" class="h">B. Three doors: the bet lives in a triangle</text>')
    d1 = (575.0, 396.0)
    d2 = (885.0, 396.0)
    d3 = (730.0, 396.0 - 310.0 * math.sqrt(3) / 2)

    def bary(p1: float, p2: float, p3: float) -> tuple[float, float]:
        return (
            p1 * d1[0] + p2 * d2[0] + p3 * d3[0],
            p1 * d1[1] + p2 * d2[1] + p3 * d3[1],
        )

    out.append(
        f'<path class="face" d="M {d1[0]} {d1[1]} L {d2[0]} {d2[1]} L {d3[0]:.1f} {d3[1]:.1f} z"/>'
        f'<line class="edge" x1="{d1[0]}" y1="{d1[1]}" x2="{d2[0]}" y2="{d2[1]}"/>'
    )
    centre = bary(1 / 3, 1 / 3, 1 / 3)
    informed = bary(1 / 3, 2 / 3, 0)
    random_ = bary(1 / 2, 1 / 2, 0)
    for (x, y), name, sub, cls, dx in (
        (d1, "door 1", "your bet", "door", -46),
        (d2, "door 2", "", "door", 18),
        (d3, "door 3", "opened by host", "opened", 18),
    ):
        out.append(
            f'<rect class="{cls}" x="{x - 11:.1f}" y="{y - 16:.1f}" width="22" height="32" rx="2"/>'
        )
        if cls == "opened":
            out.append(
                f'<line class="cross" x1="{x - 7:.1f}" y1="{y - 8:.1f}" x2="{x + 7:.1f}" '
                f'y2="{y + 8:.1f}"/><line class="cross" x1="{x + 7:.1f}" y1="{y - 8:.1f}" '
                f'x2="{x - 7:.1f}" y2="{y + 8:.1f}"/>'
            )
        if cls == "opened":
            tx, ty, anchor = x + dx, y - 2, "start"
        else:
            tx, ty, anchor = x, y + 54, "middle"
        out.append(
            f'<text x="{tx:.1f}" y="{ty:.1f}" class="mid" text-anchor="{anchor}">{name}</text>'
        )
        if sub:
            out.append(
                f'<text x="{tx:.1f}" y="{ty + 15:.1f}" class="small" text-anchor="{anchor}">'
                f"{sub}</text>"
            )
    out.append(
        f'<line class="axis" x1="{centre[0]:.1f}" y1="{centre[1]:.1f}" x2="{random_[0]:.1f}" '
        f'y2="{random_[1] - 8:.1f}" stroke-dasharray="5 4" marker-end="url(#arr)"/>'
        f'<line x1="{centre[0]:.1f}" y1="{centre[1]:.1f}" x2="{informed[0] - 3:.1f}" '
        f'y2="{informed[1] - 9:.1f}" stroke="#2a78d6" stroke-width="2.5" marker-end="url(#arr-b)"/>'
        f'<circle class="ink" cx="{centre[0]:.1f}" cy="{centre[1]:.1f}" r="6"/>'
        f'<text x="{centre[0] + 12:.1f}" y="{centre[1] - 6:.1f}" class="label">'
        "start: (1/3, 1/3, 1/3) = chance</text>"
        f'<circle class="ink" cx="{random_[0]:.1f}" cy="{random_[1]:.1f}" r="5"/>'
        f'<circle class="head" cx="{informed[0]:.1f}" cy="{informed[1]:.1f}" r="7"/>'
        f'<text x="{random_[0] - 10:.1f}" y="{random_[1] + 24:.1f}" class="label" '
        'text-anchor="end">random host: (1/2, 1/2, 0)</text>'
        f'<text x="{informed[0] + 12:.1f}" y="{informed[1] + 24:.1f}" class="label" '
        'text-anchor="start">informed host: (1/3, 2/3, 0)</text>'
    )
    # A moving bet, repeating the informed update.
    out.append(
        f'<circle class="head" r="5"><animateMotion dur="3s" repeatCount="indefinite" '
        f'keyTimes="0;0.25;0.8;1" keyPoints="0;0;1;1" calcMode="linear" '
        f'path="M {centre[0]:.1f} {centre[1]:.1f} L {informed[0]:.1f} {informed[1]:.1f}"/>'
        "</circle>"
    )
    out.append(
        '<text x="516" y="486" class="small">The host opens door 3: the bet falls onto the green '
        "edge door 1 - door 2,</text>"
        '<text x="516" y="502" class="small">which is the circle on the left. With N doors the '
        "triangle is an (N - 1)-simplex.</text>"
    )

    # Left panel: the two remaining doors on a circle (the Bloch-sphere meridian).
    out.append('<rect class="panel" x="24" y="72" width="460" height="444" rx="8"/>')
    out.append(
        '<text x="40" y="98" class="h">A. Two doors left: the bet is a point on a circle</text>'
    )
    ox, oy, r = 200.0, 268.0, 118.0
    out.append(f'<circle class="sphere" cx="{ox}" cy="{oy}" r="{r}"/>')
    out.append(
        f'<line class="axis" x1="{ox}" y1="{oy - r}" x2="{ox}" y2="{oy + r}" '
        'stroke-dasharray="4 4"/>'
        f'<line class="axis" x1="{ox - r}" y1="{oy}" x2="{ox + r}" y2="{oy}" '
        'stroke-dasharray="4 4"/>'
    )

    def on_circle(p2: float) -> tuple[float, float]:
        theta = 2 * math.asin(math.sqrt(p2))
        return ox + r * math.sin(theta), oy - r * math.cos(theta)

    for (x, y), name, sub in (
        ((ox, oy - r), "door 1 certain", "p = (1, 0)"),
        ((ox, oy + r), "door 2 certain", "p = (0, 1)"),
    ):
        ty = y - 24 if y < oy else y + 22
        out.append(
            f'<circle class="ink" cx="{x}" cy="{y}" r="5"/>'
            f'<text x="{x}" y="{ty}" class="mid" text-anchor="middle">{name}</text>'
            f'<text x="{x}" y="{ty + 15}" class="small" text-anchor="middle">{sub}</text>'
        )
    third = on_circle(1 / 3)
    half = on_circle(1 / 2)
    two = on_circle(2 / 3)
    out.append(
        f'<circle class="ink" cx="{third[0]:.1f}" cy="{third[1]:.1f}" r="4"/>'
        f'<text x="{third[0] + 10:.1f}" y="{third[1] - 4:.1f}" class="label">'
        "(2/3, 1/3)</text>"
        f'<line class="axis" x1="{ox}" y1="{oy}" x2="{half[0] - 8:.1f}" y2="{half[1]:.1f}" '
        'marker-end="url(#arr)"/>'
        f'<text x="{half[0] + 10:.1f}" y="{half[1] - 4:.1f}" class="label">(1/2, 1/2)</text>'
        f'<text x="{half[0] + 10:.1f}" y="{half[1] + 12:.1f}" class="small">random host, '
        "chance</text>"
        f'<line x1="{ox}" y1="{oy}" x2="{two[0] - 6:.1f}" y2="{two[1] - 4:.1f}" stroke="#2a78d6" '
        'stroke-width="3" marker-end="url(#arr-b)"/>'
        f'<circle class="head" cx="{two[0]:.1f}" cy="{two[1]:.1f}" r="7"/>'
        f'<text x="{two[0] + 10:.1f}" y="{two[1] + 6:.1f}" class="label">(1/3, 2/3)</text>'
        f'<text x="{two[0] + 10:.1f}" y="{two[1] + 22:.1f}" class="small">informed host</text>'
    )
    # The arc from chance to the informed bet: the constraint's lever.
    out.append(
        f'<path d="M {half[0]:.1f} {half[1]:.1f} A {r} {r} 0 0 1 {two[0]:.1f} {two[1]:.1f}" '
        'fill="none" stroke="#1baf7a" stroke-width="6" stroke-linecap="round"/>'
    )
    out.append(
        f'<text x="40" y="452" class="label">Angle from the top: p(door 2) = sin²(θ/2). '
        f"The green arc is the</text>"
        f'<text x="40" y="468" class="label">constraint as leverage: 1 - H2(1/3) = '
        f"{1 - h2(1 / 3):.3f} bits over chance.</text>"
        '<text x="40" y="500" class="small">Classical analogue of the Bloch sphere (weights, '
        "not amplitudes).</text>"
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--check", action="store_true", help="fail if the files would change")
    args = parser.parse_args()
    files = {
        "snake-iterations.svg": snake_svg(run_ticks()),
        "possibility-sphere.svg": sphere_svg(),
    }
    stale: list[str] = []
    for name, text in files.items():
        path = args.out / name
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                stale.append(name)
        else:
            path.write_text(text, encoding="utf-8")
    if stale:
        print("out of date: " + ", ".join(stale), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
