"""The summoning-circle spread inside the book: two black card sheets, white line art, eight tribe
medals in a ring around the split logo. Built from the cover's own geometry (tribe symbols, logo
loops, script lines), laid out from the photos of the real page.

usage: python summon.py <dir with geom.json> <site dir> <out dir for the flat preview>
Writes <site>/textures/spread.svg, adds "page" to <site>/book.json, and <out>/book-spread.svg/.html.
Units: 0.1 mm. Page coordinates: x from each page's outer edge... see place().
"""
import json, math, os, sys
import numpy as np

S, SITE, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
g = json.load(open(os.path.join(S, "geom.json")))
B = json.load(open(os.path.join(SITE, "book.json")))

U = 10                                   # svg units per mm
PW, PH, INSET = 128.0, 179.0, 0.8        # sheet size; gap between sheet and board hinge (mm)
GAP = B["D"] + 2 * INSET                 # gutter between the two sheets when the book lies open
SW = 2 * PW + GAP                        # spread width, mm
INK, CARD = "#e9e9e6", "#151517"
TRIBE_COLOUR = {"nyororon": "#63c6dc", "bukimi": "#9a4cc6", "usurakage": "#3d84e0", "pokapoka": "#88c944",
                "isamashi": "#e03b2b", "fushigi": "#eedc1f", "goketsu": "#ef7a22", "pretty": "#ea5199"}
# (tribe, distance from the gutter edge, y from the top) in mm, read off the flat photo of the real page
SLOTS_L = [("nyororon", 29.5, 36.5), ("bukimi", 63.5, 69.5), ("usurakage", 63.5, 112.5), ("pokapoka", 28.5, 142.5)]
SLOTS_R = [("isamashi", 29.5, 36.5), ("fushigi", 63.5, 69.5), ("goketsu", 63.5, 112.5), ("pretty", 28.5, 142.5)]
# pocket (cut through the card, white floor), medal sticker inside it, three rings round it (mm)
R_POCKET, R_DISC, R_RINGS = 14.45, 11.85, (18.35, 17.05, 15.75)
LW = 0.34                                # line weight of all the line art
BAND_HW, BAND_OFF = 2.9, 6.6             # the double-line circuit: half width, offset outward from the slot centres


def n(v):
    s = "%.1f" % v
    s = s[:-2] if s.endswith(".0") else s
    return s.replace("0.", ".", 1) if s.startswith("0.") else s.replace("-0.", "-.", 1)


def sx(page, d):
    """spread x (mm) of a point `d` mm from the gutter edge of page 'L' or 'R'."""
    return PW - d if page == "L" else PW + GAP + d


def poly_d(pts):
    pts = [(round(x * U), round(y * U)) for x, y in pts]
    out = "M%d %d" % pts[0]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        out += "l%d %d" % (x1 - x0, y1 - y0)
    return out + "z"


def circle_d(cx, cy, r):
    return "M%s %sa%s %s 0 1 0 %s 0a%s %s 0 1 0 %s 0z" % (n((cx - r) * U), n(cy * U), n(r * U), n(r * U), n(2 * r * U),
                                                         n(r * U), n(r * U), n(-2 * r * U))


def script_line(polys, x, y, height, align="left", angle=0.0):
    """filled script glyphs (cover-unit polygons) scaled to `height` mm, placed at (x, y) mm."""
    a = np.vstack([np.asarray(p, float) for p in polys])
    lo, hi = a.min(0), a.max(0)
    k = height / (hi[1] - lo[1])
    w = (hi[0] - lo[0]) * k
    ox = {"left": 0, "right": -w, "centre": -w / 2}[align]
    ca, sa = math.cos(angle), math.sin(angle)
    d = ""
    for p in polys:
        q = (np.asarray(p, float) - lo) * k + [ox, -height / 2]
        q = np.stack([q[:, 0] * ca - q[:, 1] * sa, q[:, 0] * sa + q[:, 1] * ca], 1) + [x, y]
        d += poly_d(q)
    return d


def spine_script_polys():
    out = []
    for sh in g["spine"]["script"]:
        if "poly" in sh:
            out.append(sh["poly"])
        else:
            cx, cy = sh.get("circle", sh.get("ellipse"))[:2]
            rx = sh["circle"][2] if "circle" in sh else sh["ellipse"][2]
            ry = sh["circle"][2] if "circle" in sh else sh["ellipse"][3]
            t = np.linspace(0, 2 * np.pi, 28, endpoint=False)
            out.append(np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], 1).tolist())
    out.sort(key=lambda p: np.mean(np.asarray(p)[:, 0]))
    return out


SCRIPT = spine_script_polys()
ring = {r["tribe"]: r for r in g["rings"]}
sym = {s["tribe"]: s for s in g["symbols"]}
centre = (PW + GAP / 2, PH / 2)

fills_white = []                       # glyphs
# line art as "outlines of unions": every shape of a level is drawn grown by LW in ink, then exactly in card
# colour, so overlapping bands, rings, horns and boxes merge into one continuous double line.
LEVELS = [{"circ": [], "band": [], "poly": []} for _ in R_RINGS]   # outermost first
pockets, discs, slot_meta = [], [], []


def unit(x, y):
    L = math.hypot(x, y)
    return x / L, y / L


def horn(cx, cy, ux, uy, r0, r1, hw, nib):
    """a tapered spike from inside the ring out to r1; outer horns end in a crossbar and a flat post."""
    px, py = -uy, ux
    P = lambda r, w: (cx + ux * r + px * w, cy + uy * r + py * w)
    if not nib:
        return [P(r0, hw), P(r1, 0), P(r0, -hw)]
    rs = r1 - 3.4
    side = [P(r0, hw), P(rs, .8), P(rs, 1.3), P(rs + .9, 1.3), P(rs + .9, .65), P(r1, .65)]
    return side + [P(r, -w) for (r, w) in [(r1, .65), (rs + .9, .65), (rs + .9, 1.3), (rs, 1.3), (rs, .8), (r0, hw)]]


for page, slots in (("L", SLOTS_L), ("R", SLOTS_R)):
    pts = [(sx(page, d), y) for _, d, y in slots]
    toward_gutter = 1 if page == "L" else -1
    # the circuit: a band between neighbouring slots, pushed outward, a script label set inside it
    chunks = [SCRIPT[0:3], SCRIPT[3:6], SCRIPT[9:12]]
    for (a, b), gl in zip(zip(pts, pts[1:]), chunks):
        dx, dy = unit(b[0] - a[0], b[1] - a[1])
        nx, ny = -dy, dx
        mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        if nx * (mx - centre[0]) + ny * (my - centre[1]) < 0:
            nx, ny = -nx, -ny
        A = (a[0] + nx * BAND_OFF, a[1] + ny * BAND_OFF); Bp = (b[0] + nx * BAND_OFF, b[1] + ny * BAND_OFF)
        LEVELS[0]["band"].append([A, Bp])
        ang = math.atan2(dy, dx)
        if abs(ang) > math.pi / 2 + 1e-6:
            ang += math.pi
        fills_white.append(script_line(gl, mx + nx * BAND_OFF, my + ny * BAND_OFF, 2.3, "centre", ang))
    # arms from the first and last slot to a box at the gutter, each box holding one glyph
    for (cx, cy), dy, gl in ((pts[0], -6.2, SCRIPT[2:3]), (pts[-1], 5.4, SCRIPT[8:9])):
        bx = sx(page, 7.6)
        LEVELS[0]["band"].append([(cx, cy + dy), (bx, cy + dy)])
        hw_, hh_ = 3.3, 3.6
        LEVELS[0]["poly"].append([(bx - hw_, cy + dy - hh_), (bx + hw_, cy + dy - hh_), (bx + hw_, cy + dy + hh_), (bx - hw_, cy + dy + hh_)])
        fills_white.append(script_line(gl, bx, cy + dy, 3.0, "centre"))
    for (tribe, d, y), (cx, cy) in zip(slots, pts):
        ux, uy = unit(cx - centre[0], cy - centre[1])
        for lv, r in zip(LEVELS, R_RINGS):
            lv["circ"].append((cx, cy, r))
        # outer horn (with a nested outline one level in) and the plain inner horn
        LEVELS[0]["poly"].append(horn(cx, cy, ux, uy, R_RINGS[0] - 1.2, 28.6, 2.7, True))
        LEVELS[1]["poly"].append(horn(cx, cy, ux, uy, R_RINGS[1] - 1.2, 26.4, 1.25, False))
        LEVELS[0]["poly"].append(horn(cx, cy, -ux, -uy, R_RINGS[0] - 1.2, 26.0, 2.3, False))
        pockets.append((cx, cy))
        rg = ring[tribe]
        k = 0.8 * R_DISC / (rg["r"] - rg["t"] / 2)          # cover medallion -> this disc, symbol a little inside the rim
        sd = "".join(poly_d((np.asarray(p, float) - [rg["cx"], rg["cy"]]) * k + [cx, cy]) for p in sym[tribe]["paths"])
        discs.append((TRIBE_COLOUR[tribe], circle_d(cx, cy, R_DISC), sd))
        slot_meta.append({"page": page, "tribe": tribe, "d": d, "y": y, "sx": round(cx, 2), "ux": round(ux, 4), "uy": round(uy, 4)})

# the logo, split at the gutter: the left glyph on the left sheet, the right glyph on the right
Lg = g["logo"]
loops = [np.asarray(p, float) for p in Lg["loops"]]
ys = np.vstack(loops)[:, 1]
k = 39.0 / (ys.max() - ys.min())
ymid = (ys.max() + ys.min()) / 2
logo_d = []
for side in ("L", "R"):
    mine = [p for p in loops if (p[:, 0].mean() < 853) == (side == "L")]
    circ = [c for c in Lg["circles"] if (c[0] < 853) == (side == "L")]
    xs = np.vstack(mine)[:, 0]
    anchor = xs.max() if side == "L" else xs.min()
    tx = sx(side, 5.0)
    f = lambda x, y: ((x - anchor) * k + tx, (y - ymid) * k + PH / 2)
    for p in mine:
        logo_d.append(poly_d([f(x, y) for x, y in p]))
    for cx, cy, r in circ:
        X, Y = f(cx, cy)
        logo_d.append(circle_d(X, Y, r * k))
logo_w = Lg["loop_w"] * k

# text blocks: top-left of the left sheet, bottom-right of the right sheet
tt, tb = g["traced"]["txt_top"], g["traced"]["txt_bot"]
for i, (src, h) in enumerate(((tt, 3.0), (tb, 3.0), (SCRIPT, 3.0))):
    fills_white.append(script_line(src, 17.5, 16.5 + i * 5.4, h, "left"))
for i, (src, h) in enumerate(((tb, 3.0), (SCRIPT, 3.0), (tt, 3.0))):
    fills_white.append(script_line(src, sx("R", 101.0), 148.5 + i * 5.4, h, "right"))

W_, H_ = round(SW * U), round(PH * U)
P_ = lambda pts: "M" + "L".join("%d %d" % (round(x * U), round(y * U)) for x, y in pts)
parts = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W_} {H_}">',
    '<defs><filter id="p" x="0" y="0" width="1" height="1"><feTurbulence type="fractalNoise" baseFrequency=".55" numOctaves="2" seed="5"/>'
    '<feColorMatrix values="0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 0 0 0 .07 0"/><feComposite in2="SourceGraphic" operator="in"/></filter></defs>',
    f'<path fill="{CARD}" d="M0 0h{W_}v{H_}H0z"/><path fill="#fff" filter="url(#p)" d="M0 0h{W_}v{H_}H0z"/>',
]
for lv in LEVELS:
    for colour, grow in ((INK, LW), (CARD, 0.0)):
        circ = "".join(circle_d(cx, cy, r + grow) for cx, cy, r in lv["circ"])
        poly = "".join(poly_d(p) for p in lv["poly"])
        parts.append(f'<path fill="{colour}" d="{circ}"/>')
        if poly:
            st = f' stroke="{colour}" stroke-width="{n(2 * grow * U)}" stroke-linejoin="miter"' if grow else ""
            parts.append(f'<path fill="{colour}"{st} d="{poly}"/>')
        if lv["band"]:
            parts.append(f'<path fill="none" stroke="{colour}" stroke-width="{n((2 * BAND_HW + 2 * grow) * U)}" stroke-linecap="butt" d="{"".join(P_(b) for b in lv["band"])}"/>')
# the pockets' white floors, then the medals
parts.append(f'<path fill="{INK}" d="{"".join(circle_d(x, y, R_POCKET) for x, y in pockets)}"/>')
parts.append(f'<g fill="none" stroke="{INK}" stroke-width="{n(logo_w * U)}" stroke-linejoin="round"><path d="{"".join(logo_d)}"/></g>')
parts.append(f'<path fill="{INK}" d="{"".join(fills_white)}"/>')
for colour, cd, sd in discs:
    parts.append(f'<path fill="{colour}" d="{cd}"/><path fill="#111" stroke="#f4f4f0" stroke-width="{n(.55 * U)}" paint-order="stroke" fill-rule="evenodd" d="{sd}"/>')
parts.append('</svg>')
code = "".join(parts)

os.makedirs(os.path.join(SITE, "textures"), exist_ok=True)
open(os.path.join(SITE, "textures", "spread.svg"), "w", encoding="utf-8").write(code)
B["page"] = {"W": PW, "H": PH, "inset": INSET, "gap": GAP, "disc": R_DISC, "pocket": R_POCKET,
             # medal pockets: d = distance from the gutter edge, y = from the top (mm); sx = x across the spread;
             # (ux, uy) = outward direction, where the outer horn points
             "slots": slot_meta}
json.dump(B, open(os.path.join(SITE, "book.json"), "w"), indent=1)

# flat preview: the two sheets with the gutter between them
html = ('<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Summoning spread</title><style>html,body{margin:0;height:100%;background:#16110f}body{display:grid;place-items:center}'
        f'svg{{display:block;width:min(96vw,calc(94vh*{SW}/{PH}));height:auto;filter:drop-shadow(0 2vh 3vh #0009)}}</style>{code}</html>')
open(os.path.join(OUT, "book-spread.svg"), "w", encoding="utf-8").write(code)
open(os.path.join(OUT, "book-spread.html"), "w", encoding="utf-8").write(html)
print("spread %.0f x %.0f mm (gutter %.1f)  svg %.1f KB" % (SW, PH, GAP, len(code) / 1024))
