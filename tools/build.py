"""geom.json -> optimised front/back covers as standalone SVG + HTML (pure vector, no images).

usage: python build.py <dir with geom.json> <out dir>

Size optimisations:
  * every filled shape merged into ONE even-odd path (shapes never overlap, only nest)
  * stroked shapes merged per stroke width (rings / logo outlines / logo circles)
  * polylines simplified (Ramer-Douglas-Peucker, EPS units), integer coordinates
  * relative commands, h/v for axis-aligned runs, implicit repeats, minimal separators
  * colours inlined, short ids, no whitespace
"""
import json, math, os, shutil, sys
import numpy as np, cv2

S, OUTDIR = sys.argv[1], sys.argv[2]
g = json.load(open(S + "/geom.json"))

W, H, HINGE = 1608, 2124, 52
EPS = 0.45            # max deviation from the traced outline, in cover units (cover is 1608 wide)


def num(v):
    v = round(v, 1)
    s = ("%d" % v) if v == int(v) else ("%.1f" % v)
    return s.replace("0.", ".", 1) if s.startswith("0.") else s.replace("-0.", "-.", 1)


class Path:
    """compact path-data writer: relative commands, implicit repeats, minimal separators.
    Coordinates are quantised to q (1 or 0.1 units); the pen position is tracked in quantised
    integers so rounding never accumulates from one shape to the next."""

    def __init__(self, q=1):
        self.q = q
        self.out, self.cmd, self.prev, self.cur = [], None, None, (0, 0)

    def _n(self, v):                       # quantised int -> text
        return num(v * self.q)

    def _emit(self, c, *vals):
        if c != self.cmd:
            self.out.append(c); self.prev = None
        for v in vals:
            t = self._n(v)
            if self.prev is not None and not (t[0] == "-" or (t[0] == "." and "." in self.prev)):
                self.out.append(" ")
            self.out.append(t); self.prev = t
        self.cmd = "l" if c == "m" else c

    def _qi(self, v):
        return int(round(v / self.q))

    def poly(self, pts):
        pts = [(self._qi(x), self._qi(y)) for x, y in pts]
        clean = []
        for p in pts:
            if clean and p == clean[-1]:
                continue
            clean.append(p)
        while len(clean) > 1 and clean[0] == clean[-1]:
            clean.pop()
        changed = True
        while changed and len(clean) > 3:
            changed = False
            for i in range(len(clean)):
                a, b, c = clean[i - 1], clean[i], clean[(i + 1) % len(clean)]
                if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) == 0:
                    clean.pop(i); changed = True; break
        if len(clean) < 3:
            return
        x0, y0 = clean[0]
        self._emit("m", x0 - self.cur[0], y0 - self.cur[1])
        cx, cy = x0, y0
        for x, y in clean[1:]:
            dx, dy = x - cx, y - cy
            if dy == 0:
                self._emit("h", dx)
            elif dx == 0:
                self._emit("v", dy)
            else:
                self._emit("l", dx, dy)
            cx, cy = x, y
        self.out.append("z"); self.cmd = "z"; self.prev = None
        self.cur = (x0, y0)

    def ellipse(self, cx, cy, rx, ry):
        x0, y0 = self._qi(cx - rx), self._qi(cy)
        rxq, ryq = self._qi(rx), self._qi(ry)
        self._emit("m", x0 - self.cur[0], y0 - self.cur[1])
        n = self._n
        self.out.append("a%s %s 0 1 0 %s 0 %s %s 0 1 0 %s 0z" % (n(rxq), n(ryq), n(2 * rxq), n(rxq), n(ryq), n(-2 * rxq)))
        self.cmd = "z"; self.prev = None; self.cur = (x0, y0)

    def circle(self, cx, cy, r):
        self.ellipse(cx, cy, r, r)

    def d(self):
        # a path may start with a relative "m": its first pair is absolute, the implicit pairs after it stay
        # relative (an "M" would turn them into absolute points)
        return "".join(self.out)


def simplify(p, eps=EPS):
    a = np.asarray(p, np.float32).reshape(-1, 1, 2)
    return cv2.approxPolyDP(a, eps, True).reshape(-1, 2)


def rect(x, y, w, h):
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def stripes(width=W):
    return [rect(0, g["rects"][n][1], width, g["rects"][n][3])
            for n in ("stripe_top_thick", "stripe_top_thin", "stripe_bot_thin", "stripe_bot_thick")]


def front_gold():
    fill = Path()
    for p in stripes():
        fill.poly(p)
    for n in ("frame_top_a", "frame_top_b", "frame_bot_a", "frame_bot_b"):
        fill.poly(rect(*g["rects"][n]))
    for polys in g["traced"].values():
        for p in polys:
            fill.poly(simplify(p))
    for s in g["symbols"]:
        for p in s["paths"]:
            fill.poly(simplify(p))
    rings = Path(q=0.1)
    for r in g["rings"]:
        rings.circle(r["cx"], r["cy"], r["r"])
    L = g["logo"]
    loops = Path()
    for p in L["loops"]:
        loops.poly(p)
    lc = Path(q=0.1)
    for cx, cy, r in L["circles"]:
        lc.circle(cx, cy, r)
    tw = g["rings"][0]["t"]
    return (f'<path d="{fill.d()}"/>'
            f'<g fill="none" stroke="url(#g)"><path stroke-width="{num(tw)}" d="{rings.d()}"/>'
            f'<path stroke-width="{num(L["loop_w"])}" stroke-linejoin="round" d="{loops.d()}"/>'
            f'<path stroke-width="{num(L["circle_w"])}" d="{lc.d()}"/></g>')


def back_gold():
    fill = Path()
    for p in stripes():
        fill.poly(p)
    E = g["emblem"]
    fill.circle(E["cx"], E["cy"], E["r"])
    for p in E["holes"]:
        fill.poly(simplify(p))
    return f'<path d="{fill.d()}"/>'


SP = g.get("spine")

# ---- the real book: 187 (H) x 147 (W) mm, thickness D below. Everything below is derived from it.
BOOK = {"H": 187.0, "W": 147.0, "D": 28.0}   # D doubled from the 14 mm listing, at the owner's request
MM = H / BOOK["H"]                         # cover units per mm (11.36)
FACE = W / MM                              # flat face of a cover, mm (141.6): the art's width
SPINE_R = BOOK["W"] - FACE                 # the rest of the 147 mm is the spine's round-over (5.4 mm)
BOARD = 2.2                                # board thickness, mm
CORNER = 3.0                               # fore-edge corner radius, mm ("slightly rounded")
ARC = (BOOK["D"] - 2 * SPINE_R) + math.pi * SPINE_R   # spine cloth, measured around the curve (20.2 mm)
WS = round(ARC * MM)                       # spine panel width in cover units
RC = round(CORNER * MM)                    # corner radius in cover units
FOIL3D = "#ffe29b"                         # physical gold base colour for the 3D textures
SCRIPT_FILL = 0.62                         # the spine script spans this share of the spine width


def spine_gold():
    fill = Path(q=0.1)                      # small glyphs: 0.1-unit precision
    for p in stripes(WS):
        fill.poly(p)
    # bounding box of the whole script line, then scale it about its centre to fit the real spine
    xs, ys = [], []
    for sh in SP["script"]:
        if "poly" in sh:
            a = np.asarray(sh["poly"]); xs += [a[:, 0].min(), a[:, 0].max()]; ys += [a[:, 1].min(), a[:, 1].max()]
        else:
            cx, cy, rx = sh.get("circle", sh.get("ellipse"))[:3]
            ry = sh["ellipse"][3] if "ellipse" in sh else rx
            xs += [cx - rx, cx + rx]; ys += [cy - ry, cy + ry]
    c = np.array([(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2])
    k = SCRIPT_FILL * WS / (max(xs) - min(xs))
    to = lambda x, y: (np.array([x, y]) - c) * k + [WS / 2, c[1]]
    for sh in SP["script"]:
        if "circle" in sh:
            cx, cy, r = sh["circle"]; fill.circle(*to(cx, cy), r * k)
        elif "ellipse" in sh:
            cx, cy, rx, ry = sh["ellipse"]; fill.ellipse(*to(cx, cy), rx * k, ry * k)
        else:
            fill.poly([to(x, y) for x, y in sh["poly"]])
    return f'<path d="{fill.d()}"/>'


DEFS = (
    '<defs>'
    '<linearGradient id="c" x2="1" y2="1"><stop stop-color="#7e2e2f"/><stop offset=".55" stop-color="#742a2b"/>'
    '<stop offset="1" stop-color="#672425"/></linearGradient>'
    '<pattern id="w" width="6" height="6" patternUnits="userSpaceOnUse"><path d="M0 0h6v3H0z" opacity=".05"/>'
    '<path d="M0 0h3v6H0z" fill="#fff" opacity=".025"/></pattern>'
    '<filter id="n" x="0" y="0" width="1" height="1"><feTurbulence type="fractalNoise" baseFrequency=".9 .35" numOctaves="3" seed="7"/>'
    '<feColorMatrix values="0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -1.1 .62"/><feComposite in2="SourceGraphic" operator="in"/></filter>'
    f'<linearGradient id="g" gradientUnits="userSpaceOnUse" x2="{W}" y2="{H}">'
    '<stop stop-color="#a47a1c"/><stop offset=".16" stop-color="#d6ba68"/><stop offset=".3" stop-color="#e8d68e"/>'
    '<stop offset=".42" stop-color="#c8a042"/><stop offset=".56" stop-color="#d6ba68"/><stop offset=".68" stop-color="#e8d68e"/>'
    '<stop offset=".82" stop-color="#c8a042"/><stop offset="1" stop-color="#a47a1c"/></linearGradient>'
    '<filter id="s" x="-.02" y="-.02" width="1.04" height="1.04" color-interpolation-filters="sRGB">'
    '<feTurbulence type="fractalNoise" baseFrequency="1.4" numOctaves="2" seed="3"/>'
    '<feColorMatrix values="0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 0 0 0 .5 -.18"/>'
    '<feComposite in2="SourceGraphic" operator="in"/><feBlend in2="SourceGraphic" mode="soft-light" result="f"/>'
    '<feOffset in="SourceAlpha" dy="1.6"/><feGaussianBlur stdDeviation="1" result="b"/>'
    '<feFlood flood-color="#2a0306" flood-opacity=".55"/><feComposite in2="b" operator="in"/>'
    '<feMerge><feMergeNode/><feMergeNode in="f"/></feMerge></filter>'
    '<linearGradient id="h"><stop stop-color="#fff" stop-opacity=".1"/><stop offset=".55" stop-color="#fff" stop-opacity=".04"/>'
    '<stop offset=".86" stop-opacity=".38"/><stop offset="1" stop-opacity=".05"/></linearGradient>'
    '<linearGradient id="e"><stop offset=".985" stop-opacity="0"/><stop offset="1" stop-opacity=".35"/></linearGradient>'
    '</defs>'
)


# spine extra: rounded-spine shading
SDEFS = (
    '<linearGradient id="r"><stop stop-opacity=".32"/><stop offset=".07" stop-opacity="0"/><stop offset=".93" stop-opacity="0"/>'
    '<stop offset="1" stop-opacity=".32"/></linearGradient>'
)


def outline(width, left, right, r=RC):
    """panel outline with the chosen outer corners rounded (radius r)."""
    d = f"M{r if left else 0} 0"
    d += f"H{width - r}a{r} {r} 0 0 1 {r} {r}V{H - r}a{r} {r} 0 0 1 -{r} {r}" if right else f"H{width}V{H}"
    d += f"H{r}a{r} {r} 0 0 1 -{r} -{r}V{r}a{r} {r} 0 0 1 {r} -{r}z" if left else "H0z"
    return d


def panel(gold, side, flat=True):
    """inner SVG content of one panel, in its own 0..width coordinates.
    flat=False is the 3D-model texture: no baked edge shading and no baked foil gradient or stamp shadow.
    The foil is flat physical gold (sRGB #ffe29b, about linear 1.0/.77/.34) so the model's reflections
    alone shade it."""
    if not flat:
        gold = gold.replace("url(#g)", FOIL3D)
    if side == "spine":
        full = f'M0 0h{WS}v{H}H0z'
        return (f'<path fill="url(#c)" d="{full}"/><path fill="url(#w)" d="{full}"/>'
                f'<path fill="#3b0508" filter="url(#n)" opacity=".55" d="{full}"/>'
                + (f'<g fill="url(#g)" fill-rule="evenodd" filter="url(#s)">{gold}</g>' if flat else f'<g fill="{FOIL3D}" fill-rule="evenodd">{gold}</g>')
                + (f'<path fill="url(#r)" d="{full}"/>' if flat else ''))
    flip = "" if side == "front" else f' transform="matrix(-1 0 0 1 {W} 0)"'
    full = f'M0 0h{W}v{H}H0z'
    return (f'<path fill="url(#c)" d="{full}"/><path fill="url(#w)" d="{full}"/>'
            f'<path fill="#3b0508" filter="url(#n)" opacity=".55" d="{full}"/>'
            + (f'<g fill="url(#g)" fill-rule="evenodd" filter="url(#s)">{gold}</g>' if flat else f'<g fill="{FOIL3D}" fill-rule="evenodd">{gold}</g>')
            + f'<g{flip}><path fill="url(#h)" d="M0 0h{HINGE}v{H}H0z"/>'
            + (f'<path fill="url(#e)" d="{full}"/>' if flat else '') + '</g>')


def svg(gold, side, flat=True):
    """flat: the fore-edge corners are rounded (radius CORNER), the hinge side stays square
    because it runs on into the spine."""
    width = WS if side == "spine" else W
    defs = DEFS.replace("</defs>", SDEFS + "</defs>") if side == "spine" else DEFS
    body = panel(gold, side, flat)
    if flat and side != "spine":
        clip = outline(W, side == "back", side == "front")
        defs = defs.replace("</defs>", f'<clipPath id="o"><path d="{clip}"/></clipPath></defs>')
        body = f'<g clip-path="url(#o)">{body}</g>'
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {H}">{defs}{body}</svg>'


def wrap_svg(back, spine, front):
    """back | spine | front as one continuous case: the stripes run straight across all three."""
    total = W + WS + W
    clip = f'<clipPath id="o"><path d="{outline(total, True, True)}"/></clipPath>'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total} {H}">'
            f'{DEFS.replace("</defs>", SDEFS + clip + "</defs>")}<g clip-path="url(#o)">'
            f'<g>{panel(back, "back")}</g><g transform="translate({W} 0)">{panel(spine, "spine")}</g>'
            f'<g transform="translate({W + WS} 0)">{panel(front, "front")}</g></g></svg>')


def html(svg_code, side, w=W):
    return ('<!DOCTYPE html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Book cover - {side}</title><style>'
            'html,body{margin:0;height:100%;background:#16110f}body{display:grid;place-items:center}'
            f'svg{{display:block;height:min(94vh,calc(94vw*{H}/{w}));aspect-ratio:{w}/{H};'
            'filter:drop-shadow(0 2.5vh 3vh #0008) drop-shadow(0 .4vh .6vh #0006)}</style>' + svg_code + '</html>')


parts = {"front": front_gold(), "back": back_gold()}
jobs = [("front", "book-cover"), ("back", "book-back")]
if SP:
    parts["spine"] = spine_gold()
    jobs.append(("spine", "book-spine"))
for side, name in jobs:
    code = svg(parts[side], side)
    open(f"{OUTDIR}/{name}.svg", "w", encoding="utf-8").write(code)
    page = html(code, side, WS if side == "spine" else W)
    open(f"{OUTDIR}/{name}.html", "w", encoding="utf-8").write(page)
    print("%-10s svg %5.1f KB   html %5.1f KB" % (name, len(code) / 1024, len(page) / 1024))

if SP:
    code = wrap_svg(parts["back"], parts["spine"], parts["front"])
    open(f"{OUTDIR}/book-wrap.svg", "w", encoding="utf-8").write(code)
    page = html(code, "wrap", W + WS + W)
    open(f"{OUTDIR}/book-wrap.html", "w", encoding="utf-8").write(page)
    print("%-10s svg %5.1f KB   html %5.1f KB" % ("book-wrap", len(code) / 1024, len(page) / 1024))

# ---- the 3D page: textures (no baked edge shading) + the book's real measurements
if SP:
    site = os.path.join(OUTDIR, "site"); tex = os.path.join(site, "textures")
    os.makedirs(tex, exist_ok=True)
    for side in ("front", "back", "spine"):
        open(os.path.join(tex, side + ".svg"), "w", encoding="utf-8").write(svg(parts[side], side, flat=False))
    # the script glyphs, one path per shape (left to right), for the page's loader
    shapes = []
    for sh in SP["script"]:
        q = Path(q=0.1)
        if "circle" in sh:
            q.circle(*sh["circle"]); x = sh["circle"][0]
        elif "ellipse" in sh:
            q.ellipse(*sh["ellipse"]); x = sh["ellipse"][0]
        else:
            q.poly(sh["poly"]); x = float(np.mean(np.asarray(sh["poly"])[:, 0]))
        shapes.append((x, q.d()))
    allx = [v for sh in SP["script"] for v in (np.asarray(sh["poly"])[:, 0] if "poly" in sh else
            [sh.get("circle", sh.get("ellipse"))[0] - sh.get("circle", sh.get("ellipse"))[2],
             sh.get("circle", sh.get("ellipse"))[0] + sh.get("circle", sh.get("ellipse"))[2]])]
    ally = [v for sh in SP["script"] for v in (np.asarray(sh["poly"])[:, 1] if "poly" in sh else
            [sh.get("circle", sh.get("ellipse"))[1] - sh.get("circle", sh.get("ellipse"))[-1],
             sh.get("circle", sh.get("ellipse"))[1] + sh.get("circle", sh.get("ellipse"))[-1]])]
    vb = [round(min(allx) - 2, 1), round(min(ally) - 2, 1), round(max(allx) - min(allx) + 4, 1), round(max(ally) - min(ally) + 4, 1)]
    script = {"viewBox": " ".join(map(str, vb)), "paths": [d for _, d in sorted(shapes)]}
    bj = os.path.join(site, "book.json")
    keep = json.load(open(bj)) if os.path.exists(bj) else {}          # keeps "page" from summon.py
    keep.update({"script": script, "H": BOOK["H"], "W": BOOK["W"], "D": BOOK["D"], "face": round(FACE, 3), "spineR": round(SPINE_R, 3),
               "board": BOARD, "corner": CORNER, "arc": round(ARC, 3), "units": {"W": W, "WS": WS, "H": H}})
    json.dump(keep, open(bj, "w"), indent=1)
    print("site textures + book.json   spine %d units = %.1f mm round a %.1f mm radius" % (WS, ARC, SPINE_R))
