"""The spine's Yo-kai script, rebuilt from exact shapes (axis-aligned bars, circles, straight triangles),
then placed by fitting to the straight-on photo. Writes geom.json["spine"] = {WS, script: [polygons]}."""
import json, sys
import numpy as np, cv2

S = sys.argv[1]
UP = 2
geom = json.load(open(S + "/geom.json"))
WS = 480
RC = 1.4          # soft corner radius of bars (foil stamp corners are never razor sharp)


def fillet(poly, r=RC, n=5, min_turn=20):
    """round every corner of a polygon with radius r (any angle); tiny turns (arc samples) are left alone."""
    P = np.asarray(poly, float); m = len(P); out = []
    for i in range(m):
        A, V, B = P[i - 1], P[i], P[(i + 1) % m]
        d1 = (V - A) / np.linalg.norm(V - A); d2 = (B - V) / np.linalg.norm(B - V)
        turn = np.degrees(np.arccos(np.clip(np.dot(d1, d2), -1, 1)))
        if turn < min_turn:
            out.append(V); continue
        theta = np.radians(180 - turn)                     # interior angle
        t = min(r / np.tan(theta / 2), 0.45 * np.linalg.norm(V - A), 0.45 * np.linalg.norm(B - V))
        rr = t * np.tan(theta / 2)
        P1, P2 = V - t * d1, V + t * d2
        bis = (-d1 + d2); bis /= np.linalg.norm(bis)
        C = V + bis * rr / np.sin(theta / 2)
        a1 = np.arctan2(*(P1 - C)[::-1]); a2 = np.arctan2(*(P2 - C)[::-1])
        da = (a2 - a1 + np.pi) % (2 * np.pi) - np.pi       # short way round
        for k in range(n):
            ang = a1 + da * k / (n - 1)
            out.append(C + rr * np.array([np.cos(ang), np.sin(ang)]))
    return np.array(out)


def rect(x0, y0, x1, y1):
    return fillet([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def c_glyph(x0, y0, x1, y1, cx, cy, r):
    """rectangle whose right side is bitten by a circle: the 'C' around a dot."""
    dy = np.sqrt(r * r - (x1 - cx) ** 2)
    a_top = np.degrees(np.arctan2(-dy, x1 - cx)); a_bot = np.degrees(np.arctan2(dy, x1 - cx))
    arc = [(cx + r * np.cos(np.radians(t)), cy + r * np.sin(np.radians(t)))
           for t in np.linspace(a_top, a_bot - 360, 40)]          # the long way round, through the left
    return fillet([(x0, y0), (x1, y0)] + arc + [(x1, y1), (x0, y1)])


# measured in the close-up photo's frame (spine units). Each glyph is ONE outline (no overlaps);
# circles / ovals are exact arcs: ("circle", cx, cy, r) / ("ellipse", cx, cy, rx, ry)
SHAPES = [
    # word 1
    ("circle", 122.3, 1759.3, 9.6),                                         # .
    fillet([(134.8, 1743.5), (151.3, 1760.3), (134.8, 1777.0)]),            # > tall
    c_glyph(161.3, 1738.9, 183.1, 1776.4, 184.0, 1757.6, 13.0),             # C
    ("circle", 184.0, 1757.6, 6.9),                                         #   its dot
    rect(193.5, 1738.9, 211.5, 1745.7),                                     # three bars
    rect(193.5, 1752.6, 211.5, 1759.4),
    rect(193.5, 1766.4, 211.5, 1773.2),
    fillet([(219.4, 1738.9), (238.1, 1738.9), (238.1, 1745.5), (228.1, 1745.5), (228.1, 1749.4),
            (238.1, 1749.4), (238.1, 1756.0), (228.1, 1756.0), (228.1, 1764.0), (257.5, 1764.0),
            (257.5, 1771.6), (219.4, 1771.6)]),                             # E with long base
    ("ellipse", 247.85, 1750.4, 6.55, 9.6),                                 #   tall O
    fillet([(259.5, 1745.1), (272.9, 1754.5), (259.5, 1763.9)]),            # > small
    # word 2
    fillet([(304.4, 1736.4), (327.5, 1736.4), (327.5, 1746.4), (313.8, 1746.4), (313.8, 1755.8),
            (328.1, 1755.8), (328.1, 1768.9), (299.4, 1768.9), (299.4, 1755.8), (304.4, 1755.8)]),
    fillet([(331.5, 1735.1), (366.2, 1735.1), (366.2, 1767.0), (355.6, 1767.0), (355.6, 1745.8),
            (352.2, 1745.8), (352.2, 1767.0), (341.9, 1767.0), (341.9, 1745.8), (331.5, 1745.8)]),
    ("circle", 374.7, 1739.8, 5.6),
    fillet([(383.6, 1734.0), (394.0, 1734.0), (394.0, 1766.4), (383.6, 1766.4), (383.6, 1765.8),
            (370.6, 1758.0), (383.6, 1750.0)]),                             # < joined to the bar
]


def as_poly(sh, n=48):
    if isinstance(sh, tuple):
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        if sh[0] == "circle":
            _, cx, cy, r = sh; return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1)
        _, cx, cy, rx, ry = sh; return np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], 1)
    return sh


POLYS = [as_poly(s_) for s_ in SHAPES]

# ---------------- fit onto the straight-on photo (R4): translation + separate x / y scale
R4 = cv2.imread(S + "/R4.png")[..., ::-1].astype(np.float32)
r = R4[..., 1] / np.maximum(R4[..., 0], 1)
GOLD = np.clip((r - 0.52) / 0.16, 0, 1)
allp = np.vstack(POLYS); c = (allp.min(0) + allp.max(0)) / 2
X0, Y0 = (allp.min(0) - 22).astype(int); X1, Y1 = (allp.max(0) + 22).astype(int)
tgt = GOLD[Y0 * UP:Y1 * UP, X0 * UP:X1 * UP]


def raster(v, ss=2):
    sx, sy, dx, dy = v
    img = np.zeros((tgt.shape[0] * ss, tgt.shape[1] * ss), np.uint8)
    for p in POLYS:
        q = (((p - c) * [sx, sy] + c + [dx - X0, dy - Y0]) * UP * ss).round().astype(np.int32)
        cv2.fillPoly(img, [q], 1)
    return cv2.resize(img.astype(np.float32), (tgt.shape[1], tgt.shape[0]), interpolation=cv2.INTER_AREA)


def ncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


best = [0.98, 0.98, -9.0, -10.5]; bv = ncc(raster(best), tgt)
for st in ((0.03, 2.0), (0.01, 1.0), (0.005, 0.5), (0.0025, 0.25)):
    imp = True
    while imp:
        imp = False
        for i, d in ((0, st[0]), (1, st[0]), (2, st[1]), (3, st[1])):
            for sg in (-1, 1):
                v = list(best); v[i] += sg * d
                val = ncc(raster(v), tgt)
                if val > bv + 1e-5:
                    bv, best, imp = val, v, True
sx, sy, dx, dy = best
print("script fit %.3f  scale x %.3f y %.3f  shift %.1f, %.1f" % (bv, sx, sy, dx, dy))
# keep the glyphs centred on the spine (the design is symmetric about the spine's centre line)
tf = lambda P: (np.asarray(P, float) - c) * [sx, sy] + c + [dx, dy]
allq = np.vstack([tf(p) for p in POLYS])
shift = WS / 2 - (allq[:, 0].min() + allq[:, 0].max()) / 2        # centre on the spine
print("script centre moved by %.1f to the spine centre line" % shift)
out = []
for sh in SHAPES:
    if isinstance(sh, tuple):
        cx, cy = tf([sh[1], sh[2]]) + [shift, 0]
        if sh[0] == "circle":
            out.append({"circle": [round(cx, 2), round(cy, 2), round(sh[3] * (sx + sy) / 2, 2)]})
        else:
            out.append({"ellipse": [round(cx, 2), round(cy, 2), round(sh[3] * sx, 2), round(sh[4] * sy, 2)]})
    else:
        out.append({"poly": (tf(sh) + [shift, 0]).round(2).tolist()})
geom["spine"] = {"WS": WS, "script": out}
json.dump(geom, open(S + "/geom.json", "w"))
