"""Rebuild the double-outline 'yo' logo as clean rectilinear stroke paths + circles, fit to the photo."""
import json, sys
import numpy as np, cv2
from PIL import Image

PROJ = "D:/Claude Work/Yokai Watch/"
OUT = sys.argv[1]
OX, OY, K = 76.0, 12.0, 4.0

wp = np.array(Image.open(PROJ + "wallpaper ver.jpg").convert("RGB")).astype(np.float32)
WMASK = ((wp[..., 1] > 0.5 * wp[..., 0]) & (wp[..., 0] > 90)).astype(np.uint8)
ph = np.array(Image.open(PROJ + "1000086017_2.jpg").convert("RGB")).astype(np.float32)
PG = np.clip((ph[..., 1] - 75) / 80, 0, 1)

x0, y0, x1, y1 = 1445, 700, 1925, 1165
sub = WMASK[y0:y1, x0:x1].copy()
sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
n, lab, st, _ = cv2.connectedComponentsWithStats(sub, 8)
H, W = sub.shape


def rectilinear(c):
    """dense contour -> axis-aligned polygon (list of vertices)."""
    a = cv2.approxPolyDP(c, 2.0, True).reshape(-1, 2).astype(float)
    segs = []
    m = len(a)
    for i in range(m):
        p, q = a[i], a[(i + 1) % m]
        d = q - p
        L = np.hypot(*d)
        if L < 7:
            continue
        o = "H" if abs(d[0]) > abs(d[1]) else "V"
        val = (p[1] + q[1]) / 2 if o == "H" else (p[0] + q[0]) / 2
        segs.append([o, val * L, L])
    # merge consecutive same orientation (cyclic)
    merged = []
    for s in segs:
        if merged and merged[-1][0] == s[0]:
            merged[-1][1] += s[1]; merged[-1][2] += s[2]
        else:
            merged.append(list(s))
    if len(merged) > 1 and merged[0][0] == merged[-1][0]:
        merged[0][1] += merged[-1][1]; merged[0][2] += merged[-1][2]; merged.pop()
    vals = [(o, v / L) for o, v, L in merged]
    assert all(vals[i][0] != vals[(i + 1) % len(vals)][0] for i in range(len(vals))), "not alternating"
    verts = []
    for i in range(len(vals)):
        A, B = vals[i], vals[(i + 1) % len(vals)]
        x = A[1] if A[0] == "V" else B[1]
        y = A[1] if A[0] == "H" else B[1]
        verts.append((x, y))
    return np.array(verts)


def offset(poly, d):
    """offset rectilinear polygon by d along edge normals (miter)."""
    m = len(poly)
    out = []
    for i in range(m):
        p0, p1, p2 = poly[i - 1], poly[i], poly[(i + 1) % m]
        e1 = (p1 - p0) / np.linalg.norm(p1 - p0)
        e2 = (p2 - p1) / np.linalg.norm(p2 - p1)
        n1 = np.array([e1[1], -e1[0]]); n2 = np.array([e2[1], -e2[0]])
        out.append(p1 + d * (n1 + n2))
    return np.array(out)


def area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * (x * np.roll(y, -1) - np.roll(x, -1) * y).sum()


loops, circles = [], []
for i in range(1, n):
    x, y, w, h, a = st[i]
    if a < 300 or x == 0 or y == 0 or x + w >= W or y + h >= H:
        continue
    comp = (lab == i).astype(np.uint8)
    cs, hier = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    ext = [c for c, hh in zip(cs, hier[0]) if hh[3] == -1][0]
    holes = [c for c, hh in zip(cs, hier[0]) if hh[3] != -1]
    hole = max(holes, key=cv2.contourArea)
    (cx, cy), R = cv2.minEnclosingCircle(ext)
    circ = cv2.contourArea(ext) / (np.pi * R * R)
    P_out = cv2.arcLength(ext, True); P_in = cv2.arcLength(hole, True)
    t = 2 * a / (P_out + P_in)
    if circ > 0.85:
        (hx, hy), r_in = cv2.minEnclosingCircle(hole)
        circles.append(((cx + hx) / 2 + x0, (cy + hy) / 2 + y0, (R + r_in) / 2, R - r_in))
        print("circle", circles[-1])
    else:
        # use the inner edge (hole) - external touching circles never disturb it
        po = rectilinear(hole)
        loops.append((po, t))
        print("loop", len(po), "verts  t=%.2f" % t)

tl = np.median([t for _, t in loops]); tc = np.median([c[3] for c in circles])
_l = []
for po, t in loops:
    c1 = offset(po, tl / 2); c2 = offset(po, -tl / 2)
    cl = c1 if abs(area(c1)) > abs(area(c2)) else c2      # grow outward to the centreline
    _l.append((cl + [x0, y0], tl))
loops = _l
# outer concentric circles: radial profile of the mask around each inner circle
_c = list(circles)
for cx, cy, r, t in circles:
    ang = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    best = None
    for rr in np.arange(r + 6, r + 25, 0.25):
        xs = np.round(cx + rr * np.cos(ang)).astype(int); ys = np.round(cy + rr * np.sin(ang)).astype(int)
        v = WMASK[ys, xs].mean()
        if best is None or v > best[0]:
            best = (v, rr)
    print("outer circle r", best[1], "cover", best[0])
    _c.append((cx, cy, best[1], t))
circles = _c
print("median loop t", tl, "circle t", tc)


# ---- fit to photo: rasterise strokes with transform (s, tx, ty) and stroke scale k
def rend(T, kst, shape, ox, oy, ss=4):
    s, tx, ty = T
    img = np.zeros((shape[0] * ss, shape[1] * ss), np.uint8)
    for cl, t in loops:
        p = np.round(((cl * s + [tx - ox, ty - oy]) * ss)).astype(np.int32)
        cv2.polylines(img, [p], True, 1, max(1, int(round(tl * s * kst * ss))), cv2.LINE_8)
    for cx, cy, r, t in circles:
        cv2.circle(img, (int(round((cx * s + tx - ox) * ss)), int(round((cy * s + ty - oy) * ss))),
                   int(round(r * s * ss)), 1, max(1, int(round(tc * s * kst * ss))))
    return cv2.resize(img.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_AREA)


allp = np.vstack([cl for cl, _ in loops])
bx0, by0 = allp.min(0); bx1, by1 = allp.max(0)
# photo bbox of logo ~ x200..376, y186..357
s0 = (376 - 200) / (bx1 - bx0 + 30)
T = (s0, 288 - s0 * (bx0 + bx1) / 2, 271 - s0 * (by0 + by1) / 2)
X0, Y0, X1, Y1 = 185, 170, 392, 372
tgt = PG[Y0:Y1, X0:X1]; tgt = tgt - tgt.mean()


def score(T, k):
    r = rend(T, k, tgt.shape, X0, Y0); r = r - r.mean()
    return (r * tgt).sum() / (np.sqrt((r * r).sum() * (tgt * tgt).sum()) + 1e-9)


best = (score(T, 1.0), T, 1.0)
for st_, ss_ in ((2, .02), (1, .01), (.5, .005), (.25, .0025)):
    improved = True
    while improved:
        improved = False
        _, (s, tx, ty), k = best
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
        for dx in (-st_, 0, st_):
            for dy in (-st_, 0, st_):
                for ds in (-ss_, 0, ss_):
                    for dk in (-0.05, 0, 0.05):
                        ns = s * (1 + ds)
                        c = (ns, tx + dx + cx * (s - ns), ty + dy + cy * (s - ns))
                        sc = score(c, k + dk)
                        if sc > best[0] + 1e-5:
                            best = (sc, c, k + dk); improved = True
sc, (s, tx, ty), k = best
print("logo fit", round(sc, 3), s, tx, ty, "stroke k", k)

conv = lambda p: ((np.asarray(p) * s + [tx, ty]) - [OX, OY]) * K
logo = {
    "loops": [conv(cl).round(2).tolist() for cl, _ in loops],
    "loop_w": round(tl * s * k * K, 3),
    "circles": [[*conv([cx, cy]).round(2).tolist(), round(r * s * K, 2)] for cx, cy, r, _ in circles],
    "circle_w": round(tc * s * k * K, 3),
}
g = json.load(open(OUT + "/geom.json"))
g["logo"] = logo
json.dump(g, open(OUT + "/geom.json", "w"))
