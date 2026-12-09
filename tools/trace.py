"""Trace reference elements into vector geometry and fit them onto the book-cover photo.

Output: geom.json with every element already in COVER units
(cover units = photo px * 4, origin at photo (76,12)).
"""
import json, sys
import numpy as np, cv2
from PIL import Image

PROJ = "D:/Claude Work/Yokai Watch/"
ICONS = "C:/Users/Brownie/Desktop/Yokai Watch/Tribe Icons/"
OUT = sys.argv[1]
OX, OY, K = 76.0, 12.0, 4.0          # photo px -> cover units

# ---------------------------------------------------------------- reference maps
wp = np.array(Image.open(PROJ + "wallpaper ver.jpg").convert("RGB")).astype(np.float32)
WMASK = ((wp[..., 1] > 0.5 * wp[..., 0]) & (wp[..., 0] > 90)).astype(np.float32)

ph = np.array(Image.open(PROJ + "1000086017_2.jpg").convert("RGB")).astype(np.float32)
PG = np.clip((ph[..., 1] - 75) / 80, 0, 1)            # photo "goldness"


# ---------------------------------------------------------------- tracing helpers
def trace_mask(mask, up=4, eps=0.9, min_area=30):
    """mask (float 0..1, source px) -> list of contours (Nx2 float, source px)."""
    m = cv2.GaussianBlur(mask, (0, 0), 0.85)
    big = cv2.resize(m, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    b = (big > 0.5).astype(np.uint8)
    cs, hier = cv2.findContours(b, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    out = []
    if hier is None:
        return out
    for i, c in enumerate(cs):
        if abs(cv2.contourArea(c)) < min_area * up * up:
            continue
        d = c.reshape(-1, 2).astype(np.float64)
        if SMOOTH > 0 and len(d) > 16:
            k = int(3 * SMOOTH * up) | 1
            xs = np.arange(-k, k + 1); w = np.exp(-xs ** 2 / (2 * (SMOOTH * up) ** 2)); w /= w.sum()
            ext = np.vstack([d[-k:], d, d[:k]])
            d = np.stack([np.convolve(ext[:, i], w, mode="valid") for i in range(2)], 1)
        a = cv2.approxPolyDP(d.astype(np.float32).reshape(-1, 1, 2), eps, True).reshape(-1, 2).astype(np.float64)
        out.append((a + 0.5) / up - 0.5)
    return out


SMOOTH = 0.9


def components_in_box(mask, box, min_area=40):
    """keep only connected components lying fully inside box (x0,y0,x1,y1)."""
    x0, y0, x1, y1 = box
    sub = (mask[y0:y1, x0:x1] > 0.5).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(sub, 8)
    keep = np.zeros_like(sub, np.float32)
    H, W = sub.shape
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < min_area:
            continue
        if x == 0 or y == 0 or x + w >= W or y + h >= H:
            continue
        keep[lab == i] = 1
    return keep, (x0, y0)


def trace_box(mask, box, **kw):
    keep, (x0, y0) = components_in_box(mask, box, kw.pop("min_area_cc", 40))
    cs = trace_mask(keep, **kw)
    return [c + [x0, y0] for c in cs]


# ---------------------------------------------------------------- raster + fit
def raster(polys, T, shape, ss=4):
    """fill polys (even-odd) after transform T=(s,tx,ty) src->photo; antialiased."""
    s, tx, ty = T
    H, W = shape
    img = np.zeros((H * ss, W * ss), np.uint8)
    pts = [np.round((p * s + [tx, ty]) * ss).astype(np.int32) for p in polys]
    # even-odd: xor each polygon in
    for p in pts:
        layer = np.zeros_like(img)
        cv2.fillPoly(layer, [p], 1)
        img ^= layer
    return cv2.resize(img.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)


def bbox(polys):
    a = np.vstack(polys)
    return a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()


def fit(polys, T0, pad=8, ds=(3, 0.5), sr=(0.04, 0.005), fix_scale=False, rend=raster):
    """local search maximising correlation with photo goldness."""
    s0, tx0, ty0 = T0
    x0, y0, x1, y1 = bbox(polys)
    X0 = int(max(0, x0 * s0 + tx0 - pad)); Y0 = int(max(0, y0 * s0 + ty0 - pad))
    X1 = int(min(PG.shape[1], x1 * s0 + tx0 + pad)); Y1 = int(min(PG.shape[0], y1 * s0 + ty0 + pad))
    tgt = PG[Y0:Y1, X0:X1]
    tgt = tgt - tgt.mean()
    shape = tgt.shape

    def score(T):
        r = rend(polys, (T[0], T[1] - X0, T[2] - Y0), shape)
        r = r - r.mean()
        d = np.sqrt((r * r).sum() * (tgt * tgt).sum()) + 1e-9
        return (r * tgt).sum() / d

    best = (score(T0), T0)
    for step_t, step_s in [(1.0, sr[0] / 4), (0.5, sr[1] * 2), (0.25, sr[1])]:
        improved = True
        while improved:
            improved = False
            s, tx, ty = best[1]
            cand = []
            for dx in (-step_t, 0, step_t):
                for dy in (-step_t, 0, step_t):
                    for dsc in ((0,) if fix_scale else (-step_s, 0, step_s)):
                        if dx == dy == dsc == 0:
                            continue
                        ns = s * (1 + dsc)
                        # scale about the element centre so translation stays meaningful
                        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                        ntx = tx + dx + cx * (s - ns)
                        nty = ty + dy + cy * (s - ns)
                        cand.append((ns, ntx, nty))
            for c in cand:
                sc = score(c)
                if sc > best[0] + 1e-5:
                    best = (sc, c); improved = True
    return best


def T_from_boxes(polys, tgt_box, keep="avg"):
    x0, y0, x1, y1 = bbox(polys)
    X0, Y0, X1, Y1 = tgt_box
    s = ((X1 - X0) / (x1 - x0) + (Y1 - Y0) / (y1 - y0)) / 2
    tx = (X0 + X1) / 2 - s * (x0 + x1) / 2
    ty = (Y0 + Y1) / 2 - s * (y0 + y1) / 2
    return (s, tx, ty)


def to_cover(polys, T):
    s, tx, ty = T
    return [((p * s + [tx, ty]) - [OX, OY]) * K for p in polys]


geom = {"traced": {}, "rects": {}, "rings": [], "logo": None, "symbols": []}
report = []

# ---------------------------------------------------------------- 1. script text + corner brackets + side columns
S = 1 / 4.26
elements = {
    # name: (wallpaper source box, photo target box guess)
    "txt_top": ((2080, 238, 3022, 348), (175, 57, 391, 78)),
    "txt_bot": ((2055, 1558, 2992, 1665), (174, 470, 391, 491)),
    "br_tl": ((55, 195, 210, 425), (103, 51, 134, 100)),
    "br_tr": ((3160, 195, 3312, 425), (433, 50, 464, 99)),
    "br_bl": ((55, 1472, 205, 1700), (103, 450, 134, 500)),
    "br_br": ((3162, 1472, 3314, 1700), (435, 449, 465, 499)),
    "col_l_up": ((50, 432, 140, 885), None),
    "col_l_dn": ((50, 1012, 140, 1465), None),
    "col_r_up": ((3230, 432, 3320, 885), None),
    "col_r_dn": ((3230, 1012, 3320, 1465), None),
}
anchors = {  # for columns: map source bbox top/bottom to photo
    "col_l_up": ("top", 108.5, 103.5), "col_l_dn": ("bot", 443.5, 103.5),
    "col_r_up": ("top", 106.5, 452.5), "col_r_dn": ("bot", 441.5, 453.5),
}
for name, (src, tgt) in elements.items():
    polys = trace_box(WMASK, src)
    if tgt is not None:
        T0 = T_from_boxes(polys, tgt)
    else:
        x0, y0, x1, y1 = bbox(polys)
        mode, yv, xl = anchors[name]
        tx = xl - S * x0
        ty = (yv - S * y0) if mode == "top" else (yv - S * y1)
        T0 = (S, tx, ty)
    sc, T = fit(polys, T0)
    report.append((name, round(sc, 3), [round(v, 4) for v in T]))
    geom["traced"][name] = [c.round(2).tolist() for c in to_cover(polys, T)]

# ---------------------------------------------------------------- 2. horizontal bars (stripes + frame lines), subpixel edges
def edges_1d(profile, lo_idx):
    p = (profile - profile.min()) / (profile.max() - profile.min() + 1e-9)
    above = p > 0.5
    idx = np.where(above)[0]
    a, b = idx.min(), idx.max()
    # subpixel interpolation at both crossings
    def cross(i0, i1):
        v0, v1 = p[i0], p[i1]
        return i0 + (0.5 - v0) / (v1 - v0 + 1e-9) * (i1 - i0)
    top = cross(a - 1, a) if a > 0 else a
    bot = cross(b, b + 1) if b + 1 < len(p) else b
    return lo_idx + top + 0.5, lo_idx + bot + 0.5   # pixel-edge coordinates


def hbar(name, yr, xr, xr_ext=None):
    y0, y1 = yr
    x0, x1 = xr
    prof = PG[y0:y1, x0:x1].mean(1)
    top, bot = edges_1d(prof, y0)
    rows = PG[int(top):int(bot + 1), :]
    if xr_ext is not None:
        colprof = rows[:, xr_ext[0]:xr_ext[1]].mean(0)
        left, right = edges_1d(colprof, xr_ext[0])
    else:
        left, right = OX, 478.0
    geom["rects"][name] = [round((left - OX) * K, 2), round((top - OY) * K, 2),
                           round((right - left) * K, 2), round((bot - top) * K, 2)]
    report.append((name, "y %.2f-%.2f x %.2f-%.2f" % (top, bot, left, right)))


hbar("stripe_top_thick", (22, 36), (150, 420))
hbar("stripe_top_thin", (36, 44), (150, 420))
hbar("stripe_bot_thin", (505, 514), (150, 420))
hbar("stripe_bot_thick", (513, 527), (150, 420))
hbar("frame_top_a", (47, 57), (160, 170), (138, 430))
hbar("frame_top_b", (78, 88), (160, 170), (138, 430))
hbar("frame_bot_a", (460, 470), (160, 170), (138, 430))
hbar("frame_bot_b", (492, 502), (160, 170), (138, 430))

# ---------------------------------------------------------------- 3. medallion rings + tribe symbols
def ring_raster(_, T, shape, ss=4):
    r, tx, ty = T      # here "s" slot = radius, (tx,ty) = centre ; thickness global
    H, W = shape
    img = np.zeros((H * ss, W * ss), np.uint8)
    cv2.circle(img, (int(round(tx * ss)), int(round(ty * ss))), int(round(r * ss)), 1,
               max(1, int(round(RING_T * ss))), lineType=cv2.LINE_8)
    return cv2.resize(img.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)


hough = [(152, 224, 24), (418, 222, 24), (152, 322, 21), (348, 152, 23),
         (350, 390, 21), (418, 322, 24), (222, 154, 23), (220, 390, 20)]
best_t, best_rings = None, None
for RING_T in (1.6, 2.0, 2.4, 2.8, 3.2):
    rings, tot = [], 0
    for cx, cy, r in hough:
        dummy = [np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])]
        sc, T = fit(dummy, (22.0, cx + 0.5, cy + 0.5), pad=8, rend=ring_raster,
                    sr=(0.08, 0.01))
        rings.append(T); tot += sc
    if best_t is None or tot > best_t[0]:
        best_t, best_rings = (tot, RING_T), rings
RING_T = best_t[1]
report.append(("ring thickness", RING_T, "score", round(best_t[0] / 8, 3)))

# symbol masks from the tribe icons
icon_files = {
    "nyororon": "Nyororon_medal.PNG.webp", "isamashi": "Isamashi_medal.PNG.webp",
    "bukimi": "Bukimi_medal.PNG.webp", "fushigi": "Fushigi_medal.PNG.webp",
    "usurakage": "Usurakage_medal.PNG.webp", "goketsu": "Goketsu_medal.PNG.webp",
    "pokapoka": "Pokapoka_medal.PNG.webp", "pretty": "Pretty_medal.PNG.webp",
}
# which ring holds which tribe (by hough order)
ring_tribe = ["bukimi", "fushigi", "usurakage", "isamashi", "pretty", "goketsu", "nyororon", "pokapoka"]


def icon_symbol(fn):
    im = np.array(Image.open(ICONS + fn).convert("RGB")).astype(np.float32)
    H, W = im.shape[:2]
    sym = np.array([179, 183, 213], np.float32)
    d = np.sqrt(((im - sym) ** 2).sum(-1))
    m = (d < 40).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    # coloured disc radius: rim colour is (223,228,242)
    rim = np.sqrt(((im - np.array([223, 228, 242])) ** 2).sum(-1)) < 18
    rr = np.sqrt((xx - W / 2) ** 2 + (yy - H / 2) ** 2)
    disc_r = np.percentile(rr[~rim & (rr < W * 0.49)], 99.5)
    m[rr > disc_r * 0.98] = 0
    cs = trace_mask(m, up=1, eps=0.8, min_area=200)
    # normalise: centre at icon centre, unit = disc radius
    return [(c - [W / 2, H / 2]) / disc_r for c in cs]


# relative symbol scale vs ring radius: fit on the high-res wallpaper medallions
wp_rings = {"bukimi": (836, 787, 124), "nyororon": (1092, 530, 124), "pokapoka": (1095, 1396, 124),
            "usurakage": (834, 1178, 124), "isamashi": (2290, 538, 124), "fushigi": (2542, 798, 124),
            "goketsu": (2548, 1188, 124), "pretty": (2290, 1396, 124)}
PGW = None


def fit_on(target, polys, T0, iters=((2, .02), (1, .01), (.5, .004))):
    x0, y0, x1, y1 = bbox(polys)
    s0, tx0, ty0 = T0
    X0 = int(x0 * s0 + tx0 - 10); Y0 = int(y0 * s0 + ty0 - 10)
    X1 = int(x1 * s0 + tx0 + 10); Y1 = int(y1 * s0 + ty0 + 10)
    tgt = target[Y0:Y1, X0:X1]; tgt = tgt - tgt.mean()

    def score(T):
        r = raster(polys, (T[0], T[1] - X0, T[2] - Y0), tgt.shape, ss=2)
        r = r - r.mean()
        return (r * tgt).sum() / (np.sqrt((r * r).sum() * (tgt * tgt).sum()) + 1e-9)
    best = (score(T0), T0)
    for st, ss in iters:
        improved = True
        while improved:
            improved = False
            s, tx, ty = best[1]
            for dx in (-st, 0, st):
                for dy in (-st, 0, st):
                    for dsc in (-ss, 0, ss):
                        if dx == dy == dsc == 0: continue
                        c = (s * (1 + dsc), tx + dx, ty + dy)
                        sc = score(c)
                        if sc > best[0] + 1e-5:
                            best = (sc, c); improved = True
    return best


rel = {}
for tribe, fn in icon_files.items():
    polys = icon_symbol(fn)
    cx, cy, r = wp_rings[tribe]
    # refine wallpaper ring centre with a moment on the ring mask
    sub = WMASK[cy - 135:cy + 135, cx - 135:cx + 135]
    sc, T = fit_on(WMASK, polys, (r * 0.86, cx, cy))
    rel[tribe] = ((T[0]) / r, (T[1] - cx) / r, (T[2] - cy) / r, polys)
    report.append(("wp sym " + tribe, round(sc, 3), round(T[0] / r, 3),
                   round((T[1] - cx) / r, 3), round((T[2] - cy) / r, 3)))

for (r, cx, cy), tribe in zip(best_rings, ring_tribe):
    rs, ox, oy, polys = rel[tribe]
    # outer ring radius on the wallpaper was 124 = outer edge; cover fit r is ring centreline
    R_outer = r + RING_T / 2
    T = (rs * R_outer, cx + ox * R_outer, cy + oy * R_outer)
    sc2, T2 = fit_on(PG, polys, T, iters=((0.5, 0.01), (0.25, 0.004)))
    geom["rings"].append({"tribe": tribe, "cx": round((cx - OX) * K, 2), "cy": round((cy - OY) * K, 2),
                          "r": round(r * K, 2), "t": round(RING_T * K, 2)})
    geom["symbols"].append({"tribe": tribe, "paths": [c.round(2).tolist() for c in to_cover(polys, T2)]})
    report.append(("ring " + tribe, round(cx, 2), round(cy, 2), round(r, 2), "sym", round(sc2, 3)))

json.dump(geom, open(OUT + "/geom.json", "w"))
for r in report:
    print(*r)
