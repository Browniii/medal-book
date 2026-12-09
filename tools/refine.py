"""Second pass: per-part logo refinement + choose icon- vs wallpaper-traced tribe symbols by photo fit."""
import json, sys
import numpy as np, cv2
from PIL import Image

PROJ = "D:/Claude Work/Yokai Watch/"
S = sys.argv[1]
OX, OY, K = 76.0, 12.0, 4.0
g = json.load(open(S + "/geom.json"))

wp = np.array(Image.open(PROJ + "wallpaper ver.jpg").convert("RGB")).astype(np.float32)
WMASK = ((wp[..., 1] > 0.5 * wp[..., 0]) & (wp[..., 0] > 90)).astype(np.float32)
ph = np.array(Image.open(PROJ + "1000086017_2.jpg").convert("RGB")).astype(np.float32)
PG = np.clip((ph[..., 1] - 75) / 80, 0, 1)

c2p = lambda P: np.asarray(P, float) / K + [OX, OY]          # cover units -> photo px
p2c = lambda P: (np.asarray(P, float) - [OX, OY]) * K


def raster_fill(polys, shape, ss=4):
    img = np.zeros((shape[0] * ss, shape[1] * ss), np.uint8)
    for p in polys:
        layer = np.zeros_like(img)
        cv2.fillPoly(layer, [np.round(p * ss).astype(np.int32)], 1)
        img ^= layer
    return cv2.resize(img.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_AREA)


def raster_stroke(polys, w, shape, closed=True, ss=4):
    img = np.zeros((shape[0] * ss, shape[1] * ss), np.uint8)
    for p in polys:
        cv2.polylines(img, [np.round(p * ss).astype(np.int32)], closed, 1, max(1, int(round(w * ss))))
    return cv2.resize(img.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_AREA)


def ncc(r, t):
    r = r - r.mean(); t = t - t.mean()
    return (r * t).sum() / (np.sqrt((r * r).sum() * (t * t).sum()) + 1e-9)


def search(score, x0, steps):
    """generic coordinate pattern search; x0 list, steps list of per-dim step lists (coarse->fine)."""
    x = list(x0); best = score(x)
    for st in steps:
        improved = True
        while improved:
            improved = False
            for i, s in enumerate(st):
                if s == 0: continue
                for sg in (-1, 1):
                    y = list(x); y[i] += sg * s
                    v = score(y)
                    if v > best + 1e-6:
                        best, x, improved = v, y, True
    return best, x


# ------------------------------------------------------------------ logo: refine each loop & circle
L = g["logo"]
w0 = L["loop_w"] / K
win = (185, 170, 392, 372)
X0, Y0, X1, Y1 = win
T = PG[Y0:Y1, X0:X1]
loops = [c2p(p) - [X0, Y0] for p in L["loops"]]
circs = [(c2p([cx, cy]) - [X0, Y0], r / K) for cx, cy, r in L["circles"]]
cw = L["circle_w"] / K


def render_logo(loops, circs, w, cw):
    img = raster_stroke(loops, w, T.shape)
    ss = 4
    big = np.zeros((T.shape[0] * ss, T.shape[1] * ss), np.uint8)
    for (c, r) in circs:
        cv2.circle(big, tuple(np.round(c * ss).astype(int)), int(round(r * ss)), 1, max(1, int(round(cw * ss))))
    img = np.maximum(img, cv2.resize(big.astype(np.float32), (T.shape[1], T.shape[0]), interpolation=cv2.INTER_AREA))
    return img


base = ncc(render_logo(loops, circs, w0, cw), T)
print("logo before", round(base, 4))
for it in range(2):
    # each loop: translate + scale about its centre
    for i in range(len(loops)):
        P = loops[i]; c = P.mean(0)
        def sc(x, i=i, P=P, c=c):
            Q = (P - c) * (1 + x[2]) + c + [x[0], x[1]]
            ls = loops[:i] + [Q] + loops[i + 1:]
            return ncc(render_logo(ls, circs, w0, cw), T)
        v, x = search(sc, [0, 0, 0], [[0.5, 0.5, 0.01], [0.25, 0.25, 0.004], [0.125, 0.125, 0.002]])
        loops[i] = (P - c) * (1 + x[2]) + c + [x[0], x[1]]
    for i in range(len(circs)):
        cc, r = circs[i]
        def sc(x, i=i, cc=cc, r=r):
            cs = circs[:i] + [(cc + [x[0], x[1]], r + x[2])] + circs[i + 1:]
            return ncc(render_logo(loops, cs, w0, cw), T)
        v, x = search(sc, [0, 0, 0], [[0.5, 0.5, 0.5], [0.25, 0.25, 0.25], [0.125, 0.125, 0.125]])
        circs[i] = (cc + [x[0], x[1]], r + x[2])
    def sc(x):
        return ncc(render_logo(loops, circs, x[0], x[1]), T)
    v, (w0, cw) = search(sc, [w0, cw], [[0.1, 0.1], [0.05, 0.05]])
    print("logo pass", it, round(v, 4), "w", round(w0, 3), round(cw, 3))

L["loops"] = [p2c(p + [X0, Y0]).round(2).tolist() for p in loops]
L["circles"] = [[*p2c(c + [X0, Y0]).round(2).tolist(), round(r * K, 2)] for c, r in circs]
L["loop_w"] = round(w0 * K, 3); L["circle_w"] = round(cw * K, 3)


# ------------------------------------------------------------------ tribe symbols
def smooth_contour(c, sigma):
    """periodic gaussian smoothing of a dense closed contour (Nx2)."""
    n = len(c)
    if n < 8 or sigma <= 0:
        return c
    k = int(3 * sigma) | 1
    xs = np.arange(-k, k + 1)
    w = np.exp(-xs ** 2 / (2 * sigma ** 2)); w /= w.sum()
    ext = np.vstack([c[-k:], c, c[:k]])
    out = np.stack([np.convolve(ext[:, i], w, mode="valid") for i in range(2)], 1)
    return out


def trace_mask(mask, up=4, eps=0.9, min_area=30, blur=0.7, smooth=0):
    m = cv2.GaussianBlur(mask, (0, 0), blur)
    big = cv2.resize(m, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    b = (big > 0.5).astype(np.uint8)
    cs, hier = cv2.findContours(b, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        if abs(cv2.contourArea(c)) < min_area * up * up: continue
        d = smooth_contour(c.reshape(-1, 2).astype(np.float64), smooth * up)
        a = cv2.approxPolyDP(d.astype(np.float32).reshape(-1, 1, 2), eps, True).reshape(-1, 2).astype(np.float64)
        out.append((a + 0.5) / up - 0.5)
    return out


def circle_poly(cx, cy, r, n=96):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1)


wp_rings = {"bukimi": (836, 787), "nyororon": (1092, 530), "pokapoka": (1095, 1396),
            "usurakage": (834, 1178), "isamashi": (2290, 538), "fushigi": (2542, 798),
            "goketsu": (2548, 1188), "pretty": (2290, 1396)}


def wp_symbol(tribe):
    cx, cy = wp_rings[tribe]
    R = 160
    sub = WMASK[cy - R:cy + R, cx - R:cx + R].copy()
    # exact ring centre from the ring itself: fit circle to the outermost contour
    cs, _ = cv2.findContours((sub > .5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    big = max(cs, key=cv2.contourArea)
    (ex, ey), er = cv2.minEnclosingCircle(big)
    yy, xx = np.mgrid[0:2 * R, 0:2 * R]
    rr = np.hypot(xx - ex, yy - ey)
    # inner edge of the ring: first radius (from outside in) where the annulus mask drops
    prof = [sub[(rr > r0 - .5) & (rr < r0 + .5)].mean() for r0 in np.arange(er, er - 40, -0.5)]
    prof = np.array(prof)
    k0 = np.argmax(prof > 0.5)                     # enter the ring band
    k = k0 + np.argmax(prof[k0:] < 0.5)            # leave it on the inside
    r_in = er - 0.5 * k
    m = sub * (rr < r_in - 2)
    if tribe == "goketsu":
        # fist = five crisp rectangles
        n, lab, st, _ = cv2.connectedComponentsWithStats((m > .5).astype(np.uint8), 8)
        polys = []
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < 150: continue
            ys, xs = np.where(lab == i)
            # robust edges: 3rd/97th percentile of the component's pixels
            x0, x1 = np.percentile(xs, [1.5, 98.5]); y0, y1 = np.percentile(ys, [1.5, 98.5])
            polys.append(np.array([[x0, y0], [x1 + 1, y0], [x1 + 1, y1 + 1], [x0, y1 + 1]], float))
    elif tribe == "isamashi":
        # crescent (smoothed) + a true circle for the ball
        n, lab, st, _ = cv2.connectedComponentsWithStats((m > .5).astype(np.uint8), 8)
        ball = None
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < 150: continue
            fill = a / (np.pi * (w / 2) * (h / 2))
            if abs(w - h) < 0.15 * max(w, h) and fill > 0.85:
                ball = (x + w / 2, y + h / 2, (w + h) / 4)
                m[lab == i] = 0
        if ball is None:
            # ball merged: locate via distance transform in lower half
            dt = cv2.distanceTransform((m > .5).astype(np.uint8), cv2.DIST_L2, 5)
            dt[: int(ey + 0.25 * er)] = 0
            yb, xb = np.unravel_index(np.argmax(dt), dt.shape)
            ball = (xb + .5, yb + .5, dt[yb, xb])
            cv2.circle(m, (int(xb), int(yb)), int(dt[yb, xb] + 4), 0, -1)
        polys = trace_mask(m, min_area=20, blur=1.0, smooth=1.6, eps=1.2)
        polys.append(circle_poly(*ball))
    else:
        polys = trace_mask(m, min_area=20, blur=1.0, smooth=1.6, eps=1.2)
    # normalise to ring outer radius, centred
    return [(p - [ex, ey]) / er for p in polys], er, r_in


rings = g["rings"]
for idx, (rg, sym) in enumerate(zip(rings, g["symbols"])):
    tribe = rg["tribe"]
    cxp, cyp = c2p([rg["cx"], rg["cy"]]); rp = rg["r"] / K; tp = rg["t"] / K
    Rout = rp + tp / 2
    win = (int(cxp - Rout - 4), int(cyp - Rout - 4), int(cxp + Rout + 5), int(cyp + Rout + 5))
    X0, Y0, X1, Y1 = win
    Tt = PG[Y0:Y1, X0:X1].copy()
    # mask out the ring itself so only the symbol is compared
    yy, xx = np.mgrid[Y0:Y1, X0:X1]
    inner = np.hypot(xx + .5 - cxp, yy + .5 - cyp) < rp - tp / 2 - 0.6
    Tt = Tt * inner

    def score_polys(P):
        def sc(x):
            Q = [(p * x[2]) + [x[0] - X0, x[1] - Y0] for p in P]
            return ncc(raster_fill(Q, Tt.shape) * inner, Tt)
        return sc

    # candidate A: icon (current)
    icon = [c2p(p) for p in sym["paths"]]
    cA = np.vstack(icon).mean(0)
    PA = [p - cA for p in icon]
    vA, xA = search(score_polys(PA), [cA[0], cA[1], 1.0],
                    [[.5, .5, .02], [.25, .25, .01], [.125, .125, .004]])
    # candidate B: wallpaper trace
    PBn, er, r_in = wp_symbol(tribe)
    PB = [p * Rout for p in PBn]
    vB, xB = search(score_polys(PB), [cxp, cyp, 1.0],
                    [[.5, .5, .02], [.25, .25, .01], [.125, .125, .004]])
    use = "icon" if vA >= vB else "wallpaper"
    P, x = (PA, xA) if use == "icon" else (PB, xB)
    sym["paths"] = [p2c(p * x[2] + [x[0], x[1]]).round(2).tolist() for p in P]
    sym["source"] = use
    print("%-10s icon %.3f  wallpaper %.3f  -> %s" % (tribe, vA, vB, use))

json.dump(g, open(S + "/geom.json", "w"))
