"""Trace the back-cover emblem from the scan, minus the central watch disc; store in geom.json (cover units)."""
import json, sys
import numpy as np, cv2
from PIL import Image

PROJ = "D:/Claude Work/Yokai Watch/"
S = sys.argv[1]
g = json.load(open(S + "/geom.json"))

im = np.array(Image.open(PROJ + "basck side but remove the inner circle.jpg").convert("RGB")).astype(np.float32)
R, G = im[..., 0], im[..., 1]
# soft gold-ness (0 = maroon cloth, 1 = foil) so the contour lands on the true edge
ratio = G / np.maximum(R, 1)
m = np.clip((ratio - 0.45) / (0.70 - 0.45), 0, 1) * (G > 70)

CX, CY, RO = 358.66, 500.24, 218.83     # emblem circle in the scan (least-squares fit)
CUT = 101.5                              # everything inside this radius is the watch disc -> removed

H, W = m.shape
yy, xx = np.mgrid[0:H, 0:W]
rr = np.hypot(xx + .5 - CX, yy + .5 - CY)
m[rr > RO] = 0
m[(rr > RO - 3.5) & (rr <= RO)] = 1      # clean outer rim
m[rr < CUT] = 0

up = 4
sm = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.8)
big = cv2.resize(sm, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
b = (big > 0.5).astype(np.uint8)
cs, hier = cv2.findContours(b, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)


def smooth(d, sigma):
    k = int(3 * sigma) | 1
    x = np.arange(-k, k + 1); w = np.exp(-x ** 2 / (2 * sigma ** 2)); w /= w.sum()
    e = np.vstack([d[-k:], d, d[:k]])
    return np.stack([np.convolve(e[:, i], w, mode="valid") for i in range(2)], 1)


# placement on the back board: centred on the board, vertically centred between the stripes
rects = g["rects"]
top = rects["stripe_top_thick"][1]
bot = rects["stripe_bot_thick"][1] + rects["stripe_bot_thick"][3]
BOARD_W = 1608 - 52
scale = ((BOARD_W / 712) + ((bot - top) / (971.5 - 31.5))) / 2
ox, oy = BOARD_W / 2, (top + bot) / 2

polys = []
for c in cs:
    if abs(cv2.contourArea(c)) < 3 * up * up:        # specks of cloth texture
        continue
    d = c.reshape(-1, 2).astype(np.float64)
    if len(d) > 12:
        d = smooth(d, 0.8 * up)
    a = cv2.approxPolyDP(d.astype(np.float32).reshape(-1, 1, 2), 0.9, True).reshape(-1, 2).astype(np.float64)
    if len(a) < 3:
        continue
    p = (a + 0.5) / up - 0.5                          # scan px
    polys.append(((p - [CX, CY]) * scale + [ox, oy]).round(2).tolist())

# the outer rim as an exact circle instead of a traced polygon
outer = max(range(len(polys)), key=lambda i: abs(cv2.contourArea(np.array(polys[i], np.float32))))
polys.pop(outer)
g["emblem"] = {"cx": round(ox, 2), "cy": round(oy, 2), "r": round(RO * scale, 2), "holes": polys}
json.dump(g, open(S + "/geom.json", "w"))
print("emblem: %d contours, r=%.1f at (%.1f, %.1f), scale %.3f" % (len(polys), RO * scale, ox, oy, scale))
