"""Flatten the spine photos onto the cover grid (spine units: x 0..WS, y 0..2124, same y as the covers).

  _4  (straight-on, whole spine)  -> layout reference R4, via spine edges + stripe rows
  _6  (close, whole title)        -> homography from its 4 studs onto R4's studs
  _5  (closest, 辞典 + script)    -> similarity from its 2 studs, refined later by fitting
"""
import json, sys
import numpy as np, cv2
from PIL import Image

SIDE = "D:/Claude Work/Yokai Watch/Side Images/"
S = sys.argv[1]
WS, H = 480, 2124
geom = json.load(open(S + "/geom.json"))
ST = geom["rects"]
Y_TOP = ST["stripe_top_thick"][1]
Y_BOT = ST["stripe_bot_thick"][1] + ST["stripe_bot_thick"][3]
UP = 2                                    # rectified images at 2 px per unit


def load(f):
    return np.array(Image.open(SIDE + f).convert("RGB")).astype(np.float32)


def studs(im, min_area, box=None, rr=(0, 1e9)):
    dark = (im.max(-1) < 72).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    if box:
        x0, y0, x1, y1 = box
        m = np.zeros_like(dark); m[y0:y1, x0:x1] = 1; dark *= m
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a > min_area and 0.7 < w / h < 1.4:
            cs, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            (cx, cy), r = cv2.minEnclosingCircle(max(cs, key=cv2.contourArea))
            if rr[0] <= r <= rr[1]:
                out.append((cx, cy, r))
    # order: top-left, top-right, bottom-left, bottom-right
    out.sort(key=lambda s: s[1])
    top, bot = sorted(out[:2]), sorted(out[2:])
    return top + bot


# ---------------- _4 : edges + stripe rows
im4 = load("m18005289329_4.jpg")
R, G = im4[..., 0], im4[..., 1]
sp = ((R > 90) & (G < 115) & (R - G > 55)).astype(np.uint8)
sp = cv2.morphologyEx(sp, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
Lp, Rp = [], []
for y in range(60, 990, 5):
    xs = np.where(sp[y, 350:720])[0] + 350
    if len(xs) > 150:
        Lp.append((y, xs.min())); Rp.append((y, xs.max() + 1))
Lp, Rp = np.array(Lp, float), np.array(Rp, float)
pl = np.polyfit(Lp[:, 0], Lp[:, 1], 1); pr = np.polyfit(Rp[:, 0], Rp[:, 1], 1)
y0, y1 = 30.0, 1027.0                       # top edge of top thick stripe / bottom edge of bottom thick stripe
src = np.float32([[np.polyval(pl, y0), y0], [np.polyval(pr, y0), y0],
                  [np.polyval(pr, y1), y1], [np.polyval(pl, y1), y1]])
dst = np.float32([[0, Y_TOP], [WS, Y_TOP], [WS, Y_BOT], [0, Y_BOT]])
H4 = cv2.getPerspectiveTransform(src, dst)
A = np.diag([UP, UP, 1.0]).astype(np.float64)
R4 = cv2.warpPerspective(im4, A @ H4, (WS * UP, H * UP), flags=cv2.INTER_CUBIC)
cv2.imwrite(S + "/R4.png", cv2.cvtColor(np.clip(R4, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))

s4 = studs(im4, 800, (400, 200, 700, 1000))
c4 = cv2.perspectiveTransform(np.float32([[s[:2]] for s in s4]), H4).reshape(-1, 2)
print("studs in spine units:", np.round(c4, 1).tolist())

# ---------------- _6 : homography from its 4 studs
im6 = load("m91305813191_6.jpg")
s6 = studs(im6, 2000, rr=(35, 48))
H6 = cv2.getPerspectiveTransform(np.float32([s[:2] for s in s6]), np.float32(c4))
R6 = cv2.warpPerspective(im6, A @ H6, (WS * UP, H * UP), flags=cv2.INTER_CUBIC)
cv2.imwrite(S + "/R6.png", cv2.cvtColor(np.clip(R6, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))

# ---------------- _5 : similarity from the 2 bottom studs
im5 = load("m18005289329_5.jpg")
s5 = studs(im5, 4000, rr=(55, 75))
p = np.float32([s[:2] for s in s5[:2]]) if len(s5) >= 2 else None
p = np.float32(sorted([tuple(q) for q in p]))
q = np.float32(c4[2:4])
M5, _ = cv2.estimateAffinePartial2D(p, q)
R5 = cv2.warpAffine(im5, (A[:2, :2] @ M5), (WS * UP, H * UP), flags=cv2.INTER_CUBIC)
cv2.imwrite(S + "/R5.png", cv2.cvtColor(np.clip(R5, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))

# stud radius in units: from the straight-on photo, mean of horizontal/vertical extents after warping
rads = []
for (cx, cy, r) in s4:
    ring = np.float32([[[cx + r * np.cos(t), cy + r * np.sin(t)]] for t in np.linspace(0, 2 * np.pi, 64)])
    w = cv2.perspectiveTransform(ring, H4).reshape(-1, 2)
    rads.append(((w[:, 0].max() - w[:, 0].min()) + (w[:, 1].max() - w[:, 1].min())) / 4)
json.dump({"WS": WS, "studs": np.round(c4, 2).tolist(), "stud_r": float(np.median(rads))},
          open(S + "/spine_ref.json", "w"))
print("stud radius %.1f units" % np.median(rads))
