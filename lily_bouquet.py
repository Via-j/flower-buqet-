"""
Noktalardan oluşan animasyonlu zambak buketi
G
Çalıştırma için : python lily_bouquet.py            (pencerede oynatır)
          python lily_bouquet.py --save     (lily_bouquet.gif olarak kaydeder)
"""
import sys
import numpy as np
import matplotlib
if "--save" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

rng = np.random.default_rng(7)

# ---------------- Ayarlar ----------------
FPS = 30
TOTAL_FRAMES = 240            # ~8 saniye
BG = "#050505"
PALETTE = {                   # (petal rengi, merkez rengi)
    "red":    ("#e0262b", "#ffd36b"),
    "pink":   ("#e24fb8", "#ffe28a"),
    "yellow": ("#f2c230", "#c9701a"),
    "cream":  ("#f1c9a5", "#d98a3a"),
    "dark":   ("#8a1020", "#e8a33a"),
}
# (renk, x, tepe yüksekliği, boy, dönme açısı, açılma başlangıcı 0-1)
FLOWERS = [
    ("red",     0.05, 1.55, 0.50, 0.2, 0.45),
    ("pink",   -0.45, 1.30, 0.46, 1.0, 0.50),
    ("cream",   0.05, 1.05, 0.48, 0.6, 0.55),
    ("yellow", -0.80, 1.00, 0.36, 0.3, 0.52),
    ("cream",   0.55, 1.25, 0.34, 0.9, 0.58),
    ("dark",    0.80, 0.80, 0.28, 0.5, 0.62),
    ("pink",    0.45, 1.60, 0.26, 0.1, 0.60),
    ("yellow", -0.15, 1.75, 0.25, 0.7, 0.64),
]

def hex2rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i+2], 16) for i in (0, 2, 4)]) / 255.0

def bezier(p0, p1, p2, n):
    t = np.linspace(0, 1, n)[:, None]
    return (1-t)**2 * p0 + 2*(1-t)*t * p1 + t**2 * p2

# ---------------- Saplar ve yapraklar ----------------
stems = []   # her sap: noktalar (N,2) ve 0-1 arası büyüme sırası
for (_, x, top, *_rest) in FLOWERS:
    base = np.array([rng.uniform(-0.15, 0.15), 0.0])
    tip = np.array([x, top])
    ctrl = (base + tip) / 2 + np.array([rng.uniform(-.15, .15), -0.1])
    curve = bezier(base, ctrl, tip, 160)
    stems.append(curve)

def make_leaf(base, direction, length, width, n=90):
    t = rng.random(n)
    s = rng.random(n) * 2 - 1
    w = width * np.sin(np.pi * t) * s
    d = direction / np.linalg.norm(direction)
    perp = np.array([-d[1], d[0]])
    bend = 0.12 * length * t**2
    pts = base + np.outer(t * length, d) + np.outer(w, perp) + np.outer(bend, [0, -1])
    return pts, t

leaves = []
for i in range(34):
    bx = rng.uniform(-0.25, 0.25)
    ang = rng.uniform(np.pi*0.25, np.pi*0.75)
    ang = ang if rng.random() > .5 else np.pi - ang
    ang += rng.uniform(-.25, .25)
    L = rng.uniform(0.35, 0.8)
    pts, t = make_leaf(np.array([bx, rng.uniform(0, 0.25)]),
                       np.array([np.cos(ang), np.sin(ang)]), L, 0.05)
    leaves.append((pts, t))

# ---------------- Çiçekler ----------------
def make_petals(n_petals=6, pts_per_petal=260):
    """Bir zambağın yaprakları: (u: uzunluk 0-1, v: genişlik -1..1, petal id)"""
    u = rng.random((n_petals, pts_per_petal)) ** 0.9
    v = rng.uniform(-1, 1, (n_petals, pts_per_petal))
    return u, v

flower_data = []
for (col, x, top, size, rot, start) in FLOWERS:
    u, v = make_petals()
    pc, cc = PALETTE[col]
    flower_data.append(dict(col=hex2rgb(pc), cen=hex2rgb(cc), u=u, v=v,
                            x=x, top=top, size=size, rot=rot, start=start,
                            phase=rng.uniform(0, np.pi*2)))

def flower_points(f, bloom, tilt_t):
    """bloom: 0 (tomurcuk) -> 1 (tam açık)"""
    n_p = f["u"].shape[0]
    pts, cols = [], []
    for p in range(n_p):
        a = f["rot"] + p * (2*np.pi / n_p) + (0.25 if p % 2 else 0)
        u, v = f["u"][p], f["v"][p]
        # yaprak genişliği: ortada geniş, uçta sivri
        width = 0.55 * np.sin(np.pi * u ** 0.75) * (1 - 0.35 * u)
        open_ang = bloom * 1.25                      # dışa doğru eğilme
        # ışınsal uzunluk ve yükseklik (kapalıyken yukarı, açıkken yana)
        r = f["size"] * 1.5 * u * (np.sin(open_ang) + 0.18)
        h = f["size"] * 1.5 * u * np.cos(open_ang) * 1.1 - bloom * f["size"] * 0.35 * u**2
        side = v * width * f["size"] * (0.35 + 0.65 * bloom)
        cx = r * np.cos(a) - side * np.sin(a)
        cy_depth = r * np.sin(a) + side * np.cos(a)
        # basit perspektif: derinlik y'ye biraz yansır
        X = f["x"] + cx
        Y = f["top"] + h + cy_depth * 0.35 * tilt_t
        pts.append(np.c_[X, Y])
        # renk: uca doğru koyulaşan, orta damar açık
        base = f["col"]
        shade = 0.55 + 0.45 * (1 - u)[:, None]
        vein = (np.abs(v) < 0.08)[:, None] * 0.35
        c = np.clip(base * shade + vein, 0, 1)
        # boğaza yakın kısım merkez rengine kayar
        k = np.clip(1 - u * 4, 0, 1)[:, None]
        c = c * (1 - k) + f["cen"] * k
        # benekler (zambak lekeleri)
        spots = ((np.abs(v) > 0.2) & (u > 0.15) & (u < 0.5) & (rng.random(u.shape) > .97))[:, None]
        c = np.where(spots, c * 0.4, c)
        cols.append(c)
    # organlar (stamen)
    m = 14
    t = np.linspace(0.2, 1, m)
    for k in range(5):
        aa = f["rot"] + k * 1.26
        sx = f["x"] + np.cos(aa) * f["size"] * 0.5 * bloom * t
        sy = f["top"] + f["size"] * 0.55 * t * (1 - bloom * 0.3)
        pts.append(np.c_[sx, sy]); cols.append(np.tile(f["cen"], (m, 1)))
    return np.vstack(pts), np.vstack(cols)

# ---------------- Yıldız tozu ----------------
stars = np.c_[rng.uniform(-1.6, 1.6, 140), rng.uniform(-0.1, 2.3, 140)]
star_ph = rng.uniform(0, 2*np.pi, 140)

# ---------------- Çizim ----------------
fig, ax = plt.subplots(figsize=(5.2, 9.2), dpi=100)
fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
ax.set_xlim(-1.5, 1.5); ax.set_ylim(-0.15, 2.45)
ax.axis("off"); fig.subplots_adjust(0, 0, 1, 1)

sc_stars  = ax.scatter([], [], s=1.2)
sc_stems  = ax.scatter([], [], s=3.0)
sc_leaves = ax.scatter([], [], s=2.4)
sc_flower = ax.scatter([], [], s=2.6)


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)

GREEN = hex2rgb("#4fae3a")
DGREEN = hex2rgb("#2d7a2a")

def update(frame):
    T = frame / TOTAL_FRAMES      # 0..1
    # yıldızlar
    tw = 0.4 + 0.6 * np.abs(np.sin(star_ph + frame * 0.08))
    sc_stars.set_offsets(stars)
    sc_stars.set_color(np.c_[tw, tw, tw, tw * 0.8])

    # saplar büyür
    g = ease(T / 0.35)
    pts, cols = [], []
    for s in stems:
        k = max(2, int(len(s) * g))
        seg = s[:k] + rng.normal(0, 0.004, (k, 2))
        pts.append(seg)
        cols.append(np.tile(GREEN, (k, 1)))
    sc_stems.set_offsets(np.vstack(pts))
    sc_stems.set_color(np.vstack(cols))

    # yapraklar
    lp, lc = [], []
    for pts_l, t in leaves:
        m = t < ease((T - 0.05) / 0.4)
        sway = np.sin(frame * 0.05) * 0.01 * t[m][:, None]
        lp.append(pts_l[m] + sway)
        lc.append(np.tile(DGREEN, (m.sum(), 1)) * (0.8 + 0.4 * t[m][:, None]))
    sc_leaves.set_offsets(np.vstack(lp))
    sc_leaves.set_color(np.clip(np.vstack(lc), 0, 1))

    # çiçekler
    fp, fc = [], []
    for f in flower_data:
        bud = ease((T - 0.25) / 0.2)                 # tomurcuk belirir
        bloom = ease((T - f["start"]) / 0.35)        # açılma
        if bud <= 0:
            continue
        sway = np.sin(frame * 0.04 + f["phase"]) * 0.008
        p, c = flower_points(f, bloom, 0.6 + 0.4 * bloom)
        # tomurcuk küçük başlar
        scale = 0.25 + 0.75 * bud
        p = np.c_[f["x"] + (p[:, 0] - f["x"]) * scale + sway,
                  f["top"] + (p[:, 1] - f["top"]) * scale]
        fp.append(p); fc.append(c)
    if fp:
        sc_flower.set_offsets(np.vstack(fp))
        sc_flower.set_color(np.clip(np.vstack(fc), 0, 1))
    # sona doğru yavaşça kararma
    fade = 1 - ease((T - 0.92) / 0.08)
    for s in (sc_stems, sc_leaves, sc_flower):
        s.set_alpha(max(fade, 0.0))
    return sc_stars, sc_stems, sc_leaves, sc_flower, title

anim = FuncAnimation(fig, update, frames=TOTAL_FRAMES, interval=1000/FPS, blit=False)

if "--save" in sys.argv:
    anim.save("lily_bouquet.gif", writer=PillowWriter(fps=FPS))
    print("Kaydedildi: lily_bouquet.gif")
elif "--frame" in sys.argv:
    update(int(sys.argv[sys.argv.index("--frame") + 1]))
    fig.savefig("frame.png", facecolor=BG)
else:
    plt.show()
