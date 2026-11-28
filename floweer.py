"""
Noktalardan oluşan 3D zambak buketi (hızlı sürüm)

Kurulum :  pip install numpy pygame pillow
Çalıştır:  python lily_bouquet_v2.py            -> pencerede oynatır (ESC ile çık)
           python lily_bouquet_v2.py --save     -> lily_bouquet.gif kaydeder
           python lily_bouquet_v2.py --frame 250 -> tek kareyi frame.png yapar
"""
import sys
import time
import numpy as np

# ------------------------------------------------------------------ AYARLAR
W, H = 432, 720           # çözünürlük (büyütürsen yavaşlar)
S = 225.0                 # 1 dünya birimi kaç piksel
BOTTOM = 62               # alttan boşluk (piksel)
FPS = 30
TOTAL = 360               # animasyon uzunluğu (kare) -> 12 saniye
SCANLINES = True          # videodaki yatay çizgi dokusu
BG = (5, 5, 7)
LIGHT = np.array([-0.35, 0.55, 0.75])
LIGHT = LIGHT / np.linalg.norm(LIGHT)

rng = np.random.default_rng(11)

# Renkler: (boğaz, gövde, kenar)
COLORS = {
    "red":    ("#e8b845", "#e0242e", "#9e101c"),
    "pink":   ("#f6e6a0", "#d450c0", "#9c2c93"),
    "yellow": ("#e6f0a0", "#f2c63c", "#d49a1c"),
    "cream":  ("#e8d27a", "#f6d3ae", "#dd9a66"),
    "dark":   ("#d9a040", "#8f1224", "#560a15"),
    "plum":   ("#e6c26a", "#a8408f", "#6c2a72"),
    "beige":  ("#d8c070", "#efe3d3", "#c9a690"),
}

# renk, (x, y, z), boyut, eğim (x, y), dönüş, açılma başlangıcı (0-1)
FLOWERS = [
    ("beige",  (-0.36, 2.02, -0.15), 0.44, (-0.5, 0.4), 0.3, 0.30),
    ("yellow", ( 0.34, 2.14, -0.20), 0.40, ( 0.4, 0.5), 1.1, 0.27),
    ("red",    ( 0.02, 1.92,  0.05), 0.60, ( 0.0, 0.25), 0.2, 0.36),
    ("plum",   ( 0.46, 1.72, -0.05), 0.46, ( 0.7, 0.2), 0.8, 0.33),
    ("pink",   (-0.36, 1.54,  0.15), 0.58, (-0.6, 0.15), 0.5, 0.42),
    ("yellow", (-0.54, 1.26, -0.05), 0.42, (-0.8, 0.0), 0.9, 0.39),
    ("cream",  ( 0.24, 1.52,  0.35), 0.56, ( 0.35, 0.05), 0.1, 0.46),
    ("cream",  (-0.02, 1.24,  0.50), 0.60, (-0.05, -0.05), 0.4, 0.52),
    ("dark",   ( 0.52, 1.10,  0.10), 0.40, ( 0.8, -0.15), 0.6, 0.48),
]


# ------------------------------------------------------------------ YARDIMCI
def hexrgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def basis(axis, roll=0.0):
    """Yerel z eksenini 'axis' yönüne çeviren 3x3 dönüş matrisi."""
    z = np.asarray(axis, float)
    z = z / np.linalg.norm(z)
    ref = np.array([0, 1, 0.]) if abs(z[1]) < 0.95 else np.array([1, 0, 0.])
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c, s = np.cos(roll), np.sin(roll)
    return np.stack([c * x + s * y, -s * x + c * y, z], axis=1)


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def surface(NU, NV, L, phi, width, cup=0.0, fold=0.0, ruffle=0.0, seed=None):
    """
    Birden çok eğri yaprak/petal yüzeyini TEK SEFERDE hesaplar (float32).
    Yerel eksen z, yüzey +x yönünde açılır.
      L (B,)  phi (B,NU)  width (B,NU)  seed (B,)
    Döner: noktalar (B,NU,NV,3), normaller (B,NU,NV,3)
    """
    f32 = np.float32
    B = phi.shape[0]
    if seed is None:
        seed = np.zeros(B)
    L, phi, width, seed = (np.asarray(a, f32) for a in (L, phi, width, seed))
    u = np.linspace(0, 1, NU, dtype=f32)
    du = (L / f32(NU - 1))[:, None]
    cphi, sphi = np.cos(phi), np.sin(phi)
    r = np.cumsum(sphi * du, axis=1)
    h = np.cumsum(cphi * du, axis=1)
    v = np.linspace(-1, 1, NV, dtype=f32)
    s = width[:, :, None] * v[None, None, :]
    k = f32(cup) * s * s + f32(fold) * np.abs(s)
    k += f32(ruffle) * L[:, None, None] * np.sin(9 * u[None, :, None] + seed[:, None, None]) * (v * v)[None, None, :]
    P = np.empty((B, NU, NV, 3), f32)
    P[..., 0] = r[:, :, None] - cphi[:, :, None] * k
    P[..., 1] = s
    P[..., 2] = h[:, :, None] + sphi[:, :, None] * k
    q = 2 * f32(cup) * s + f32(fold) * np.sign(s)      # kenara doğru eğim
    inv = 1.0 / np.sqrt(1.0 + q * q)
    N = np.empty_like(P)
    N[..., 0] = -cphi[:, :, None] * inv
    N[..., 1] = -q * inv
    N[..., 2] = sphi[:, :, None] * inv
    return P, N


# ------------------------------------------------------------------ ÇİZİM
img = np.empty(H * W, np.uint32)          # her piksel = 1 sayı (R, G, B, 255)
BG32 = np.uint32(BG[0] | BG[1] << 8 | BG[2] << 16 | 0xFF000000)
OFFS = np.array([0, 1, W, W + 1], np.int32)
OFFS3 = np.array([0, 1, 2, W, W + 1, W + 2, 2 * W, 2 * W + 1, 2 * W + 2], np.int32)


def pack(rgb):
    """(N,3) uint8 -> (N,) uint32"""
    out = np.empty((len(rgb), 4), np.uint8)
    out[:, :3] = rgb
    out[:, 3] = 255
    return out.view(np.uint32)[:, 0]


def draw(P, C32, big=False):
    """P: (N,3) float32 dünya noktaları, C32: (N,) uint32 renk. Uzaktan yakına çizer."""
    z = P[:, 2]
    f = 1.0 / (1.0 - 0.10 * z)
    sx = (P[:, 0] * (S * f) + W / 2).astype(np.int32)
    sy = (H - BOTTOM - P[:, 1] * (S * f)).astype(np.int32)
    ok = (sx >= 0) & (sx < W - 3) & (sy >= 0) & (sy < H - 3)
    sx, sy, C32, z = sx[ok], sy[ok], C32[ok], z[ok]
    if len(z) == 0:
        return
    o = np.argsort(z)
    idx = (sy[o] * W + sx[o])[:, None] + (OFFS3 if big else OFFS)[None, :]
    img[idx] = C32[o][:, None]


def shade(N, base, Ll):
    """N yerel eksendeki normal, Ll yerel eksendeki ışık yönü -> uint32 renk."""
    d = np.abs(N @ Ll.astype(np.float32))
    k = (0.48 + 0.78 * d)[:, None]
    rgb = np.clip(base * k, 0, 255).astype(np.uint8)
    return pack(rgb)


# ------------------------------------------------------------------ ÇİÇEK
class Flower:
    NU, NV = 60, 46

    def __init__(self, key, pos, size, tilt, roll, start):
        self.pos = np.array(pos, np.float32)
        self.size = size
        self.start = start
        self.B = basis((tilt[0], tilt[1], 1.0), roll).astype(np.float32)
        self.phase = rng.uniform(0, 6.28)
        throat, body, edge = (hexrgb(c) for c in COLORS[key])
        NU, NV = self.NU, self.NV
        u = np.linspace(0, 1, NU)[:, None]
        v = np.linspace(-1, 1, NV)[None, :]
        cols, self.az, self.dsize, self.dphi, self.seed = [], [], [], [], []
        self.inner = np.array([i % 2 == 1 for i in range(6)])
        sh = (0.72 + 0.28 * smooth(np.linspace(0, 1, NU) / 0.4))[:, None, None]
        for i in range(6):
            self.az.append(i * np.pi / 3 + rng.normal(0, 0.05))
            self.dsize.append(1 + rng.normal(0, 0.05))
            self.dphi.append(rng.normal(0, 0.09))
            self.seed.append(rng.uniform(0, 6.28))
            col = throat * (1 - smooth(u / 0.38))[..., None] + body * smooth(u / 0.38)[..., None]
            t2 = smooth((u - 0.55) / 0.45)[..., None]
            col = col * (1 - t2) + edge * t2
            vein = np.ones((NU, NV))
            for vk in (-0.62, -0.31, 0.0, 0.31, 0.62):
                vein -= 0.20 * np.exp(-((v - vk) / 0.055) ** 2)
            col = col * vein[..., None] * (1 - 0.12 * np.abs(v) ** 3)[..., None]
            # benekler: 3x3'lük kümeler halinde (gürültü gibi durmasın)
            sp = rng.random((NU // 3 + 1, NV // 3 + 1)) < 0.05
            sp = np.repeat(np.repeat(sp, 3, 0), 3, 1)[:NU, :NV]
            sp &= (u > 0.12) & (u < 0.55) & (np.abs(v) < 0.7)
            col[sp] *= 0.5
            cols.append(col * sh)
        self.col = np.concatenate([c.reshape(-1, 3) for c in cols]).astype(np.float32)
        self.az = np.array(self.az)
        self.dsize = np.array(self.dsize)
        self.dphi = np.array(self.dphi)
        self.seed = np.array(self.seed)
        self.stamen_phase = rng.uniform(0, 6.28, 6)

    def geometry(self, bloom, grow, sway):
        NU, NV = self.NU, self.NV
        u = np.linspace(0, 1, NU)
        L = self.size * grow * self.dsize * np.where(self.inner, 1.0, 0.94)
        phi_closed = 0.62 - 1.05 * u
        phi_open = 0.45 + 1.30 * u ** 1.25
        phi = ((1 - bloom) * phi_closed + bloom * phi_open)[None, :] + (self.dphi + sway)[:, None]
        Wd = np.where(self.inner, 0.34, 0.27)[:, None]
        width = Wd * L[:, None] * (np.sin(np.pi * u ** 0.72) ** 0.8 * (1 - 0.10 * u))[None, :]
        width = width * (0.55 + 0.45 * bloom)
        P, N = surface(NU, NV, L, phi, width, cup=0.7 * bloom / (L.mean() + 1e-3),
                       ruffle=0.018 * bloom, seed=self.seed)
        c = np.cos(self.az)[:, None, None]
        s = np.sin(self.az)[:, None, None]
        c, s = c.astype(np.float32), s.astype(np.float32)
        for A in (P, N):
            x = A[..., 0].copy()
            y = A[..., 1].copy()
            A[..., 0] = x * c - y * s
            A[..., 1] = x * s + y * c
        P = P.reshape(-1, 3)
        N = N.reshape(-1, 3)
        C = self.col
        # organlar: iplikler + koyu keseler + dişicik
        if bloom > 0.25:
            ep, ec = [], []
            t = np.linspace(0, 1, 22)[:, None]
            Lh = self.size * grow
            for j in range(6):
                a = j * np.pi / 3 + 0.4 + self.stamen_phase[j] * 0.05
                spread = 0.06 + 0.22 * bloom
                tip = np.array([np.cos(a) * spread, np.sin(a) * spread, 0.62]) * Lh
                ctrl = tip * np.array([0.1, 0.1, 0.5])
                ep.append(2 * (1 - t) * t * ctrl + t ** 2 * tip)
                ec.append(np.tile([225, 225, 170], (22, 1)))
                an = np.linspace(-1, 1, 12)[:, None] * 0.08 * Lh
                d = np.array([np.cos(a), np.sin(a), 0.5])
                d /= np.linalg.norm(d)
                ep.append(tip + an * d)
                ec.append(np.tile([125, 45, 18], (12, 1)))
            ep.append(t * (np.array([0.0, 0.0, 0.78]) * Lh))
            ec.append(np.tile([190, 220, 150], (22, 1)))
            Pe = np.concatenate(ep).astype(np.float32)
            P = np.concatenate([P, Pe])
            N = np.concatenate([N, np.tile(np.float32([0, 0, 1.0]), (len(Pe), 1))])
            C = np.concatenate([C, np.concatenate(ec).astype(np.float32)])
        return P @ self.B.T + self.pos, N, C


# ------------------------------------------------------------------ SAPLAR
BASE = np.array([0.0, 0.10, -0.05])


class Stem:
    def __init__(self, tip):
        tip = np.array(tip, float)
        ctrl = (BASE + tip) / 2 + np.array([rng.uniform(-0.2, 0.2), -0.25, rng.uniform(-0.05, 0.15)])
        t = np.linspace(0, 1, 360)[:, None]
        c = (1 - t) ** 2 * BASE + 2 * (1 - t) * t * ctrl + t ** 2 * tip
        jit = rng.normal(0, 0.0045, (3, len(c), 3))
        self.pts = np.concatenate([c + jit[0], c + jit[1], c + jit[2]])
        tt = np.tile(t[:, 0], 3)
        g = np.array([70, 165, 55.])
        self.col = np.clip(g * (0.65 + 0.4 * tt[:, None]) * rng.uniform(0.9, 1.1, (len(tt), 1)), 0, 255)
        self.t = tt


class Leaf:
    NU, NV = 80, 20

    def __init__(self, base, alpha, length, width, phi0, bend):
        self.base = np.array(base, np.float32)
        self.B = basis((0, 1, 0), np.pi / 2 - alpha).astype(np.float32)
        self.L, self.Wd, self.phi0, self.bend = length, width, phi0, bend
        self.seed = rng.uniform(0, 6)
        NU, NV = self.NU, self.NV
        u = np.linspace(0, 1, NU)[:, None]
        v = np.linspace(-1, 1, NV)[None, :]
        base_c = np.array([40, 120, 36.]) * (1 - u[..., None]) + np.array([110, 200, 80.]) * u[..., None]
        stripes = 1 + 0.10 * np.sin(v * 15) + 0.25 * np.exp(-(v / 0.07) ** 2)
        self.col = (base_c * stripes[..., None]).reshape(-1, 3).astype(np.float32)

    def geometry(self, grow):
        NU = self.NU
        u = np.linspace(0, 1, NU)
        phi = (self.phi0 + self.bend * u ** 1.4)[None, :]
        width = (self.Wd * np.sin(np.pi * u ** 0.6) * (1 - 0.1 * u))[None, :] * grow
        P, N = surface(NU, self.NV, np.array([self.L * grow]), phi, width,
                       fold=0.35, ruffle=0.01, seed=np.array([self.seed]))
        return (P.reshape(-1, 3) @ self.B.T + self.base), N.reshape(-1, 3), self.col


flowers = [Flower(*f) for f in FLOWERS]
stems = [Stem(f[1]) for f in FLOWERS]
leaves = []
for i in range(11):
    a = np.pi * (i / 10.0) + rng.normal(0, 0.08)           # soldan sağa
    a = a if i % 2 == 0 else a
    alpha = np.pi - a
    sinz = rng.uniform(-0.5, 0.15)
    direction_alpha = np.arctan2(sinz, np.cos(alpha))
    leaves.append(Leaf(
        base=(rng.uniform(-0.1, 0.1), rng.uniform(0.12, 0.55), rng.uniform(-0.1, 0.1)),
        alpha=direction_alpha,
        length=rng.uniform(0.55, 0.95),
        width=rng.uniform(0.085, 0.125),
        phi0=rng.uniform(0.35, 0.8),
        bend=rng.uniform(0.9, 1.6)))

STEM_P = np.concatenate([s.pts for s in stems]).astype(np.float32)
STEM_C = pack(np.clip(np.concatenate([s.col for s in stems]), 0, 255).astype(np.uint8))
STEM_T = np.concatenate([s.t for s in stems]).astype(np.float32)

star_xy = np.c_[rng.integers(0, W, 90), rng.integers(0, H, 90)]
star_ph = rng.uniform(0, 6.28, 90)


# ------------------------------------------------------------------ KARE
PIVOT = np.array([0.0, 1.3, 0.0], np.float32)


def render(frame):
    frame = frame % TOTAL
    T = frame / TOTAL
    img[:] = BG32

    # yıldızlar
    g8 = (80 + 175 * np.abs(np.sin(star_ph + frame * 0.07))).astype(np.uint32)
    img[star_xy[:, 1] * W + star_xy[:, 0]] = g8 | (g8 << 8) | (g8 << 16) | np.uint32(0xFF000000)

    # kamera hafifçe sallanır
    ang = 0.20 * np.sin(frame * 0.035) * smooth(T / 0.5)
    Rg = rot_y(ang).astype(np.float32)
    Lg = Rg.T @ LIGHT.astype(np.float32)     # ışık yönü (kamera dönüşünden sonra)

    def world(P):
        return (P - PIVOT) @ Rg.T + PIVOT

    # saplar (hepsi tek çizimde)
    g = smooth(T / 0.22)
    m = STEM_T <= max(g, 0.01)
    draw(world(STEM_P[m]), STEM_C[m])

    # yapraklar (hepsi tek çizimde)
    lg = smooth((T - 0.04) / 0.32)
    if lg > 0.02:
        lp, lc = [], []
        for lf in leaves:
            P, N, C = lf.geometry(lg)
            lp.append(P)
            lc.append(shade(N, C, lf.B.T @ Lg))
        draw(world(np.concatenate(lp)), np.concatenate(lc))

    # çiçekler: uzaktan yakına
    items = []
    bud = smooth((T - 0.20) / 0.18)
    if bud > 0.01:
        for fl in flowers:
            bloom = smooth((T - fl.start) / 0.28)
            grow = 0.30 + 0.70 * bud
            sway = np.sin(frame * 0.045 + fl.phase) * 0.02 * bloom
            P, N, C = fl.geometry(bloom, grow, sway)
            zc = world(fl.pos[None, :])[0, 2]
            items.append((zc, P, N, C, fl.B.T @ Lg))
        items.sort(key=lambda it: it[0])
        for _, P, N, C, Ll in items:
            draw(world(P), shade(N, C, Ll), big=True)

    # videodaki yatay çizgi dokusu (her 3. satır biraz koyu)
    if SCANLINES:
        rows = img.reshape(H, W)[0::3]
        y = rows & np.uint32(0x00FFFFFF)
        rows[:] = (((y >> 1) & np.uint32(0x007F7F7F)) + ((y >> 2) & np.uint32(0x003F3F3F))) | np.uint32(0xFF000000)

    # sona doğru kararma
    fade = 1.0 - smooth((T - 0.94) / 0.06)
    if fade < 0.999:
        v8 = img.view(np.uint8).reshape(H, W, 4)
        out = v8.copy()
        out[..., :3] = (v8[..., :3] * fade).astype(np.uint8)
        return out
    return img.view(np.uint8).reshape(H, W, 4)


# ------------------------------------------------------------------ ÇALIŞTIR
def main():
    if "--frame" in sys.argv:
        from PIL import Image
        n = int(sys.argv[sys.argv.index("--frame") + 1])
        t0 = time.time()
        out = render(n)
        print("kare süresi: %.0f ms" % ((time.time() - t0) * 1000))
        Image.fromarray(out[..., :3]).save("frame.png")
        return

    if "--save" in sys.argv:
        from PIL import Image
        frames = []
        for i in range(0, TOTAL, 2):
            frames.append(Image.fromarray(render(i)[..., :3].copy()).convert("P", palette=Image.ADAPTIVE, colors=128))
            print("\r%d/%d" % (i, TOTAL), end="")
        frames[0].save("lily_bouquet.gif", save_all=True, append_images=frames[1:],
                       duration=int(2000 / FPS), loop=0)
        print("\nKaydedildi: lily_bouquet.gif")
        return

    try:
        import pygame
    except ImportError:
        print("pygame kurulu değil. Şunu çalıştır:  pip install pygame")
        return
    pygame.init()
    win_w, win_h = W, H
    screen = pygame.display.set_mode((win_w, win_h), pygame.RESIZABLE)
    pygame.display.set_caption("my flowers  🌸")
    clock = pygame.time.Clock()
    t0 = time.time()
    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                running = False
            elif e.type == pygame.VIDEORESIZE:
                win_w, win_h = e.w, e.h
                screen = pygame.display.set_mode((win_w, win_h), pygame.RESIZABLE)
        frame = int((time.time() - t0) * FPS)      # makine yavaşsa kare atlar, hız sabit kalır
        frame_img = render(frame)
        surf = pygame.image.frombuffer(frame_img.tobytes(), (W, H), "RGBA")
        scale = min(win_w / W, win_h / H)
        size = (int(W * scale), int(H * scale))
        surf = pygame.transform.smoothscale(surf, size) if scale != 1 else surf
        screen.fill(BG)
        screen.blit(surf, ((win_w - size[0]) // 2, (win_h - size[1]) // 2))
        pygame.display.flip()
        clock.tick(FPS)
    pygame.quit()


if __name__ == "__main__":
    main()
