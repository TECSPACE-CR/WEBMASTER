"""
Montaje de 12 s: mundo real (Blender) <-> mundo matematico (render_cinematico), con 4 transiciones.
Los dos videos estan alineados cuadro a cuadro (cuadro k = t 12 + k/30 s de la simulacion).

  k   0- 44  real
  k  45- 89  A  barrido de escaner (real -> matematico), linea de luz que sube desde abajo
  k  90-149  matematico
  k 150-194  B  mosaico digital desde el CM (matematico -> real): bloques que se pixelan y destellan
  k 195-239  real
  k 240-284  C  trazado blueprint: el real se vuelve bordes de neon y se disuelve en el matematico
  k 285-329  matematico
  k 330-359  D  glitch RGB por franjas (matematico -> real)

    python -B video_transiciones.py [--muestra] [--salida ruta.mp4]
"""

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
W, H, N = 1080, 1920, 360
REAL = AQUI.parent / "render_colab" / "video_final" / "marlup_v2_12s.mp4"
MATH = AQUI / "salida" / "video_frames"
CYAN = np.array([255, 220, 90], np.float32)  # BGR (cian brillante)
BLANCO = np.array([255, 255, 255], np.float32)

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)


def ease(p):
    p = float(np.clip(p, 0, 1))
    return p * p * (3 - 2 * p)


def ease_io(p):
    p = float(np.clip(p, 0, 1))
    return 0.5 - 0.5 * np.cos(np.pi * p)


def mezcla(a, b, m):
    """a*(1-m) + b*m con m (H,W) en [0,1]."""
    return a + (b - a) * m[..., None]


def glow(d, ancho, fuerte=1.0):
    return np.exp(-((d / ancho) ** 2)) * fuerte


def luz(img, campo, color, k=1.0):
    return np.clip(img + campo[..., None] * color * k, 0, 255)


# ------------------------------------------------------------------ transiciones
def trans_A(real, mat, p, k):
    """Barrido de escaner: debajo de la linea ya es el mundo matematico; la linea sube y ondula."""
    p = ease_io(p)
    y0 = (H + 160) * (1 - p) - 80
    onda = 22 * np.sin(XX / 95.0 + k * 0.35) * np.sin(p * np.pi)
    y = y0 + onda
    d = YY - y
    m = (d > 0).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), 2.0)
    out = mezcla(real, mat, m)
    banda = np.exp(-np.clip(-d, 0, None) / 120.0) * (d <= 0)  # estela de luz hacia el lado real
    out = luz(out, banda * 0.22, CYAN)
    out = luz(out, glow(d, 16, 0.9), CYAN)
    out = luz(out, glow(d, 3.0, 1.0), BLANCO)
    # lineas de escaneo finas en la zona recien convertida
    zona = np.exp(-np.clip(d, 0, None) / 260.0) * (d > 0)
    out = out * (1 - 0.10 * zona[..., None] * (0.5 + 0.5 * np.sin(YY * 1.6)[..., None]))
    return out


_BS = 24
_rng = np.random.default_rng(7)
_BASE = _rng.random((H // _BS, W // _BS)).astype(np.float32)


def trans_B(mat, real, p, k, centro):
    """Mosaico digital: bloques que se pixelan, destellan en cian y pasan de matematico a real, expandiendose desde el CM."""
    bh, bw = H // _BS, W // _BS
    cy_b, cx_b = centro[1] / _BS, centro[0] / _BS
    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    dist = np.hypot(yy - cy_b, xx - cx_b)
    thr = 0.55 * _BASE + 0.45 * dist / dist.max()
    pb = ease_io(p) * 1.3 - 0.15
    s = pb - thr
    ban = 0.11
    su = cv2.resize(s, (W, H), interpolation=cv2.INTER_NEAREST)
    mos_m = cv2.resize(cv2.resize(mat, (bw, bh), interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_NEAREST)
    mos_r = cv2.resize(cv2.resize(real, (bw, bh), interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_NEAREST)
    en_banda = np.abs(su) < ban
    out = np.where((su > 0)[..., None], real, mat)
    mos = np.where((su > 0)[..., None], mos_r, mos_m)
    out = np.where(en_banda[..., None], mos, out)
    f = np.clip(1 - np.abs(su) / ban, 0, 1) * en_banda
    borde = ((XX % _BS) < 2) | ((YY % _BS) < 2)
    out = luz(out, f * f * 0.55, CYAN)
    out = luz(out, f * borde, CYAN, 1.0)
    out = luz(out, f * borde * f, BLANCO, 0.5)
    return out


def bordes(img):
    g = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (0, 0), 1.2)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    e = np.sqrt(gx * gx + gy * gy)
    return np.clip(e / (np.percentile(e, 99.3) + 1e-6), 0, 1)


def trans_C(real, mat, p, k):
    """Blueprint: el mundo real se apaga y queda trazado en bordes de neon; luego los bordes se funden con el matematico."""
    e = bordes(real)
    e = cv2.dilate(e, np.ones((2, 2), np.uint8))
    oscuro = real * 0.14 + np.array([40, 22, 8], np.float32)
    neon = oscuro + e[..., None] * CYAN * 1.15 + cv2.GaussianBlur(e, (0, 0), 5)[..., None] * CYAN * 0.9
    if p < 0.5:
        q = ease_io(p / 0.5)
        # los bordes aparecen de abajo hacia arriba
        frente = (YY / H) < (1 - q * 1.15) + 0.0
        m = cv2.GaussianBlur(np.where(frente, 0.0, 1.0).astype(np.float32), (0, 0), 25)
        out = mezcla(real, neon, np.clip(m * 1.0 + q * 0.2, 0, 1))
    else:
        q = ease_io((p - 0.5) / 0.5)
        out = neon * (1 - q) + mat * q
        out = luz(out, e * (1 - q) * 0.0, CYAN)
        # destello al cruzar
        out = np.clip(out + 40 * np.sin(np.pi * q) * np.array([1.0, 0.9, 0.5], np.float32), 0, 255)
    return out


def trans_D(mat, real, p, k):
    """Glitch: franjas horizontales con desplazamiento y separacion RGB que se resuelven en el mundo real."""
    rng = np.random.default_rng(1000 + k)
    q = ease(p)
    out_m = mat.copy()
    out_r = real.copy()
    nf = 28
    cortes = np.sort(rng.integers(0, H, nf))
    cortes = np.concatenate([[0], cortes, [H]])
    res = np.empty_like(mat)
    inten = np.sin(np.pi * q)  # maximo a la mitad
    for a, b in zip(cortes[:-1], cortes[1:]):
        if b <= a:
            continue
        usa_real = rng.random() < q
        base = out_r if usa_real else out_m
        desp = int(rng.normal(0, 70) * inten)
        tr = np.roll(base[a:b], desp, axis=1)
        sp = int(rng.integers(3, 14) * inten)
        if sp:
            tr = tr.copy()
            tr[..., 2] = np.roll(tr[..., 2], sp, axis=1)
            tr[..., 0] = np.roll(tr[..., 0], -sp, axis=1)
        res[a:b] = tr
    # al final (q->1) todo es real: fuerza la convergencia
    res = mezcla(res, real, np.full((H, W), ease((p - 0.75) / 0.25), np.float32)) if p > 0.75 else res
    ruido = rng.normal(0, 14 * inten, (H, 1, 1)).astype(np.float32)
    return np.clip(res + ruido, 0, 255)


# ------------------------------------------------------------------ montaje
SEG = [(0, 44, "real"), (45, 89, "A"), (90, 149, "mat"), (150, 194, "B"), (195, 239, "real"), (240, 284, "C"), (285, 329, "mat"), (330, 359, "D")]


def segmento(k):
    for a, b, n in SEG:
        if a <= k <= b:
            return n, (k - a) / max(1, b - a)
    return "real", 0.0


def componer(k, real, mat, centro):
    n, p = segmento(k)
    if n == "real":
        return real
    if n == "mat":
        return mat
    if n == "A":
        return trans_A(real, mat, p, k)
    if n == "B":
        return trans_B(mat, real, p, k, centro)
    if n == "C":
        return trans_C(real, mat, p, k)
    return trans_D(mat, real, p, k)


def centros_cm():
    """Pixel del CM de cada cuadro con la misma camara y datos que el render matematico."""
    import render_cinematico as R

    D = R.Datos(str(R.DATOS))
    import json

    rs = json.loads((R.DATOS / "manifest.json").read_text(encoding="utf-8"))["render_story"]["camara"]
    cam = R.Camara(rs["lookat"], eye=rs["ojo"], fov=rs["fov_vertical_deg"], v0=H / 2)
    out = []
    for k in range(N):
        E = R.Escena(D, 12.0 + k / 30.0)
        out.append(cam(E.cm)[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--muestra", action="store_true")
    ap.add_argument("--salida", default=str(AQUI / "salida" / "marlup_transiciones_12s.mp4"))
    a = ap.parse_args()
    print("calculando centros del CM...", flush=True)
    cen = centros_cm()
    cap = cv2.VideoCapture(str(REAL))
    if a.muestra:
        ks = [160, 168, 176, 184, 190, 262, 270, 340, 350]
        cap2 = cv2.VideoCapture(str(REAL))
        todos = []
        while True:
            ok, f = cap2.read()
            if not ok:
                break
            todos.append(f)
        tiles = []
        for k in ks:
            mat = cv2.imread(str(MATH / f"f_{k:04d}.png")).astype(np.float32)
            im = componer(k, todos[k].astype(np.float32), mat, cen[k])
            tiles.append(cv2.resize(np.clip(im, 0, 255).astype(np.uint8), (360, 640), interpolation=cv2.INTER_AREA))
        hoja = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, 9, 3)])
        cv2.imwrite(str(AQUI / "salida" / "_muestra_transiciones.png"), hoja)
        print("muestra lista")
        return
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264",
         "-crf", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.salida],
        stdin=subprocess.PIPE,
    )
    for k in range(N):
        ok, real = cap.read()
        assert ok, f"falta el cuadro real {k}"
        mat = cv2.imread(str(MATH / f"f_{k:04d}.png")).astype(np.float32)
        im = componer(k, real.astype(np.float32), mat, cen[k])
        ff.stdin.write(np.clip(im, 0, 255).astype(np.uint8).tobytes())
        if k % 30 == 0:
            print(f"  cuadro {k}/{N}", flush=True)
    ff.stdin.close()
    ff.wait()
    print("video:", a.salida)


if __name__ == "__main__":
    main()
