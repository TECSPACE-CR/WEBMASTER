"""
Render "modelo cinematico" de MARLUP en formato historia de Instagram (1080x1920).

Lee en SOLO LECTURA MUJOCO/datos_render (trayectoria, oleaje, mallas del flotador) y dibuja con matplotlib,
con una camara de perspectiva propia: superficie del mar (relleno de color, curvas de nivel, malla) y el
esqueleto cinematico de la plataforma Stewart (anillos RB y RT, 6 patas, sistemas coordenados, CM del cohete,
ejes de rotacion).

    python -B -I render_cinematico.py [--t 14.23] [--solo 01_minimo,05_cinematico]

Salida: render_cinematico/salida/<variante>.png y hoja_variantes.png
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import contourpy
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Wedge
from scipy.spatial import ConvexHull

AQUI = Path(__file__).resolve().parent
DATOS = AQUI.parent / "MUJOCO" / "datos_render"
sys.path.insert(0, str(DATOS))
from leer_datos import Datos  # noqa: E402

W, H = 1080, 1920
SANS, MONO = ["Segoe UI", "DejaVu Sans"], ["Consolas", "DejaVu Sans Mono"]
matplotlib.rcParams["mathtext.fontset"] = "dejavusans"

# ---- geometria del prototipo (RB 1000, RT 507) -------------------------------------------------------
RB, RT = 1.0, 0.507
ZJ_B = 0.28  # centro de junta sobre el origen de la base
ANG_B = np.radians([14, 106, 134, -134, -106, -14])
ANG_T = np.radians([46, 74, 166, -166, -74, -46])
COHETE = dict(z0=-0.4203, z1=0.6305, r=0.0415, rfin=0.0846)  # en el sistema de la mesa (m)
CM_FRAC = 0.40  # supuesto del proyecto: CM al 40 % desde la cola (cae en el plano de las juntas)

# ---- paletas -----------------------------------------------------------------------------------------
CMAPS = {
    "mar": LinearSegmentedColormap.from_list("mar", ["#06142b", "#0e3d73", "#1f86a8", "#8fe0d2", "#f3fbf0"]),
    "papel": LinearSegmentedColormap.from_list("papel", ["#2b4a8f", "#8aa6d6", "#f1efe8", "#e7b48c", "#b5532f"]),
    "plano": LinearSegmentedColormap.from_list("plano", ["#071a3a", "#0b3a73", "#1670a8", "#35b6d6", "#b8f1ff"]),
}
EJE = {  # x, y, z
    "dark": ("#ff6b6b", "#6be37f", "#59a9ff"),
    "light": ("#c62828", "#2e7d32", "#1565c0"),
}


import functools  # noqa: E402


@functools.lru_cache(maxsize=1)
def hull_flotador():
    """Contorno superior e inferior del flotador (sistema de la base, m)."""
    m = trimesh.load(DATOS / "mallas" / "flotador_modulos.stl")
    v = m.vertices * 1e-3
    zt, zb = v[:, 2].max(), v[:, 2].min()

    def contorno(sel):
        p = v[sel][:, :2]
        return p[ConvexHull(p).vertices]

    top, bot = contorno(v[:, 2] > zt - 1e-3), contorno(v[:, 2] < zb + 1e-3)
    esq = []
    for k in range(6):
        d = np.array([np.cos(np.radians(60 * k)), np.sin(np.radians(60 * k))])
        esq.append((top[np.argmax(top @ d)], bot[np.argmax(bot @ d)]))
    return top, zt, bot, zb, esq


class Camara:
    def __init__(self, target, az=135.0, el=26.0, dist=9.5, fov=40.0, v0=980.0, eye=None):
        a, e = np.radians(az), np.radians(el)
        self.target = np.asarray(target, float)
        self.eye = np.asarray(eye, float) if eye is not None else self.target + dist * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        f = self.target - self.eye
        self.f = f / np.linalg.norm(f)
        r = np.cross(self.f, [0, 0, 1.0])
        self.r = r / np.linalg.norm(r)
        self.u = np.cross(self.r, self.f)
        self.fpx = (H / 2) / np.tan(np.radians(fov) / 2)
        self.v0 = v0

    def __call__(self, P):
        P = np.asarray(P, float)
        d = P - self.eye
        z = d @ self.f
        x = d @ self.r
        y = d @ self.u
        return np.stack([W / 2 + self.fpx * x / z, self.v0 - self.fpx * y / z], -1), z


class Escena:
    def __init__(self, D, t):
        self.D, self.t = D, t
        self.Tb, self.Tm = D.pose("base", t), D.pose("mesa", t)
        self.B = np.array([(self.Tb @ np.append(np.array([RB * np.cos(a), RB * np.sin(a), ZJ_B]), 1))[:3] for a in ANG_B])
        self.A = np.array([(self.Tm @ np.append(np.array([RT * np.cos(a), RT * np.sin(a), 0.0]), 1))[:3] for a in ANG_T])
        # comprobacion contra las cruces del CAD (centros de junta)
        for i in range(6):
            assert np.linalg.norm(self.B[i] - D.pose(f"cruz_b{i + 1}", t)[:3, 3]) < 1e-3
            assert np.linalg.norm(self.A[i] - D.pose(f"cruz_t{i + 1}", t)[:3, 3]) < 1e-3
        self.L = np.linalg.norm(self.A - self.B, axis=1)
        self.cm = self.Tm[:3, 3] + self.Tm[:3, :3] @ [0, 0, COHETE["z0"] + CM_FRAC * (COHETE["z1"] - COHETE["z0"])]
        s = lambda n: float(np.degrees(D.senal(n, t)))  # noqa: E731
        self.sen = dict(
            base_roll=s("base_roll"), base_pitch=s("base_pitch"), mesa_roll=s("mesa_roll"), mesa_pitch=s("mesa_pitch")
        )
        self.eta0 = float(D.eta(self.Tb[0, 3], self.Tb[1, 3], t))
        self.centro = np.array([self.Tm[0, 3], self.Tm[1, 3]])

    def mundo(self, T, P):
        P = np.atleast_2d(P)
        return (T[:3, :3] @ P.T).T + T[:3, 3]


# ======================================================================================================
def dibujar(E, S, ruta):
    D, t = E.D, E.t
    oscuro = S["tema"] != "light"
    fg, dim, bg = S["fg"], S["dim"], S["bg"]
    ejec = EJE["dark" if oscuro else "light"]
    zc = 0.5 * (E.Tb[2, 3] + E.Tm[2, 3]) + S.get("dz", 0.25)
    K = S.get("k", 1.0)
    if S.get("cam_fija"):
        import json as _j

        rs = _j.loads((DATOS / "manifest.json").read_text(encoding="utf-8"))["render_story"]["camara"]
        cam = Camara(rs["lookat"], eye=rs["ojo"], fov=rs["fov_vertical_deg"], v0=H / 2)
        E.centro = np.array(rs["lookat"][:2])
    else:
        cam = Camara([E.centro[0], E.centro[1], zc], el=S.get("el", 26.0), dist=S.get("dist", 9.5), v0=S.get("v0", 980.0))

    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=bg)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    ax.set_facecolor(bg)
    halo = [pe.withStroke(linewidth=S.get("halo", 4.0), foreground=bg)]

    # ---------------- mar ----------------
    R = S.get("radio_mar", 4.3)
    n = S.get("n", 200)
    u = np.linspace(-1, 1, n)
    if S.get("warp"):
        u = R * np.sinh(S["warp"] * u) / np.sinh(S["warp"])
    else:
        u = R * u
    xs = E.centro[0] + u
    ys = E.centro[1] + u
    X, Y = np.meshgrid(xs, ys)
    Z = D.eta(X, Y, t)

    def sm(u):
        u = np.clip(u, 0, 1)
        return u * u * (3 - 2 * u)

    def fade(r, v=None, f0=None):
        f0 = S.get("fade0", 0.55) if f0 is None else f0
        a = 1 - sm((r - f0) / (1 - f0))
        if v is not None:
            a = a * sm((v - S.get("v_top0", 180)) / S.get("v_top1", 520)) * (1 - sm((v - S.get("v_bot0", 1500)) / S.get("v_bot1", 330)))
        return a

    zlo, zhi = S["zrange"] if S.get("zrange") else (float(Z.min()), float(Z.max()))
    if S.get("relleno"):
        cm = S["relleno"]
        P = np.stack([X, Y, Z], -1)
        q = np.stack([P[:-1, :-1], P[:-1, 1:], P[1:, 1:], P[1:, :-1]], 2)  # (n-1,n-1,4,3)
        qc = q.mean(2)
        rq = np.hypot(qc[..., 0] - E.centro[0], qc[..., 1] - E.centro[1]) / R
        zq = cam(q.reshape(-1, 3))[1].reshape(q.shape[:3])
        ok = (rq < 1) & (zq.min(2) > 1.5)
        uv, zc = cam(q[ok].reshape(-1, 3))
        uv = uv.reshape(-1, 4, 2)
        depth = cam(qc[ok])[1]
        orden = np.argsort(-depth)
        col = cm((qc[ok][:, 2] - zlo) / (zhi - zlo))
        # sombreado simple por la pendiente (luz desde un lado) para que se lea el relieve
        gx = np.gradient(Z, xs, axis=1)
        gy = np.gradient(Y * 0 + Z, ys, axis=0)
        sh = ((-gx - gy) * 0.5)[:-1, :-1][ok]
        col[:, :3] = np.clip(col[:, :3] * (1 + S.get("sombra", 0.25) * np.clip(sh, -1, 1))[:, None], 0, 1)
        col[:, 3] = fade(rq[ok], uv.mean(1)[:, 1], S.get("fade_fill")) * S.get("alfa_relleno", 1.0)
        ax.add_collection(PolyCollection(uv[orden], facecolors=col[orden], edgecolors="none", linewidths=0, antialiaseds=False))

    Rl = S.get("R_lineas", R)

    buf = {}

    def linea_mar(xy, z, col, lw, alfa):
        rmin = np.hypot(xy[:, 0] - E.centro[0], xy[:, 1] - E.centro[1]).min() / Rl
        if rmin >= 1.0:
            return
        uv, zd = cam(np.column_stack([xy, z]))
        vis = (zd[:-1] > 1.5) & (zd[1:] > 1.5)
        mid = 0.5 * (xy[:-1] + xy[1:])
        a = fade(np.hypot(mid[:, 0] - E.centro[0], mid[:, 1] - E.centro[1]) / Rl, 0.5 * (uv[:-1, 1] + uv[1:, 1])) * alfa * vis
        k = a > 0.01
        if not k.any():
            return
        seg = np.stack([uv[:-1], uv[1:]], 1)[k]
        c = np.tile(np.append(to_rgb(col), 1.0), (len(seg), 1))
        c[:, 3] = a[k]
        d = buf.setdefault(lw, ([], []))
        d[0].append(seg)
        d[1].append(c)

    def vaciar(z):
        for lw, (ss, cc) in buf.items():
            ax.add_collection(LineCollection(np.concatenate(ss), colors=np.concatenate(cc), linewidths=lw, capstyle="round", zorder=z))
        buf.clear()

    if S.get("malla"):
        st = S["malla"]
        for k in range(0, n, st):
            linea_mar(np.column_stack([X[k], Y[k]]), Z[k], S["c_malla"], S.get("lw_malla", 0.5), S.get("a_malla", 0.3))
            linea_mar(np.column_stack([X[:, k], Y[:, k]]), Z[:, k], S["c_malla"], S.get("lw_malla", 0.5), S.get("a_malla", 0.3))

    vaciar(2)

    if S.get("contornos"):
        paso, idx = S["contornos"]
        gen = contourpy.contour_generator(X, Y, Z)
        niv = np.arange(np.floor(zlo / paso) * paso, zhi + 1e-9, paso)
        for lv in niv:
            es_idx = abs((lv / idx) - round(lv / idx)) < 1e-6
            for ln in gen.lines(lv):
                z = D.eta(ln[:, 0], ln[:, 1], t)
                linea_mar(
                    ln,
                    z,
                    S["c_cont_idx"] if es_idx else S["c_cont"],
                    S.get("lw_idx", 1.5) if es_idx else S.get("lw_cont", 0.7),
                    S.get("a_idx", 1.0) if es_idx else S.get("a_cont", 0.75),
                )

    vaciar(3)

    # ---------------- maquina ----------------
    def seg3(a, b, col=None, lw=1.5, ls="-", alfa=1.0, z=10, efecto=True):
        uv, _ = cam(np.array([a, b]))
        ax.plot(
            uv[:, 0], uv[:, 1], color=col or fg, lw=lw, ls=ls, alpha=alfa, zorder=z, solid_capstyle="round",
            path_effects=halo if efecto else None,
        )

    def poli3(pts, col=None, lw=1.2, cerrar=True, ls="-", alfa=1.0, z=9, efecto=False):
        pts = np.asarray(pts)
        if cerrar:
            pts = np.vstack([pts, pts[:1]])
        uv, _ = cam(pts)
        ax.plot(uv[:, 0], uv[:, 1], color=col or fg, lw=lw, ls=ls, alpha=alfa, zorder=z, path_effects=halo if efecto else None)

    def circulo3(T, r, col=None, lw=1.0, ls="-", alfa=1.0, z=9, zc=0.0):
        a = np.linspace(0, 2 * np.pi, 181)
        poli3(E.mundo(T, np.column_stack([r * np.cos(a), r * np.sin(a), np.full_like(a, zc)])), col, lw, False, ls, alfa, z)

    def txt(p3, s, dx=0, dy=0, size=15, col=None, ha="left", fam=SANS, weight="normal", z=30, alfa=1.0, leader=None):
        uv, _ = cam(np.asarray(p3))
        x, y = uv[0] + dx, uv[1] + dy
        if leader:
            ax.plot([uv[0], x], [uv[1], y], color=leader, lw=0.8, zorder=z - 1, alpha=0.8)
        ax.text(x, y, s, color=col or fg, fontsize=size, ha=ha, va="center", family=fam, fontweight=weight, zorder=z,
                alpha=alfa, path_effects=[pe.withStroke(linewidth=3.2, foreground=bg)])

    if S.get("flotador"):
        top, zt, bot, zb, esq = hull_flotador()
        poli3(E.mundo(E.Tb, np.column_stack([top, np.full(len(top), zt)])), dim, 1.2, z=8)
        poli3(E.mundo(E.Tb, np.column_stack([bot, np.full(len(bot), zb)])), dim, 0.8, z=8, ls=(0, (4, 3)), alfa=0.8)
        for a, b in esq:
            seg3(E.mundo(E.Tb, [a[0], a[1], zt])[0], E.mundo(E.Tb, [b[0], b[1], zb])[0], dim, 0.8, z=8, alfa=0.8, efecto=False)

    if S.get("anillos"):
        circulo3(E.Tb, RB, S["c_anillo_b"], S.get("lw_anillo", 1.6), zc=ZJ_B, z=9)
        circulo3(E.Tm, RT, S["c_anillo_t"], S.get("lw_anillo", 1.6), zc=0.0, z=9)
    if S.get("hexagonos"):
        poli3(E.B, S["c_anillo_b"], 1.0, ls=(0, (5, 3)), alfa=0.8)
        poli3(E.A, S["c_anillo_t"], 1.0, ls=(0, (5, 3)), alfa=0.8)

    # rayos del centro a las juntas (definen R_B y R_T)
    if S.get("radios_rayos"):
        c_b, c_t = E.Tb[:3, :3] @ [0, 0, ZJ_B] + E.Tb[:3, 3], E.Tm[:3, 3]
        for P in E.B:
            seg3(c_b, P, S["c_anillo_b"], 0.7, ls=(0, (2, 3)), alfa=0.55, z=8, efecto=False)
        for P in E.A:
            seg3(c_t, P, S["c_anillo_t"], 0.7, ls=(0, (2, 3)), alfa=0.55, z=8, efecto=False)

    # patas
    cols_pata = S.get("c_patas") or [fg] * 6
    for i in range(6):
        seg3(E.B[i], E.A[i], cols_pata[i], S.get("lw_pata", 2.6), z=12)
    for P, c in ((E.B, S.get("c_junta_b", fg)), (E.A, S.get("c_junta_t", fg))):
        uv, _ = cam(P)
        ax.scatter(uv[:, 0], uv[:, 1], s=S.get("s_junta", 38), color=c, zorder=14, edgecolors=bg, linewidths=1.2)

    # cohete
    if S.get("cohete"):
        c = S["c_cohete"]
        z0, z1, r = COHETE["z0"], COHETE["z1"], COHETE["r"]
        zc = z1 - 0.20  # inicio de la ojiva
        if S["cohete"] == "eje":
            seg3(E.mundo(E.Tm, [0, 0, z0])[0], E.mundo(E.Tm, [0, 0, z1])[0], c, 2.2, z=13)
        else:
            for ang in (0, 90, 180, 270):
                a = np.radians(ang)
                p0 = [r * np.cos(a), r * np.sin(a), z0]
                p1 = [r * np.cos(a), r * np.sin(a), zc]
                if ang in (0, 90, 180, 270):
                    seg3(E.mundo(E.Tm, p0)[0], E.mundo(E.Tm, p1)[0], c, 1.0, z=13, efecto=False, alfa=0.9 if ang in (0, 180) else 0.5)
                    seg3(E.mundo(E.Tm, p1)[0], E.mundo(E.Tm, [0, 0, z1])[0], c, 1.0, z=13, efecto=False, alfa=0.9 if ang in (0, 180) else 0.5)
            for zz in (z0, zc):
                a = np.linspace(0, 2 * np.pi, 49)
                poli3(E.mundo(E.Tm, np.column_stack([r * np.cos(a), r * np.sin(a), np.full_like(a, zz)])), c, 1.0, False, z=13, alfa=0.9)
            for ang in (0, 90, 180, 270):  # aletas
                a = np.radians(ang)
                u = np.array([np.cos(a), np.sin(a), 0])
                f = [u * r + [0, 0, z0 + 0.20], u * COHETE["rfin"] + [0, 0, z0], u * r + [0, 0, z0]]
                poli3(E.mundo(E.Tm, f), c, 1.0, True, z=13, alfa=0.9)
            seg3(E.mundo(E.Tm, [0, 0, z0 - 0.06])[0], E.mundo(E.Tm, [0, 0, z1 + 0.10])[0], c, 0.8, ls=(0, (8, 4)), z=13, efecto=False, alfa=0.7)

    CO = S.get("llamadas", {})

    def llamada(clave, texto, anc_px, col, size=20, ha="left"):
        if clave not in CO:
            return
        x, y = CO[clave]
        ax.plot([anc_px[0], x - (10 if ha == "left" else -10)], [anc_px[1], y], color=col, lw=1.8, zorder=44, alpha=0.95,
                path_effects=[pe.withStroke(linewidth=4, foreground=bg)])
        ax.scatter([anc_px[0]], [anc_px[1]], s=40, color=col, zorder=45, edgecolors=bg, linewidths=1.2)
        ax.text(x, y, texto, color=col, fontsize=size * K, ha=ha, va="center", family=SANS, fontweight="bold", zorder=46,
                path_effects=[pe.withStroke(linewidth=5, foreground=bg)])

    # sistemas coordenados
    def triedro(T, o_local, largo, etiqueta, dx=18, dy=22, lw=2.0, letras=True, z=20, a=1.0):
        o = (T[:3, :3] @ o_local + T[:3, 3]) if o_local is not None else T[:3, 3]
        for k, nm in enumerate("xyz"):
            d = np.zeros(3)
            d[k] = largo
            fin = o + T[:3, :3] @ d
            uv, _ = cam(np.array([o, fin]))
            ax.add_patch(
                FancyArrowPatch(uv[0], uv[1], arrowstyle="-|>", mutation_scale=10 + 1.2 * lw, lw=lw, color=ejec[k], zorder=z,
                                shrinkA=0, shrinkB=0, alpha=a, path_effects=halo)
            )
            if letras:
                ep, _ = cam(o + T[:3, :3] @ (d * 1.13))
                ax.text(ep[0], ep[1], nm, color=ejec[k], fontsize=13 * K, family=MONO, fontweight="bold", ha="center", va="center",
                        zorder=z + 1, path_effects=[pe.withStroke(linewidth=3, foreground=bg)], alpha=a)
        if etiqueta:
            uvo, _ = cam(o)
            ax.text(uvo[0] + dx, uvo[1] + dy, etiqueta, color=fg, fontsize=15 * K, family=SANS, fontweight="bold", zorder=z + 1,
                    path_effects=[pe.withStroke(linewidth=3.2, foreground=bg)], alpha=a)

    if S.get("frames") == "llamada":
        Tw = np.eye(4)
        Tw[:3, 3] = [E.centro[0] - S.get("w_dx", 1.7) * cam.r[0], E.centro[1] - S.get("w_dx", 1.7) * cam.r[1], 0.0]
        Tw[:2, 3] += S.get("w_dy", 3.2) * cam.f[:2]
        L = S.get("tri_len", 0.8)
        triedro(Tw, None, L, None, lw=2.6, letras=False)
        triedro(E.Tb, np.array([0, 0, ZJ_B]), L, None, lw=2.6, letras=False)
        triedro(E.Tm, None, L, None, lw=2.6, letras=False)
        pxy = lambda P: cam(np.asarray(P, float))[0]  # noqa: E731
        llamada("W", "{W} mar", pxy(Tw[:3, 3]), fg)
        llamada("B", "{B} base", pxy(E.Tb[:3, :3] @ [0, 0, ZJ_B] + E.Tb[:3, 3]), fg)
        llamada("P", "{P} plataforma", pxy(E.Tm[:3, 3] + E.Tm[:3, :3] @ [0.0, RT * 0.0, 0.0]), fg)
        print("anclas px W,B,P:", pxy(Tw[:3, 3]).round(), pxy(E.Tb[:3, :3] @ [0, 0, ZJ_B] + E.Tb[:3, 3]).round(), pxy(E.Tm[:3, 3]).round())
    elif S.get("frames"):
        Tw = np.eye(4)
        Tw[:3, 3] = [E.centro[0] - S.get("w_dx", 1.7) * cam.r[0], E.centro[1] - S.get("w_dx", 1.7) * cam.r[1], 0.0]
        Tw[:2, 3] += S.get("w_dy", 3.2) * cam.f[:2]
        lbl = S.get("frames") == "etiquetas"
        triedro(Tw, None, 0.65, r"{W}  mar en reposo" if lbl else None, dx=-10, dy=24, lw=1.8)
        Tb2 = E.Tb.copy()
        triedro(Tb2, np.array([0, 0, ZJ_B]), 0.55, r"{B}  base" if lbl else None, dx=30, dy=52, lw=1.8)
        triedro(E.Tm, None, 0.55, r"{P}  plataforma" if lbl else None, dx=18, dy=-22, lw=2.0)

    # centro de masa del cohete
    if S.get("cm"):
        uv, _ = cam(E.cm)
        rad = S.get("r_cm", 15)
        acm = S.get("a_cm", 1.0)
        ax.add_patch(Circle(uv, rad, fc="#ffffff", ec="#000000", lw=2.0, zorder=40, alpha=acm))
        ax.add_patch(Wedge(uv, rad, 0, 90, fc="#000000", ec="none", zorder=41, alpha=acm))
        ax.add_patch(Wedge(uv, rad, 180, 270, fc="#000000", ec="none", zorder=41, alpha=acm))
        ax.add_patch(Circle(uv, rad + 2.5, fc="none", ec="#ffffff", lw=1.4, zorder=42, alpha=acm))
        if S["cm"] == "etiqueta":
            llamada("CM", "CM cohete", uv, "#ffffff")

    # ejes de rotacion por el CM + arcos
    if S.get("ejes_rot"):
        Rm = E.Tm[:3, :3]
        nombres = [("φ  alabeo", ejec[0], "x"), ("θ  cabeceo", ejec[1], "y"), ("ψ  guiñada", ejec[2], "z")]
        largo = [0.95, 0.95, 1.15]
        for k in range(3):
            d = Rm[:, k]
            seg3(E.cm - d * largo[k] * 0.9, E.cm + d * largo[k], nombres[k][1], 1.0, ls=(0, (7, 4)), z=15, alfa=0.9, efecto=False)
        # arcos (flecha de giro positivo) en el plano perpendicular a cada eje
        rad = 0.42
        for k in range(3 if S["ejes_rot"] != "ejes" else 0):
            u = Rm[:, (k + 1) % 3]
            v = Rm[:, (k + 2) % 3]
            a = np.linspace(np.radians(15), np.radians(300), 70)
            arco = E.cm + rad * (np.outer(np.cos(a), u) + np.outer(np.sin(a), v))
            uvv, _ = cam(arco)
            ax.plot(uvv[:, 0], uvv[:, 1], color=nombres[k][1], lw=1.6, zorder=16, path_effects=halo)
            ax.add_patch(FancyArrowPatch(uvv[-4], uvv[-1], arrowstyle="-|>", mutation_scale=13, lw=1.6, color=nombres[k][1], zorder=16,
                                         shrinkA=0, shrinkB=0))
            if S["ejes_rot"] in ("etiquetas", "griego"):
                ep, _ = cam(E.cm + d_fin(Rm[:, k], largo[k] * 1.04))
                ax.text(ep[0] + (14 if k != 0 else -14), ep[1] - 8, nombres[k][0][0] if S["ejes_rot"] == "griego" else nombres[k][0], color=nombres[k][1], fontsize=(19 if S["ejes_rot"] == "griego" else 13) * K, family=SANS,
                        fontweight="bold", ha="left" if k != 0 else "right", va="center", zorder=30,
                        path_effects=[pe.withStroke(linewidth=3.2, foreground=bg)])

    # cotas de radio
    if S.get("cotas"):
        def cota(Tbase, zloc, ang, r, nombre, col, off, fijo=None):
            o = Tbase[:3, :3] @ [0, 0, zloc] + Tbase[:3, 3]
            p = Tbase[:3, :3] @ [r * np.cos(ang), r * np.sin(ang), zloc] + Tbase[:3, 3]
            uv, _ = cam(np.array([o, p]))
            ax.add_patch(FancyArrowPatch(uv[0], uv[1], arrowstyle="-|>", mutation_scale=11, lw=1.6, color=col, zorder=25,
                                         shrinkA=0, shrinkB=0, path_effects=halo))
            d = uv[1] - uv[0]
            d = d / (np.linalg.norm(d) + 1e-9)
            q = uv[1] + d * off
            if S["cotas"] == "llamada":
                llamada(nombre[0], nombre[1], 0.5 * (uv[0] + uv[1]), col)
                return
            if fijo is not None:
                q = uv[1] + np.array(fijo)
                ax.plot([uv[1][0], q[0]], [uv[1][1], q[1] + 12], color=col, lw=0.9, zorder=30)
            ax.text(q[0], q[1], nombre, color=col, fontsize=17 * K, family=MONO, fontweight="bold", ha="center", va="center",
                    zorder=31, path_effects=[pe.withStroke(linewidth=3.4, foreground=bg)])
        cota(E.Tb, ZJ_B, np.radians(-74), RB, (("RB", r"$R_B$ = 1000 mm")[0], r"$R_B$ = 1000 mm") if S["cotas"] == "llamada" else r"$R_B$ = 1000 mm", S["c_anillo_b"], 78)
        cota(E.Tm, 0.0, np.radians(20), RT, ("RT", r"$R_T$ = 507 mm") if S["cotas"] == "llamada" else r"$R_T$ = 507 mm", S["c_anillo_t"], 78, fijo=(-70, -95))

    # longitudes de las patas
    if S.get("long_patas"):
        for i in range(6):
            mid = 0.5 * (E.A[i] + E.B[i])
            uv, _ = cam(mid)
            # etiqueta hacia afuera de la plataforma
            v = np.array([mid[0] - E.centro[0], mid[1] - E.centro[1], 0])
            v /= np.linalg.norm(v) + 1e-9
            sc, _ = cam(mid + 0.01 * v)
            d = sc - uv
            d = d / (np.linalg.norm(d) + 1e-9) * 54
            ax.text(uv[0] + d[0], uv[1] + d[1], f"L{i + 1} = {E.L[i]:.3f} m", color=fg, fontsize=11.5 * K, family=MONO, ha="center", va="center", zorder=31,
                    path_effects=[pe.withStroke(linewidth=3, foreground=bg)], alpha=0.95)
            ax.plot([uv[0], uv[0] + d[0] * 0.72], [uv[1], uv[1] + d[1] * 0.72], color=dim, lw=0.6, zorder=29)

    # ---------------- tipografia / paneles ----------------
    if S.get("titulo"):
        ax.text(W / 2, S.get("y_titulo", 300), S["titulo"], color=fg, fontsize=34 * K, family=SANS, fontweight="bold", ha="center", va="center",
                zorder=50)
        if S.get("subtitulo"):
            ax.text(W / 2, S.get("y_titulo", 300) + S.get("dy_sub", 44), S["subtitulo"], color=dim if oscuro else S["dim"], fontsize=14 * K, family=SANS, ha="center",
                    va="center", zorder=50)
    if S.get("hud"):
        y0 = S.get("y_hud", 1560)
        sen = E.sen
        filas = [
            ("base   φ", f"{sen['base_roll']:+6.2f}°", "θ", f"{sen['base_pitch']:+6.2f}°"),
            ("mesa   φ", f"{sen['mesa_roll']:+6.2f}°", "θ", f"{sen['mesa_pitch']:+6.2f}°"),
        ]
        ax.add_patch(Polygon([[120, y0 - 40], [960, y0 - 40]], closed=False, fc="none", ec=dim, lw=0.8, zorder=50))
        for k, (a, b, c, d) in enumerate(filas):
            y = y0 + 6 + k * 34
            ax.text(130, y, a, color=dim, fontsize=15 * K, family=MONO, va="center", zorder=50)
            ax.text(330, y, b, color=fg, fontsize=16 * K, family=MONO, va="center", fontweight="bold", zorder=50)
            ax.text(480, y, c, color=dim, fontsize=15 * K, family=MONO, va="center", zorder=50)
            ax.text(520, y, d, color=fg, fontsize=16 * K, family=MONO, va="center", fontweight="bold", zorder=50)
        ax.text(690, y0 + 6, f"η = {E.eta0:+.2f} m", color=fg, fontsize=16 * K, family=MONO, va="center", zorder=50, fontweight="bold")
        ax.text(690, y0 + 40, f"t = {t:5.2f} s", color=dim, fontsize=15 * K, family=MONO, va="center", zorder=50)
        ax.text(130, y0 + 84, "Hs = 2 m   Tp = 8 s   |   carrera 450 mm   |   IK + 6 PI", color=dim, fontsize=12.5 * K, family=SANS, va="center", zorder=50)
    if S.get("leyenda_nivel"):
        ax.text(W / 2, S.get("y_leyenda", 1500), f"curvas de nivel: η cada {S['contornos'][0] * 100:.0f} cm", color=dim, fontsize=13 * K, family=SANS,
                ha="center", va="center", zorder=50)
    if S.get("ecuaciones"):
        img = ecuacion_png(S["ecuaciones"], fg, S.get("k_ec", 1.0))
        h, w = img.shape[:2]
        yc = S.get("y_ec", 1560)
        ax.imshow(img, extent=(W / 2 - w / 2, W / 2 + w / 2, yc + h / 2, yc - h / 2), zorder=50, interpolation="lanczos")
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
    if S.get("planta"):
        planta(ax, E, S, ejec, fg, dim, bg)

    fig.savefig(ruta, dpi=100, facecolor=bg)
    plt.close(fig)


def ecuacion_png(tex, color, esc=1.0):
    """Compila la ecuacion con LaTeX (usetex) a una imagen RGBA transparente."""
    import io

    from PIL import Image

    with matplotlib.rc_context({"text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}", "font.family": "serif"}):
        f = plt.figure(figsize=(10, 3))
        f.text(0.5, 0.5, tex, color=color, fontsize=40 * esc, ha="center", va="center")
        buf = io.BytesIO()
        f.savefig(buf, dpi=100, transparent=True, bbox_inches="tight", pad_inches=0.05)
        plt.close(f)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGBA"))


def d_fin(v, largo):
    return v * largo


def planta(ax, E, S, ejec, fg, dim, bg):
    K = S.get("k", 1.0)
    """Vista en planta (proyeccion vertical de la pose) de las patas y de los dos anillos."""
    cx, cy, esc = S["planta"]["c"][0], S["planta"]["c"][1], S["planta"]["esc"]
    o = np.array([cx, cy])
    # fondo
    ax.add_patch(Circle(o, esc * 1.12, fc=S["planta"].get("fondo", bg), ec=dim, lw=0.8, zorder=44, alpha=S["planta"].get("a_fondo", 0.92)))
    a = np.linspace(0, 2 * np.pi, 181)
    ax.plot(o[0] + esc * RB * np.cos(a), o[1] - esc * RB * np.sin(a), color=S["c_anillo_b"], lw=1.4, zorder=45)
    ax.plot(o[0] + esc * RT * np.cos(a), o[1] - esc * RT * np.sin(a), color=S["c_anillo_t"], lw=1.4, zorder=45)
    cb = E.Tb[:3, :3] @ [0, 0, ZJ_B] + E.Tb[:3, 3]
    ct = E.Tm[:3, 3]

    def pl(p, c):
        return np.array([o[0] + esc * (p[0] - c[0]), o[1] - esc * (p[1] - c[1])])

    for i in range(6):
        pb, pa = pl(E.B[i], cb), pl(E.A[i], ct)
        ax.plot([pb[0], pa[0]], [pb[1], pa[1]], color=fg, lw=1.6, zorder=46)
        ax.scatter(*pb, s=22, color=S["c_anillo_b"], zorder=47)
        ax.scatter(*pa, s=22, color=S["c_anillo_t"], zorder=47)
        r = esc * RB * 1.08
        ang = ANG_B[i]
        if not S["planta"].get("sin_texto"):
            ax.text(o[0] + r * np.cos(ang), o[1] - r * np.sin(ang), str(i + 1), color=dim, fontsize=11 * K, family=MONO, ha="center", va="center", zorder=48)
    # ejes x, y del sistema {B} en planta
    for k, (dx, dy) in enumerate(((1, 0), (0, -1))):
        ax.add_patch(FancyArrowPatch(o, o + np.array([dx, dy]) * esc * 0.35, arrowstyle="-|>", mutation_scale=10, lw=1.6, color=ejec[k], zorder=48,
                                     shrinkA=0, shrinkB=0))
    if not S["planta"].get("sin_texto"):
        ax.text(o[0] + esc * 0.4, o[1] + 2, "x", color=ejec[0], fontsize=11 * K, family=MONO, zorder=48, va="center")
    if not S["planta"].get("sin_texto"):
        ax.text(o[0] + 2, o[1] - esc * 0.42, "y", color=ejec[1], fontsize=11 * K, family=MONO, zorder=48, ha="center")
    # cotas
    ax.annotate("", xy=(o[0] - esc * RB, o[1]), xytext=o, arrowprops=dict(arrowstyle="-|>", color=S["c_anillo_b"], lw=1.2, shrinkA=0, shrinkB=0), zorder=49)
    if not S["planta"].get("sin_texto"):
        ax.text(o[0] - esc * 0.55, o[1] - 11, r"$R_B$", color=S["c_anillo_b"], fontsize=14 * K, family=MONO, fontweight="bold", zorder=49, ha="center")
    ang = np.radians(-60)
    ax.annotate("", xy=(o[0] + esc * RT * np.cos(ang), o[1] - esc * RT * np.sin(ang)), xytext=o,
                arrowprops=dict(arrowstyle="-|>", color=S["c_anillo_t"], lw=1.2, shrinkA=0, shrinkB=0), zorder=49)
    if not S["planta"].get("sin_texto"):
        ax.text(o[0] + esc * 0.36, o[1] + esc * 0.52, r"$R_T$", color=S["c_anillo_t"], fontsize=14 * K, family=MONO, fontweight="bold", zorder=49)
    if not S["planta"].get("sin_texto"):
        ax.text(o[0], o[1] - esc * 1.27, "PLANTA", color=dim, fontsize=12.5 * K, family=SANS, ha="center", zorder=49)


# ======================================================================================================
def estilos():
    ND = dict(tema="dark", bg="#07090d", fg="#f2f4f7", dim="#7d8896")
    PA = dict(tema="light", bg="#f3f0e8", fg="#14171c", dim="#6b6f76")
    BP = dict(tema="dark", bg="#06214a", fg="#e8f6ff", dim="#6fa3c9")

    V = {}
    V["01_minimo"] = {
        **ND, "contornos": (0.1, 0.5), "c_cont": "#ffffff", "c_cont_idx": "#ffffff", "lw_cont": 0.7, "lw_idx": 1.5, "a_cont": 0.5, "a_idx": 1.0,
        "anillos": True, "c_anillo_b": "#ffffff", "c_anillo_t": "#ffffff", "lw_anillo": 1.4, "lw_pata": 3.0, "s_junta": 30,
        "titulo": "MARLUP", "subtitulo": "modelo cinemático", "y_titulo": 330, "radio_mar": 18.0, "fade0": 0.45,
    }
    V["02_malla_bn"] = {
        **ND, "malla": 3, "c_malla": "#ffffff", "lw_malla": 0.5, "a_malla": 0.22,
        "contornos": (0.1, 0.5), "c_cont": "#ffffff", "c_cont_idx": "#ffffff", "lw_cont": 0.7, "lw_idx": 1.6, "a_cont": 0.65, "a_idx": 1.0,
        "anillos": True, "hexagonos": True, "c_anillo_b": "#ffffff", "c_anillo_t": "#ffffff", "lw_pata": 3.0,
        "cohete": "eje", "c_cohete": "#ffffff", "cm": True, "c_cm": "#ffffff", "flotador": True,
        "titulo": "MARLUP", "subtitulo": "malla de la superficie + curvas de nivel", "y_titulo": 330, "radio_mar": 18.0, "fade0": 0.45,
    }
    V["03_papel_bn"] = {
        **PA, "contornos": (0.1, 0.5), "c_cont": "#14171c", "c_cont_idx": "#14171c", "lw_cont": 0.45, "lw_idx": 1.3, "a_cont": 0.6, "a_idx": 1.0,
        "malla": 4, "c_malla": "#14171c", "lw_malla": 0.4, "a_malla": 0.14,
        "anillos": True, "c_anillo_b": "#14171c", "c_anillo_t": "#14171c", "lw_anillo": 1.4, "lw_pata": 3.0, "halo": 5,
        "cohete": "eje", "c_cohete": "#14171c", "cm": True, "c_cm": "#14171c", "frames": True, "flotador": True,
        "cotas": True, "titulo": "MARLUP", "subtitulo": "plano cinemático  ·  curvas de nivel de η", "y_titulo": 330,
        "radio_mar": 18.0, "fade0": 0.5, "leyenda_nivel": True, "y_leyenda": 1520,
    }
    V["04_colormap"] = {
        **ND, "relleno": CMAPS["mar"], "sombra": 0.35, "n": 250,
        "contornos": (0.05, 0.25), "c_cont": "#ffffff", "c_cont_idx": "#ffffff", "lw_cont": 0.4, "lw_idx": 1.1, "a_cont": 0.28, "a_idx": 0.8,
        "anillos": True, "c_anillo_b": "#ffd166", "c_anillo_t": "#ff9f43", "lw_anillo": 1.8, "lw_pata": 3.2,
        "c_junta_b": "#ffd166", "c_junta_t": "#ff9f43", "cohete": "perfil", "c_cohete": "#ffffff", "cm": True, "c_cm": "#ff4d6d", "frames": True,
        "flotador": True, "titulo": "MARLUP", "subtitulo": "η(x, y, t)  ·  mapa de color y curvas de nivel", "y_titulo": 330, "radio_mar": 18.0,
        "fade0": 0.5, "hud": True, "y_hud": 1560,
    }
    V["05_cinematico"] = {
        **ND, "relleno": CMAPS["mar"], "alfa_relleno": 0.55, "sombra": 0.3, "n": 250, "malla": 3, "c_malla": "#9fd3ff", "lw_malla": 0.4, "a_malla": 0.25,
        "contornos": (0.05, 0.25), "c_cont": "#ffffff", "c_cont_idx": "#ffffff", "lw_cont": 0.4, "lw_idx": 1.1, "a_cont": 0.28, "a_idx": 0.85,
        "anillos": True, "hexagonos": True, "radios_rayos": True, "c_anillo_b": "#ffd166", "c_anillo_t": "#ff9f43", "lw_anillo": 1.8, "lw_pata": 3.2,
        "c_junta_b": "#ffd166", "c_junta_t": "#ff9f43", "cohete": "perfil", "c_cohete": "#ffffff", "cm": "etiqueta", "c_cm": "#ff4d6d",
        "frames": "etiquetas", "ejes_rot": "etiquetas", "cotas": True, "long_patas": True, "flotador": True,
        "titulo": "MARLUP", "subtitulo": "cinemática de la plataforma Stewart 6-GDL", "y_titulo": 300, "radio_mar": 18.0, "fade0": 0.5,
        "hud": True, "y_hud": 1580, "dist": 9.0, "v0": 960.0,
    }
    V["06_plano_dual"] = {
        **BP, "t": 20.0, "cam_fija": True, "k": 1.7, "halo": 5.0,
        "relleno": CMAPS["plano"], "alfa_relleno": 0.5, "sombra": 0.2, "n": 520, "malla": 5, "c_malla": "#7fd0ff", "lw_malla": 0.5, "a_malla": 0.3,
        "contornos": (0.05, 0.25), "c_cont": "#cfeeff", "c_cont_idx": "#ffffff", "lw_cont": 0.5, "lw_idx": 1.3, "a_cont": 0.3, "a_idx": 0.9,
        "anillos": True, "hexagonos": True, "radios_rayos": True, "c_anillo_b": "#ffd24d", "c_anillo_t": "#ff7ad9", "lw_anillo": 2.2, "lw_pata": 3.4,
        "c_junta_b": "#ffd24d", "c_junta_t": "#ff7ad9", "s_junta": 46, "cohete": "perfil", "c_cohete": "#ffffff", "cm": "etiqueta", "r_cm": 17,
        "frames": "llamada", "ejes_rot": "ejes", "a_cm": 0.5, "cotas": "llamada", "long_patas": False, "flotador": True, 
        "tri_len": 0.8,
        "llamadas": {},
        "radio_mar": 1500.0, "warp": 5.8, "R_lineas": 110.0, "fade0": 0.45, "fade_fill": 0.35, "v_top0": -99999, "v_top1": 1, "v_bot0": 5000, "v_bot1": 10,
        "hud": False,
    }
    return V


_G = {}


def _init_worker(zr):
    _G["D"] = Datos(str(DATOS))
    S = dict(estilos()["06_plano_dual"])
    S["zrange"] = zr
    _G["S"] = S


def _frame(args):
    k, t, ruta = args
    if Path(ruta).exists():
        return k
    dibujar(Escena(_G["D"], t), _G["S"], ruta)
    return k


def rango_clip(D, S, t0, t1):
    """Rango de eta sobre toda la ventana (fijo para que el mapa de color no parpadee)."""
    R = S["radio_mar"]
    u = R * np.sinh(S["warp"] * np.linspace(-1, 1, 260)) / np.sinh(S["warp"])
    X, Y = np.meshgrid(u, u)
    z = [D.eta(X, Y, t) for t in np.linspace(t0, t1, 7)]
    return float(min(v.min() for v in z)), float(max(v.max() for v in z))


def main_video(a):
    import subprocess
    import time
    from concurrent.futures import ProcessPoolExecutor

    D = Datos(str(DATOS))
    S = estilos()["06_plano_dual"]
    t0 = a.t0
    n = a.fin - a.ini + 1
    zr = rango_clip(D, S, t0 + a.ini / 30, t0 + a.fin / 30)
    out = Path(a.salida) / "video_frames"
    out.mkdir(parents=True, exist_ok=True)
    trab = [(k, t0 + k / 30.0, str(out / f"f_{k:04d}.png")) for k in range(a.ini, a.fin + 1)]
    print(f"{n} cuadros, t = {trab[0][1]:.2f}..{trab[-1][1]:.2f} s, rango eta fijo {zr[0]:.2f}..{zr[1]:.2f} m, {a.workers} procesos", flush=True)
    ini = time.time()
    with ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(zr,)) as ex:
        for i, k in enumerate(ex.map(_frame, trab, chunksize=2), 1):
            if i % 20 == 0 or i == n:
                dt = time.time() - ini
                print(f"  {i}/{n}  {dt:.0f} s  (faltan ~{dt / i * (n - i):.0f} s)", flush=True)
    mp4 = Path(a.salida) / "marlup_cinematico_12s.mp4"
    if a.ini == 0 and a.fin == 359:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", str(out / "f_%04d.png"), "-c:v", "libx264", "-crf", "15",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)], check=True)
        print("video:", mp4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", type=float, default=14.23)
    ap.add_argument("--solo", default="")
    ap.add_argument("--salida", default=str(AQUI / "salida"))
    ap.add_argument("--video", action="store_true", help="renderiza el video 06 (cuadros t0 + k/30) en paralelo")
    ap.add_argument("--t0", type=float, default=12.0)
    ap.add_argument("--ini", type=int, default=0)
    ap.add_argument("--fin", type=int, default=359)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    if a.video:
        return main_video(a)
    out = Path(a.salida)
    out.mkdir(parents=True, exist_ok=True)
    D = Datos(str(DATOS))
    E0 = Escena(D, a.t)
    E = E0
    print(f"t={a.t}  patas l = {np.round(E.L, 3)} m   CM={np.round(E.cm, 3)}   base tilt={E.sen['base_roll']:.2f}/{E.sen['base_pitch']:.2f}°")
    V = estilos()
    sel = [s for s in a.solo.split(",") if s] or list(V)
    rutas = []
    for nombre in sel:
        r = out / f"{nombre}.png"
        Ev = Escena(D, V[nombre]["t"]) if "t" in V[nombre] else E0
        dibujar(Ev, V[nombre], r)
        rutas.append(r)
        print("ok", r.name)
    # hoja de contacto
    from PIL import Image

    ims = [Image.open(r).convert("RGB").resize((360, 640), Image.LANCZOS) for r in rutas]
    cols = 3
    filas = (len(ims) + cols - 1) // cols
    hoja = Image.new("RGB", (cols * 370 + 10, filas * 650 + 10), (24, 24, 24))
    for k, im in enumerate(ims):
        hoja.paste(im, (10 + (k % cols) * 370, 10 + (k // cols) * 650))
    hoja.save(out / "hoja_variantes.png")
    print("hoja:", out / "hoja_variantes.png")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    main()
