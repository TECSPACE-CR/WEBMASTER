"""sim_jax_3d_video.py — Arranque de la tobera Rao en 3D: simulación CFD + render, todo en JAX (GPU).

Simulación: el mismo solver de sim_jax_nativa_video.py (Euler compresible axisimétrico,
MUSCL-minmod + HLLC, pared sólida de 2 mm, cámara a P0 = 2 MPa con rampa de 10 µs).

Render 3D: trazador de rayos volumétrico en JAX que revoluciona el campo (x, r) alrededor del eje:
  - tobera de cobre (perfil Rao con grosor w) con un corte de 90° hacia la cámara,
  - campo de Mach pintado en las dos caras del corte (sección),
  - chorro como volumen emisivo (magma) en el resto de la revolución,
  - cámara que se aleja y gira lentamente mientras el chorro se desarrolla.

Cada frame: avance del solver en GPU -> ray marching en GPU -> rótulos (PIL) -> pipe a ffmpeg.

Uso (en Linux/WSL con jax[cuda12]):
  python sim_jax_3d_video.py                          # video completo 1080x1920, 30 fps, 15 s
  python sim_jax_3d_video.py --frames 3 --scale 0.5   # prueba rápida
"""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from jax.scipy.ndimage import map_coordinates
from PIL import Image, ImageDraw, ImageFont
from tqdm.auto import tqdm

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "kit_tobera" / "escena"
OUT_DIR = HERE.parent / "resultados_finales"

# ------------------------------------------------------------------ Física (idéntica a la versión 2D)
GAMMA = 1.4
R_AIR = 287.05
T0 = 300.0
P_AMB = 101325.0
RHO_AMB = P_AMB / (R_AIR * T0)
P0 = 2.0e6
X_MIN_MM = -10.0
L_TOTAL_MM = 405.0
R_MAX_MM = 113.90625
CFL = 0.45
SUBSTEPS = 20
M_VIS_MAX = 3.5

# ------------------------------------------------------------------ Geometría de la tobera
rows = list(csv.DictReader((ASSETS / "perfil_campana_Rao_mm.csv").open()))
z_prof = np.array([float(r["z_mm"]) for r in rows])
r_prof = np.array([float(r["radio_mm"]) for r in rows])
dims = json.loads((ASSETS / "dims.json").read_text())
W_MM = float(dims["w"])
R_CH = float(dims["rch"])
L_NOZ = float(z_prof[-1])
RE = float(r_prof[-1])


def r_inner(x):
    return np.interp(x, z_prof, r_prof, left=R_CH, right=RE)


# ================================================================== SOLVER
def make_solver(nx):
    nr = int(round(nx * R_MAX_MM / L_TOTAL_MM))
    dx_mm = L_TOTAL_MM / nx
    dr_mm = dx_mm
    dx, dr = dx_mm * 1e-3, dr_mm * 1e-3
    xc = X_MIN_MM + (np.arange(nx) + 0.5) * dx_mm
    rc = (np.arange(nr) + 0.5) * dr_mm
    X, R = np.meshgrid(xc, rc, indexing="ij")
    rin = r_inner(X)
    solid_np = (X >= X_MIN_MM) & (X <= L_NOZ) & (R >= rin) & (R <= rin + W_MM)

    solid = jnp.array(solid_np)
    sp = jnp.pad(solid, ((2, 2), (2, 2)), mode="edge")
    wall_x_L = (~sp[1:-2, 2:-2]) & sp[2:-1, 2:-2]
    wall_x_R = sp[1:-2, 2:-2] & (~sp[2:-1, 2:-2])
    wall_r_L = (~sp[2:-2, 1:-2]) & sp[2:-2, 2:-1]
    wall_r_R = sp[2:-2, 1:-2] & (~sp[2:-2, 2:-1])
    r_t = jnp.array(R * 1e-3, dtype=jnp.float32)
    inlet_r = jnp.array(rc < R_CH)

    def minmod(a, b):
        return 0.5 * (jnp.sign(a) + jnp.sign(b)) * jnp.minimum(jnp.abs(a), jnp.abs(b))

    def prim(U):
        rho = jnp.maximum(U[0], 1e-4)
        u, v = U[1] / rho, U[2] / rho
        p = jnp.maximum((GAMMA - 1.0) * (U[3] - 0.5 * rho * (u**2 + v**2)), 1e2)
        return rho, u, v, p

    def hllc(UL, UR):
        rhoL, uL, vL, pL = prim(UL)
        rhoR, uR, vR, pR = prim(UR)
        cL = jnp.sqrt(GAMMA * pL / rhoL)
        cR = jnp.sqrt(GAMMA * pR / rhoR)
        SL = jnp.minimum(uL - cL, uR - cR)
        SR = jnp.maximum(uL + cL, uR + cR)
        denom = rhoL * (SL - uL) - rhoR * (SR - uR)
        denom = jnp.where(jnp.abs(denom) < 1e-9, 1e-9, denom)
        S_star = (pR - pL + rhoL * uL * (SL - uL) - rhoR * uR * (SR - uR)) / denom
        FL = jnp.stack([UL[1], UL[1] * uL + pL, UL[1] * vL, (UL[3] + pL) * uL])
        FR = jnp.stack([UR[1], UR[1] * uR + pR, UR[1] * vR, (UR[3] + pR) * uR])
        safe = lambda d: jnp.where(jnp.abs(d) < 1e-9, 1e-9, d)
        dSL, dSR, duL, duR = safe(SL - S_star), safe(SR - S_star), safe(SL - uL), safe(SR - uR)
        cLs = rhoL * (SL - uL) / dSL
        cRs = rhoR * (SR - uR) / dSR
        UsL = jnp.stack([cLs, cLs * S_star, cLs * vL, cLs * (UL[3] / rhoL + (S_star - uL) * (S_star + pL / (rhoL * duL)))])
        UsR = jnp.stack([cRs, cRs * S_star, cRs * vR, cRs * (UR[3] / rhoR + (S_star - uR) * (S_star + pR / (rhoR * duR)))])
        return jnp.where(SL >= 0, FL, jnp.where(S_star >= 0, FL + SL * (UsL - UL),
                         jnp.where(SR >= 0, FR + SR * (UsR - UR), FR)))

    def step_fn(U, t):
        rho, u, v, p = prim(U)
        c = jnp.sqrt(GAMMA * p / rho)
        dt = CFL * min(dx, dr) / jnp.maximum(jnp.max(jnp.abs(u) + c + jnp.abs(v)), 1.0)
        ramp = jnp.minimum(1.0, (t + dt) / 1e-5)
        p0_cur = P_AMB + ramp * (P0 - P_AMB)
        rho0_cur = p0_cur / (R_AIR * T0)

        Up = jnp.pad(U, ((0, 0), (2, 2), (2, 2)), mode="edge")
        Up = Up.at[:, :, 0].set(Up[:, :, 3]).at[2, :, 0].set(-Up[2, :, 3])
        Up = Up.at[:, :, 1].set(Up[:, :, 2]).at[2, :, 1].set(-Up[2, :, 2])
        im = inlet_r[None, :]
        Up = Up.at[0, :2, 2:-2].set(jnp.where(im, rho0_cur, Up[0, :2, 2:-2]))
        Up = Up.at[1, :2, 2:-2].set(jnp.where(im, 0.0, Up[1, :2, 2:-2]))
        Up = Up.at[2, :2, 2:-2].set(jnp.where(im, 0.0, Up[2, :2, 2:-2]))
        Up = Up.at[3, :2, 2:-2].set(jnp.where(im, p0_cur / (GAMMA - 1.0), Up[3, :2, 2:-2]))

        ULx = Up[:, 1:-2, 2:-2] + 0.5 * minmod(Up[:, 1:-2, 2:-2] - Up[:, 0:-3, 2:-2], Up[:, 2:-1, 2:-2] - Up[:, 1:-2, 2:-2])
        URx = Up[:, 2:-1, 2:-2] - 0.5 * minmod(Up[:, 2:-1, 2:-2] - Up[:, 1:-2, 2:-2], Up[:, 3:, 2:-2] - Up[:, 2:-1, 2:-2])
        URx = jnp.where(wall_x_L[None], ULx.at[1].set(-ULx[1]), URx)
        ULx = jnp.where(wall_x_R[None], URx.at[1].set(-URx[1]), ULx)
        Fx = hllc(ULx, URx)

        Up_r = Up[:, 2:-2, :].at[1].set(Up[2, 2:-2, :]).at[2].set(Up[1, 2:-2, :])
        ULr = Up_r[:, :, 1:-2] + 0.5 * minmod(Up_r[:, :, 1:-2] - Up_r[:, :, 0:-3], Up_r[:, :, 2:-1] - Up_r[:, :, 1:-2])
        URr = Up_r[:, :, 2:-1] - 0.5 * minmod(Up_r[:, :, 2:-1] - Up_r[:, :, 1:-2], Up_r[:, :, 3:] - Up_r[:, :, 2:-1])
        URr = jnp.where(wall_r_L[None], ULr.at[1].set(-ULr[1]), URr)
        ULr = jnp.where(wall_r_R[None], URr.at[1].set(-URr[1]), ULr)
        Fr = hllc(ULr, URr)
        Fr = Fr.at[1].set(Fr[2]).at[2].set(Fr[1])

        S_axi = jnp.stack([-U[2] / r_t, -(U[1] * v) / r_t, -(U[2] * v) / r_t, -((U[3] + p) * v) / r_t])
        Un = U - (dt / dx) * (Fx[:, 1:, :] - Fx[:, :-1, :]) - (dt / dr) * (Fr[:, :, 1:] - Fr[:, :, :-1]) + dt * S_axi
        Un = Un.at[1].set(jnp.where(solid, 0.0, Un[1])).at[2].set(jnp.where(solid, 0.0, Un[2]))
        Un = Un.at[0].set(jnp.where(solid, RHO_AMB, Un[0])).at[3].set(jnp.where(solid, P_AMB / (GAMMA - 1.0), Un[3]))
        return Un, t + dt

    @jax.jit
    def advance_block(U, t):
        return jax.lax.fori_loop(0, SUBSTEPS, lambda _, c: step_fn(*c), (U, t))

    @jax.jit
    def mach_field(U):
        rho, u, v, p = prim(U)
        m = jnp.sqrt(u**2 + v**2) / jnp.sqrt(GAMMA * p / rho)
        return jnp.where(solid, 0.0, m)

    U0 = jnp.zeros((4, nx, nr), dtype=jnp.float32).at[0].set(RHO_AMB).at[3].set(P_AMB / (GAMMA - 1.0))
    grid = dict(nx=nx, nr=nr, dx_mm=dx_mm, x0=float(xc[0]), r0=float(rc[0]), xc=xc, rc=rc, solid=solid_np)
    return advance_block, mach_field, U0, grid


# ================================================================== GEOMETRÍA SDF 2D (x, r)
SDF_X0, SDF_X1, SDF_R1, SDF_H = -14.0, 50.0, 30.0, 0.1


def shell_sdf_grid():
    """Distancia con signo (mm) a la cáscara sólida en el semiplano (x, r); negativa dentro del metal."""
    xs = np.arange(X_MIN_MM, L_NOZ + 1e-9, 0.1)
    xs = np.unique(np.concatenate([xs, z_prof[z_prof >= X_MIN_MM], [L_NOZ]]))
    ri = r_inner(xs)
    poly = np.concatenate([np.stack([xs, ri], 1), np.stack([xs[::-1], ri[::-1] + W_MM], 1)])
    a, b = jnp.array(poly), jnp.array(np.roll(poly, -1, axis=0))

    gx = np.arange(SDF_X0, SDF_X1 + 1e-9, SDF_H)
    gr = np.arange(0.0, SDF_R1 + 1e-9, SDF_H)
    GX, GR = np.meshgrid(gx, gr, indexing="ij")
    P = jnp.stack([jnp.array(GX.ravel()), jnp.array(GR.ravel())], 1)

    @jax.jit
    def dist(P):
        def seg(carry, ab):
            a_, b_ = ab[:2], ab[2:]
            ba = b_ - a_
            h = jnp.clip(((P - a_) @ ba) / jnp.maximum(ba @ ba, 1e-12), 0.0, 1.0)
            d = jnp.linalg.norm(P - a_ - h[:, None] * ba, axis=1)
            return jnp.minimum(carry, d), None
        out, _ = jax.lax.scan(seg, jnp.full(P.shape[0], 1e9), jnp.concatenate([a, b], 1))
        return out

    d = np.asarray(dist(P)).reshape(GX.shape)
    rin = r_inner(GX)
    inside = (GX >= X_MIN_MM) & (GX <= L_NOZ) & (GR >= rin) & (GR <= rin + W_MM)
    return np.where(inside, -d, d).astype(np.float32)


# ================================================================== RENDER VOLUMÉTRICO 3D
CUT_HALF = np.radians(45.0)     # corte de 90° (cuarto removido) centrado en el azimut 0
RB = 100.0                      # radio del cilindro de render (mm), con desvanecido suave al borde
A_VIEW_MAX = 330.0              # largo de chorro dibujado (mm)
N_STEPS = 400
DS_MIN = 0.12
COBRE = np.array([0.93, 0.55, 0.36], np.float32)
COBRE_CORTE = np.array([0.98, 0.62, 0.42], np.float32)


def smoothstep(e0, e1, x):
    t = jnp.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def make_renderer(grid, W, H, fov_deg=30.0):
    sdf_np = shell_sdf_grid()
    sdf_tex = jnp.array(sdf_np)
    gsx, gsr = np.gradient(sdf_np, SDF_H)
    grad_tex = jnp.array(np.stack([gsx, gsr]).astype(np.float32))
    lut = jnp.array(matplotlib.colormaps["magma"](np.linspace(0, 1, 512))[:, :3].astype(np.float32))
    x0, r0, h = grid["x0"], grid["r0"], grid["dx_mm"]

    # planos del corte (contienen el eje x): e1 a -45°, e2 a +45° en el plano (y, z)
    e1 = np.array([np.cos(-CUT_HALF), np.sin(-CUT_HALF)], np.float32)
    e2 = np.array([np.cos(CUT_HALF), np.sin(CUT_HALF)], np.float32)
    n1 = jnp.array([0.0, -e1[1], e1[0]])     # s1 = e1 x q  (>0 del lado de e2)
    n2 = jnp.array([0.0, e2[1], -e2[0]])     # s2 = q x e2  (>0 del lado de e1)

    def cmap(m):
        i = jnp.clip(m / M_VIS_MAX * 511.0, 0.0, 511.0).astype(jnp.int32)
        return lut[i]

    def samp_mach(M, p):
        r = jnp.sqrt(p[..., 1] ** 2 + p[..., 2] ** 2)
        return map_coordinates(M, [(p[..., 0] - x0) / h, (r - r0) / h], order=1, mode="nearest")

    def samp_sdf(p):
        r = jnp.sqrt(p[..., 1] ** 2 + p[..., 2] ** 2)
        fx, fr = (p[..., 0] - SDF_X0) / SDF_H, r / SDF_H
        d = map_coordinates(sdf_tex, [fx, fr], order=1, mode="nearest")
        # fuera de la rejilla SDF: cota inferior de la distancia (paso conservador)
        out = jnp.maximum(jnp.maximum(SDF_X0 - p[..., 0], p[..., 0] - SDF_X1), r - SDF_R1)
        return jnp.where(out > 0, jnp.maximum(d, out), d)

    def normal_shell(p):
        r = jnp.maximum(jnp.sqrt(p[..., 1] ** 2 + p[..., 2] ** 2), 1e-4)
        fx, fr = (p[..., 0] - SDF_X0) / SDF_H, r / SDF_H
        gx = map_coordinates(grad_tex[0], [fx, fr], order=1, mode="nearest")
        gr = map_coordinates(grad_tex[1], [fx, fr], order=1, mode="nearest")
        n = jnp.stack([gx, gr * p[..., 1] / r, gr * p[..., 2] / r], -1)
        return n / jnp.maximum(jnp.linalg.norm(n, axis=-1, keepdims=True), 1e-6)

    def in_wedge(p):
        return (p @ n1 > 0) & (p @ n2 > 0)

    def shade_metal(p, n, rd, base, rough, M):
        n = jnp.where((jnp.sum(n * rd, -1, keepdims=True) > 0), -n, n)
        v = -rd
        lights = [(jnp.array([-0.75, -0.45, 0.48]), jnp.array([1.0, 0.93, 0.86]), 1.7),
                  (jnp.array([0.30, 0.80, -0.50]), jnp.array([0.50, 0.70, 1.00]), 0.75),
                  (jnp.array([0.40, -0.80, -0.45]), jnp.array([1.0, 1.0, 1.0]), 0.35)]
        col = 0.11 * base
        shin = 2.0 / (rough ** 2) - 2.0
        for ld, lc, e in lights:
            l = ld / jnp.linalg.norm(ld)
            ndl = jnp.clip(n @ l, 0.0, 1.0)[..., None]
            hv = l + v
            hv = hv / jnp.maximum(jnp.linalg.norm(hv, axis=-1, keepdims=True), 1e-6)
            spec = jnp.clip(jnp.sum(n * hv, -1), 0.0, 1.0)[..., None] ** shin
            col = col + e * lc * (0.25 * base * ndl + base * spec * (shin + 2.0) / 12.0)
        # reflejo de un entorno de estudio (gradiente) + fresnel
        refl = rd - 2.0 * jnp.sum(rd * n, -1, keepdims=True) * n
        env = 0.10 + 0.35 * smoothstep(-0.2, 0.9, -refl[..., 0:1]) + 0.25 * smoothstep(0.3, 1.0, refl[..., 1:2])
        fres = base + (1.0 - base) * (1.0 - jnp.clip(jnp.sum(n * v, -1, keepdims=True), 0, 1)) ** 5
        col = col + env * fres * 0.55
        # resplandor del chorro sobre el metal (muestra el Mach 1.5 mm hacia afuera de la superficie)
        glow = cmap(samp_mach(M, p + 1.5 * n)) * smoothstep(0.2, 1.5, samp_mach(M, p + 1.5 * n))[..., None]
        return col + 0.55 * base * glow

    @jax.jit
    def render(M, cam_pos, cam_tgt):
        fwd = cam_tgt - cam_pos
        fwd = fwd / jnp.linalg.norm(fwd)
        up_hint = jnp.array([-1.0, 0.0, 0.0])          # aguas arriba = arriba en pantalla
        right = jnp.cross(fwd, up_hint)
        right = right / jnp.linalg.norm(right)
        up = jnp.cross(right, fwd)
        th = np.tan(np.radians(fov_deg) / 2)
        jj, ii = jnp.meshgrid(jnp.arange(W), jnp.arange(H))
        u = ((jj + 0.5) / W * 2 - 1) * th * W / H
        v = (1 - (ii + 0.5) / H * 2) * th
        rd = fwd + u[..., None] * right + v[..., None] * up
        rd = (rd / jnp.linalg.norm(rd, axis=-1, keepdims=True)).reshape(-1, 3)
        ro = jnp.broadcast_to(cam_pos, rd.shape)

        # intersección con el cilindro r < RB y la franja x en [X_MIN-4, A_VIEW_MAX]
        A = rd[:, 1] ** 2 + rd[:, 2] ** 2
        B = 2 * (ro[:, 1] * rd[:, 1] + ro[:, 2] * rd[:, 2])
        C = ro[:, 1] ** 2 + ro[:, 2] ** 2 - RB ** 2
        disc = B * B - 4 * A * C
        sq = jnp.sqrt(jnp.maximum(disc, 0.0))
        tc0, tc1 = (-B - sq) / (2 * A + 1e-12), (-B + sq) / (2 * A + 1e-12)
        inv = 1.0 / jnp.where(jnp.abs(rd[:, 0]) < 1e-9, 1e-9, rd[:, 0])
        ta, tb = (X_MIN_MM - 4.0 - ro[:, 0]) * inv, (A_VIEW_MAX - ro[:, 0]) * inv
        t0 = jnp.maximum(jnp.maximum(tc0, jnp.minimum(ta, tb)), 0.0)
        t1 = jnp.minimum(tc1, jnp.maximum(ta, tb))
        hit_box = (disc > 0) & (t1 > t0)
        ds_uni = jnp.maximum((t1 - t0) / (0.65 * N_STEPS), 0.2)

        def pos(t):
            return ro + t[:, None] * rd

        def body(_, st):
            t, T, col, done, p_sdf, p_wed = st
            dist_s = jnp.abs(p_sdf)
            ds = jnp.clip(0.8 * dist_s, DS_MIN, ds_uni)
            tn = jnp.minimum(t + ds, t1)
            pn = pos(tn)
            sdn = samp_sdf(pn)
            wn = in_wedge(pn)
            active = ~done & (tn > t)

            # --- cruce de una cara del corte (exacto: las caras son planos)
            crossed = active & (wn != p_wed)
            pa, pb = pos(t), pn
            s1a, s1b, s2a, s2b = pa @ n1, pb @ n1, pa @ n2, pb @ n2
            f1 = jnp.where((s1a > 0) != (s1b > 0), s1a / (s1a - s1b + 1e-12), 2.0)
            f2 = jnp.where((s2a > 0) != (s2b > 0), s2a / (s2a - s2b + 1e-12), 2.0)
            use1 = f1 < f2
            f = jnp.clip(jnp.minimum(f1, f2), 0.0, 1.0)
            tp = t + f * (tn - t)
            pp = pos(tp)
            sdp = samp_sdf(pp)
            npl = jnp.where(use1[:, None], n1, n2)
            m_p = samp_mach(M, pp)
            # salir del corte justo dentro del metal => cara de corte de la pared
            cut_metal = crossed & (sdp < 0) & p_wed
            # entrar al corte con el plano dentro del metal => la superficie exterior va antes del plano
            surf_before = crossed & (sdp < 0) & ~p_wed
            # sección del fluido pintada en el plano
            r_pp = jnp.sqrt(pp[:, 1] ** 2 + pp[:, 2] ** 2)
            rin_pp = jnp.interp(pp[:, 0], jnp.array(z_prof), jnp.array(r_prof), left=R_CH, right=RE)
            inside_noz = (pp[:, 0] < L_NOZ) & (pp[:, 0] > X_MIN_MM) & (r_pp < rin_pp)
            a_sl = jnp.clip(smoothstep(0.03, 0.9, m_p) * 0.97 + inside_noz * 0.55, 0.0, 0.97) * smoothstep(RB, RB - 20.0, r_pp)
            slice_ok = crossed & (sdp >= 0)
            c_sl = cmap(m_p) * 1.05
            col = col + jnp.where(slice_ok[:, None], T[:, None] * a_sl[:, None] * c_sl, 0.0)
            T = jnp.where(slice_ok, T * (1 - a_sl), T)

            # --- superficie del metal (fuera del corte)
            plain = active & ~crossed & (sdn < 0) & ~wn
            after = slice_ok & (sdn < 0) & ~wn          # sección del fluido y luego la pared
            surf = plain | surf_before | after
            # refinamiento lineal del cruce de la SDF en el subintervalo correcto
            ta_ = jnp.where(after, tp, t)
            tb_ = jnp.where(surf_before, tp, tn)
            sa_ = jnp.where(after, sdp, p_sdf)
            sb_ = jnp.where(surf_before, sdp, sdn)
            fa = jnp.clip(sa_ / (sa_ - sb_ + 1e-9), 0.0, 1.0)
            ts = ta_ + fa * (tb_ - ta_)
            ps = pos(ts)
            c_surf = shade_metal(ps, normal_shell(ps), rd, jnp.array(COBRE), 0.30, M)
            c_cut = shade_metal(pp, jnp.broadcast_to(npl, pp.shape), rd, jnp.array(COBRE_CORTE), 0.45, M)
            hit_c = jnp.where(cut_metal[:, None], c_cut, c_surf)
            hit = surf | cut_metal
            col = col + jnp.where(hit[:, None], T[:, None] * hit_c, 0.0)

            # --- volumen emisivo del chorro (fuera del corte)
            m_n = samp_mach(M, pn)
            vol = active & ~hit & ~wn & (sdn >= 0)
            r_n = jnp.sqrt(pn[:, 1] ** 2 + pn[:, 2] ** 2)
            sig = 0.032 * smoothstep(0.35, 2.6, m_n) * smoothstep(RB, RB - 20.0, r_n)
            a_v = 1.0 - jnp.exp(-sig * (tn - t))
            emis = cmap(m_n) * (0.4 + 1.4 * smoothstep(0.8, 3.0, m_n))[:, None]
            col = col + jnp.where(vol[:, None], T[:, None] * a_v[:, None] * emis * 0.95, 0.0)
            T = jnp.where(vol, T * (1 - a_v), T)

            T = jnp.where(hit, 0.0, T)
            done = done | hit | (tn >= t1) | (T < 0.01)
            return tn, T, col, done, sdn, wn

        p_start = pos(t0)
        st0 = (t0, jnp.ones_like(t0), jnp.zeros_like(rd), ~hit_box, samp_sdf(p_start), in_wedge(p_start))
        _, T, col, _, _, _ = jax.lax.fori_loop(0, N_STEPS, body, st0)

        # fondo: degradado oscuro + viñeta
        yy = (ii / H)[..., None]
        bg = (jnp.array([0.030, 0.034, 0.050]) * (1 - yy) + jnp.array([0.006, 0.006, 0.010]) * yy)
        rr = ((jj / W - 0.5) ** 2 + (ii / H - 0.5) ** 2)[..., None]
        bg = bg * (1.0 - 0.9 * rr)
        img = col.reshape(H, W, 3) + T.reshape(H, W, 1) * bg
        img = 1.0 - jnp.exp(-1.25 * img)                 # tonemapping suave
        return (jnp.clip(img, 0, 1) * 255 + 0.5).astype(jnp.uint8)

    return render


# ================================================================== CÁMARA Y RÓTULOS
def ease(s):
    return s * s * (3 - 2 * s)


def camera(s):
    """Recorrido de cámara: plano cercano de la tobera -> plano general del chorro, girando 80°."""
    e = ease(s)
    tgt_a = 32.0 + (128.0 - 32.0) * e
    dist = 250.0 + (640.0 - 250.0) * e
    el = np.radians(20.0 - 8.0 * e)              # mirando ligeramente desde aguas arriba
    az = np.radians(-22.0 + 44.0 * e)
    tgt = np.array([tgt_a, 0.0, 0.0], np.float32)
    pos = tgt + dist * np.array([-np.sin(el), np.cos(el) * np.cos(az), np.cos(el) * np.sin(az)], np.float32)
    return jnp.array(pos), jnp.array(tgt)


def load_font(size, bold=False):
    for name in (["DejaVuSans-Bold.ttf", "arialbd.ttf"] if bold else ["DejaVuSans.ttf", "arial.ttf"]):
        for d in ["/usr/share/fonts/truetype/dejavu", "C:/Windows/Fonts", ""]:
            try:
                return ImageFont.truetype(os.path.join(d, name) if d else name, size)
            except OSError:
                pass
    return ImageFont.load_default(size=size)


class Hud:
    def __init__(self, W, H, modo="tiempo"):
        self.modo = modo
        k = W / 1080
        self.k = k
        self.f_title = load_font(int(44 * k), bold=True)
        self.f_sub = load_font(int(27 * k))
        self.f_small = load_font(int(24 * k))
        lut = matplotlib.colormaps["magma"](np.linspace(0, 1, 256))[:, :3]
        bw, bh = int(560 * k), int(22 * k)
        self.bar = Image.fromarray((np.repeat(lut[None], bh, 0) * 255).astype(np.uint8)).resize((bw, bh))
        self.W, self.H = W, H

    def draw(self, rgb, t_ms):
        if self.modo == "tiempo":
            im = Image.fromarray(rgb)
            ImageDraw.Draw(im).text((int(60 * self.k), int(70 * self.k)), f"t = {t_ms:4.2f} ms",
                                    font=self.f_title, fill=(255, 200, 150))
            return np.asarray(im)
        # bandas oscuras degradadas detrás de los rótulos (arriba y abajo)
        H = self.H
        y = np.arange(H, dtype=np.float32)[:, None, None] / H
        shade = 1.0 - 0.75 * np.clip(1 - y / 0.17, 0, 1) ** 1.5 - 0.75 * np.clip((y - 0.86) / 0.14, 0, 1) ** 1.5
        im = Image.fromarray((rgb * shade).astype(np.uint8))
        d = ImageDraw.Draw(im)
        k, W, H = self.k, self.W, self.H
        m = int(60 * k)
        d.text((m, int(70 * k)), "TOBERA RAO · ARRANQUE", font=self.f_title, fill=(255, 255, 255))
        d.text((m, int(128 * k)), "CFD axisimétrico Euler · HLLC-MUSCL · JAX XLA (GPU)",
               font=self.f_sub, fill=(205, 205, 215))
        d.text((m, int(166 * k)), f"P0 = 2.0 MPa · T0 = 300 K · aire γ = 1.4",
               font=self.f_sub, fill=(205, 205, 215))
        d.text((m, int(212 * k)), f"t = {t_ms:4.2f} ms", font=self.f_title, fill=(255, 200, 150))
        bx, by = (W - self.bar.width) // 2, H - int(150 * k)
        im.paste(self.bar, (bx, by))
        d.text((W // 2, by - int(12 * k)), "Número de Mach", font=self.f_sub, fill=(230, 230, 235), anchor="mb")
        for val in [0, 1, 2, 3, 3.5]:
            x = bx + int(val / M_VIS_MAX * (self.bar.width - 1))
            d.line([(x, by + self.bar.height), (x, by + self.bar.height + int(8 * k))], fill=(230, 230, 235), width=2)
            d.text((x, by + self.bar.height + int(12 * k)), f"{val:g}", font=self.f_small, fill=(230, 230, 235), anchor="ma")
        return np.asarray(im)


# ================================================================== MAIN
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=1920, help="celdas axiales del solver (1920 = malla nativa)")
    ap.add_argument("--width", type=int, default=1080)
    ap.add_argument("--height", type=int, default=1920)
    ap.add_argument("--scale", type=float, default=1.0, help="factor de resolución del render (prueba: 0.5)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--frames", type=int, default=450)
    ap.add_argument("--end-ms", type=float, default=4.95, help="tiempo físico final (ms)")
    ap.add_argument("--out", type=Path, default=OUT_DIR / "tobera_3d_jax_1080x1920_30fps_15s_2MPa.mp4")
    ap.add_argument("--png", type=Path, default=None, help="guardar también el último frame en PNG")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--hud", choices=["tiempo", "completo"], default="tiempo",
                    help="tiempo: solo el contador; completo: título, parámetros y barra de Mach")
    ap.add_argument("--test-cams", type=str, default="", help="p.ej. 0,0.5,1: PNG del estado final con esas cámaras")
    a = ap.parse_args()

    W, H = int(a.width * a.scale) // 2 * 2, int(a.height * a.scale) // 2 * 2
    print(f"JAX {jax.__version__} | dispositivos: {jax.devices()}")
    advance_block, mach_field, U, grid = make_solver(a.nx)
    print(f"Solver: {grid['nx']}x{grid['nr']} celdas ({grid['nx']*grid['nr']:,}), dx = {grid['dx_mm']:.4f} mm")
    render = make_renderer(grid, W, H)
    hud = Hud(W, H, a.hud)

    t_c = time.time()
    t_val = jnp.float32(0.0)
    jax.block_until_ready(advance_block(U, t_val))
    pos, tgt = camera(0.0)
    jax.block_until_ready(render(mach_field(U), pos, tgt))
    print(f"Compilación XLA (solver + render {W}x{H}): {time.time() - t_c:.1f} s")

    proc = None
    if not a.no_video:
        import imageio_ffmpeg
        a.out.parent.mkdir(parents=True, exist_ok=True)
        # se escribe a .part.mp4 y se renombra al terminar: un MP4 a medias no se puede abrir
        tmp_out = a.out.with_suffix(".part.mp4")
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(a.fps), "-i", "-",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "medium",
               "-movflags", "+faststart", "-f", "mp4", str(tmp_out)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    end_t = a.end_ms * 1e-3
    steps, t_sim, t_ren = 0, 0.0, 0.0
    frame = None
    pbar = tqdm(range(a.frames), desc=f"Simulación + render 3D {W}x{H}", unit="frame")
    for fi in pbar:
        target = (fi + 1) * end_t / a.frames
        t1 = time.time()
        while float(t_val) < target:
            U, t_val = advance_block(U, t_val)
            steps += SUBSTEPS
        M = mach_field(U)
        jax.block_until_ready(M)
        t2 = time.time()
        pos, tgt = camera(fi / max(a.frames - 1, 1))
        frame = np.asarray(render(M, pos, tgt))
        t3 = time.time()
        t_sim += t2 - t1
        t_ren += t3 - t2
        frame = hud.draw(frame, float(t_val) * 1e3)
        if proc:
            proc.stdin.write(frame.tobytes())
        pbar.set_postfix(t_ms=f"{float(t_val)*1e3:.2f}", pasos=steps)

    if proc:
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg falló")
        tmp_out.replace(a.out)
    if a.png:
        Image.fromarray(frame).save(a.png)
        for cs in [float(c) for c in a.test_cams.split(",") if c]:
            pos, tgt = camera(cs)
            img = hud.draw(np.asarray(render(mach_field(U), pos, tgt)), float(t_val) * 1e3)
            Image.fromarray(img).save(a.png.with_name(f"{a.png.stem}_cam{cs:.2f}.png"))

    m = np.asarray(mach_field(U))
    fl = m[~grid["solid"]]
    ix = (grid["xc"] > L_NOZ - 0.5) & (grid["xc"] < L_NOZ + 0.5)
    print("\n--- RESUMEN ---")
    print(f"  Pasos: {steps:,} | solver {t_sim:.1f} s | render {t_ren:.1f} s")
    print(f"  NaN/Inf: {int((~np.isfinite(fl)).sum())} | M_salida_max = {m[ix].max():.3f} | M_max = {fl.max():.2f}")
    if proc:
        print(f"  Video: {a.out} ({a.out.stat().st_size / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
