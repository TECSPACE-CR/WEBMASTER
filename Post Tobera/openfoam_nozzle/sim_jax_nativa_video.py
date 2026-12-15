"""sim_jax_nativa_video.py — Simulación CFD compresible axisimétrica en resolución nativa 1:1
(1080 x 1920, 40 fps, 20 s = 800 frames) en JAX XLA (GPU), sin interpolación ni postprocesamiento.

- Malla cuadrada 1:1: nx = 1920, nr = 540 (simetría especular -> 1080 px de ancho), dx = dr = 0.2109 mm.
- Tobera con grosor finito real w = 2.0 mm (~9.5 px), rodeada completamente de aire libre (sin bloque infinito).
- Streaming directo por pipe a ffmpeg (H.264 yuv420p CRF 14) con barra de progreso tqdm.
"""
import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import csv
import json
import subprocess
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from tqdm.auto import tqdm

# ------------------------------------------------------------------ Parámetros
GAMMA = 1.4
R_AIR = 287.05
T0 = 300.0
P_AMB = 101325.0
RHO_AMB = P_AMB / (R_AIR * T0)

NX, NR = 1920, 540                  # 1,036,800 celdas -> 1080 x 1920 px exactos (1:1)
X_MIN_MM = -10.0
L_TOTAL_MM = 405.0                  # -10.0 a 395.0 mm (350 mm libres bajo la salida)
DX_MM = L_TOTAL_MM / NX             # 0.2109375 mm/celda (celdas cuadradas dx == dr)
DR_MM = DX_MM
R_MAX_MM = NR * DR_MM               # 113.90625 mm de radio (227.8 mm de ancho total)

FPS = 30
DURATION_S = 15.0
N_FRAMES = int(round(FPS * DURATION_S))  # 450 frames (15 s @ 30 fps)
END_TIME_S = 0.00495                     # 4.95 ms físicos (= 0.33 ms/s -> 3x nativo)
SUBSTEPS = 20                            # bloques de 20 pasos en jax.lax.fori_loop
CFL = 0.45
M_VIS_MAX = 3.5                          # rango visual de magma [0 .. 3.5] Mach para P0 = 2.0 MPa

ASSETS = Path("/content/WEBMASTER/Post Tobera/kit_tobera/escena")
OUT_MP4 = Path("/content/fluido_nativo_1080x1920_30fps_15s_2MPa.mp4")
OUT_LAST_PNG = Path("/content/frame_final_nativo_2MPa.png")

# ------------------------------------------------------------------ Geometría con grosor finito
rows = list(csv.DictReader((ASSETS / "perfil_campana_Rao_mm.csv").open()))
z_prof = np.array([float(r["z_mm"]) for r in rows])
r_prof = np.array([float(r["radio_mm"]) for r in rows])
dims = json.loads((ASSETS / "dims.json").read_text())
W_MM = float(dims["w"])       # 2.0 mm grosor finito real
R_CH = float(dims["rch"])     # 17.32 mm
L_NOZ = float(z_prof[-1])     # 44.96 mm
RE = float(r_prof[-1])        # 15.50 mm

# Presión total de cámara: 2.0 MPa (subexpandido pe/pa ≈ 1.35 para diamantes más marcados)
P0 = 2.0e6

dx = DX_MM * 0.001
dr = DR_MM * 0.001
xc = np.linspace(X_MIN_MM + 0.5 * DX_MM, X_MIN_MM + L_TOTAL_MM - 0.5 * DX_MM, NX)
rc = np.linspace(0.5 * DR_MM, R_MAX_MM - 0.5 * DR_MM, NR)
X, R = np.meshgrid(xc, rc, indexing="ij")

# ÚNICAMENTE la cáscara sólida de grosor finito w = 2.0 mm (aire libre en todo R > r_in + W_MM)
r_in = np.interp(X, z_prof, r_prof, left=R_CH, right=RE)
solid_np = (X >= X_MIN_MM) & (X <= L_NOZ) & (R >= r_in) & (R <= r_in + W_MM)

solid = jnp.array(solid_np)
sp = jnp.pad(solid, ((2, 2), (2, 2)), mode="edge")
wall_x_L = (~sp[1:-2, 2:-2]) & sp[2:-1, 2:-2]
wall_x_R = sp[1:-2, 2:-2] & (~sp[2:-1, 2:-2])
wall_r_L = (~sp[2:-2, 1:-2]) & sp[2:-2, 2:-1]
wall_r_R = sp[2:-2, 1:-2] & (~sp[2:-2, 2:-1])

r_t = jnp.array(R * 0.001, dtype=jnp.float32)
inlet_r = jnp.array(rc < R_CH)            # entrada de alta presión dentro de la cámara
ambient_top_r = jnp.array(rc > R_CH + W_MM)  # aire ambiente libre fuera de la pared superior

# LUT magma (1024 niveles, RGB uint8) en GPU
lut_rgb = jnp.array(
    (matplotlib.colormaps["magma"](np.linspace(0.0, 1.0, 1024))[:, :3] * 255.0).astype(np.uint8)
)

# ------------------------------------------------------------------ Solver JAX XLA
def minmod(a, b):
    return 0.5 * (jnp.sign(a) + jnp.sign(b)) * jnp.minimum(jnp.abs(a), jnp.abs(b))


def hllc_x(UL, UR):
    rhoL = jnp.maximum(UL[0], 1e-4)
    uL, vL = UL[1] / rhoL, UL[2] / rhoL
    pL = jnp.maximum((GAMMA - 1.0) * (UL[3] - 0.5 * rhoL * (uL**2 + vL**2)), 1e2)
    cL = jnp.sqrt(GAMMA * pL / rhoL)

    rhoR = jnp.maximum(UR[0], 1e-4)
    uR, vR = UR[1] / rhoR, UR[2] / rhoR
    pR = jnp.maximum((GAMMA - 1.0) * (UR[3] - 0.5 * rhoR * (uR**2 + vR**2)), 1e2)
    cR = jnp.sqrt(GAMMA * pR / rhoR)

    SL = jnp.minimum(uL - cL, uR - cR)
    SR = jnp.maximum(uL + cL, uR + cR)
    denom = rhoL * (SL - uL) - rhoR * (SR - uR)
    denom = jnp.where(jnp.abs(denom) < 1e-9, 1e-9, denom)
    S_star = (pR - pL + rhoL * uL * (SL - uL) - rhoR * uR * (SR - uR)) / denom

    FL = jnp.stack([UL[1], UL[1] * uL + pL, UL[1] * vL, (UL[3] + pL) * uL])
    FR = jnp.stack([UR[1], UR[1] * uR + pR, UR[1] * vR, (UR[3] + pR) * uR])

    dSL = jnp.where(jnp.abs(SL - S_star) < 1e-9, 1e-9, SL - S_star)
    dSR = jnp.where(jnp.abs(SR - S_star) < 1e-9, 1e-9, SR - S_star)
    duL = jnp.where(jnp.abs(SL - uL) < 1e-9, 1e-9, SL - uL)
    duR = jnp.where(jnp.abs(SR - uR) < 1e-9, 1e-9, SR - uR)

    cLs = rhoL * (SL - uL) / dSL
    cRs = rhoR * (SR - uR) / dSR
    UsL = jnp.stack([cLs, cLs * S_star, cLs * vL, cLs * (UL[3] / rhoL + (S_star - uL) * (S_star + pL / (rhoL * duL)))])
    UsR = jnp.stack([cRs, cRs * S_star, cRs * vR, cRs * (UR[3] / rhoR + (S_star - uR) * (S_star + pR / (rhoR * duR)))])
    return jnp.where(SL >= 0, FL, jnp.where(S_star >= 0, FL + SL * (UsL - UL), jnp.where(SR >= 0, FR + SR * (UsR - UR), FR)))


def step_fn(U, t):
    rho = jnp.maximum(U[0], 1e-4)
    u, v = U[1] / rho, U[2] / rho
    p = jnp.maximum((GAMMA - 1.0) * (U[3] - 0.5 * rho * (u**2 + v**2)), 1e2)
    c = jnp.sqrt(GAMMA * p / rho)
    dt = CFL * min(dx, dr) / jnp.maximum(jnp.max(jnp.abs(u) + c + jnp.abs(v)), 1.0)

    ramp = jnp.minimum(1.0, (t + dt) / 1e-5)
    p0_cur = P_AMB + ramp * (P0 - P_AMB)
    rho0_cur = p0_cur / (R_AIR * T0)

    Up = jnp.pad(U, ((0, 0), (2, 2), (2, 2)), mode="edge")
    # Simetría axial en r = 0
    Up = Up.at[:, :, 0].set(Up[:, :, 3]).at[2, :, 0].set(-Up[2, :, 3])
    Up = Up.at[:, :, 1].set(Up[:, :, 2]).at[2, :, 1].set(-Up[2, :, 2])

    # Borde superior (x = X_MIN_MM): cámara presurizada para r < R_CH, ambiente libre para r > R_CH + W_MM
    im = inlet_r[None, :]
    Up = Up.at[0, :2, 2:-2].set(jnp.where(im, rho0_cur, Up[0, :2, 2:-2]))
    Up = Up.at[1, :2, 2:-2].set(jnp.where(im, 0.0, Up[1, :2, 2:-2]))
    Up = Up.at[2, :2, 2:-2].set(jnp.where(im, 0.0, Up[2, :2, 2:-2]))
    Up = Up.at[3, :2, 2:-2].set(jnp.where(im, p0_cur / (GAMMA - 1.0), Up[3, :2, 2:-2]))

    # Reconstrucción MUSCL + HLLC en X
    ULx = Up[:, 1:-2, 2:-2] + 0.5 * minmod(Up[:, 1:-2, 2:-2] - Up[:, 0:-3, 2:-2], Up[:, 2:-1, 2:-2] - Up[:, 1:-2, 2:-2])
    URx = Up[:, 2:-1, 2:-2] - 0.5 * minmod(Up[:, 2:-1, 2:-2] - Up[:, 1:-2, 2:-2], Up[:, 3:, 2:-2] - Up[:, 2:-1, 2:-2])
    URx = jnp.where(wall_x_L[None], ULx.at[1].set(-ULx[1]), URx)
    ULx = jnp.where(wall_x_R[None], URx.at[1].set(-URx[1]), ULx)
    Fx = hllc_x(ULx, URx)

    # Reconstrucción MUSCL + HLLC en R
    Up_r = Up[:, 2:-2, :].at[1].set(Up[2, 2:-2, :]).at[2].set(Up[1, 2:-2, :])
    ULr = Up_r[:, :, 1:-2] + 0.5 * minmod(Up_r[:, :, 1:-2] - Up_r[:, :, 0:-3], Up_r[:, :, 2:-1] - Up_r[:, :, 1:-2])
    URr = Up_r[:, :, 2:-1] - 0.5 * minmod(Up_r[:, :, 2:-1] - Up_r[:, :, 1:-2], Up_r[:, :, 3:] - Up_r[:, :, 2:-1])
    URr = jnp.where(wall_r_L[None], ULr.at[1].set(-ULr[1]), URr)
    ULr = jnp.where(wall_r_R[None], URr.at[1].set(-URr[1]), ULr)
    Fr = hllc_x(ULr, URr)
    Fr = Fr.at[1].set(Fr[2]).at[2].set(Fr[1])

    S_axi = jnp.stack([-U[2] / r_t, -(U[1] * v) / r_t, -(U[2] * v) / r_t, -((U[3] + p) * v) / r_t])
    Un = U - (dt / dx) * (Fx[:, 1:, :] - Fx[:, :-1, :]) - (dt / dr) * (Fr[:, :, 1:] - Fr[:, :, :-1]) + dt * S_axi

    Un = Un.at[1].set(jnp.where(solid, 0.0, Un[1])).at[2].set(jnp.where(solid, 0.0, Un[2]))
    Un = Un.at[0].set(jnp.where(solid, RHO_AMB, Un[0])).at[3].set(jnp.where(solid, P_AMB / (GAMMA - 1.0), Un[3]))
    return Un, t + dt


@jax.jit
def advance_block(U, t):
    def body(_, carry):
        return step_fn(*carry)
    return jax.lax.fori_loop(0, SUBSTEPS, body, (U, t))


@jax.jit
def render_frame_rgb(U):
    rho = jnp.maximum(U[0], 1e-4)
    u, v = U[1] / rho, U[2] / rho
    p = jnp.maximum((GAMMA - 1.0) * (U[3] - 0.5 * rho * (u**2 + v**2)), 1e2)
    T = p / (rho * R_AIR)
    mach = jnp.sqrt(u**2 + v**2) / jnp.sqrt(GAMMA * R_AIR * T)
    mach = jnp.where(solid, 0.0, mach)
    idx = jnp.clip((mach / M_VIS_MAX) * 1023.0, 0.0, 1023.0).astype(jnp.int32)
    half_rgb = lut_rgb[idx]                                  # (1920, 540, 3)
    full_rgb = jnp.concatenate([half_rgb[:, ::-1, :], half_rgb], axis=1)  # (1920, 1080, 3) exacto 1:1
    return full_rgb, mach


def main():
    print(f"JAX devices: {jax.devices()}")
    print(f"Malla nativa 1:1: {NX}x{NR} ({NX*NR:,} celdas) -> Video {2*NR}x{NX} @ {FPS} fps ({N_FRAMES} frames, {DURATION_S:.1f} s)")
    print(f"dx = dr = {DX_MM:.4f} mm | Grosor finito pared w = {W_MM:.1f} mm ({W_MM/DX_MM:.1f} celdas)")

    U0 = jnp.zeros((4, NX, NR), dtype=jnp.float32).at[0].set(RHO_AMB).at[3].set(P_AMB / (GAMMA - 1.0))

    # Compilación XLA
    t_c0 = time.time()
    jax.block_until_ready(advance_block(U0, jnp.float32(0.0)))
    jax.block_until_ready(render_frame_rgb(U0)[0])
    t_comp = time.time() - t_c0
    print(f"Compilación XLA lista en {t_comp:.2f} s")

    # Pipe directo a ffmpeg (crudo, sin interpolación, CRF 14)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{2*NR}x{NX}", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "14", "-preset", "medium",
        str(OUT_MP4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    U = U0
    t_val = jnp.float32(0.0)
    dt_frame = END_TIME_S / N_FRAMES
    total_steps = 0
    t_r0 = time.time()

    last_rgb = None
    last_mach = None
    pbar = tqdm(range(N_FRAMES), desc=f"Simulando + codificando {2*NR}x{NX} @ {FPS}fps", unit="frame")
    for fidx in pbar:
        target_t = (fidx + 1) * dt_frame
        while float(t_val) < target_t:
            U, t_val = advance_block(U, t_val)
            total_steps += SUBSTEPS
        rgb_j, mach_j = render_frame_rgb(U)
        rgb_np = np.asarray(rgb_j)
        proc.stdin.write(rgb_np.tobytes())
        if fidx == N_FRAMES - 1:
            last_rgb = rgb_np
            last_mach = np.asarray(mach_j)
        if fidx % 40 == 0:
            pbar.set_postfix(t_ms=f"{float(t_val)*1e3:.2f}", pasos=total_steps)

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg falló con código {ret}")

    t_run = time.time() - t_r0
    # Guardar último frame PNG para inspección visual rápida
    import cv2
    cv2.imwrite(str(OUT_LAST_PNG), last_rgb[:, :, ::-1])

    # Mediciones físicas finales
    m_fluid = last_mach[~solid_np]
    n_nan = int(np.isnan(m_fluid).sum() + np.isinf(m_fluid).sum())
    idx_exit = (xc > L_NOZ - 0.5) & (xc < L_NOZ + 0.5)
    idx_throat = (xc > 28.0) & (xc < 29.0)
    m_exit = float(np.max(last_mach[idx_exit, :][~solid_np[idx_exit, :]]))
    m_throat = float(np.max(last_mach[idx_throat, :][~solid_np[idx_throat, :]]))
    m_max = float(np.max(m_fluid))
    size_mb = OUT_MP4.stat().st_size / (1024**2)

    print("\n--- RESUMEN FINAL ---")
    print(f"  Video:         {OUT_MP4} ({size_mb:.2f} MB)")
    print(f"  Pasos totales: {total_steps:,} en {t_run:.2f} s ({t_run/total_steps*1000:.2f} ms/paso)")
    print(f"  Integridad:    NaN/Inf = {n_nan}")
    print(f"  Física final:  M_garganta_max = {m_throat:.3f} | M_salida_max = {m_exit:.3f} (teórico 2.400) | M_max = {m_max:.2f}")


if __name__ == "__main__":
    main()
