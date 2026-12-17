"""Cohete a Mach 1: Euler compresible 2D en JAX (HLL + MUSCL-minmod + SSP-RK2).

Ejemplo minimo y atomico: ~100 lineas, un archivo, video de 2 s (60 cuadros a 30 fps).
El cohete es una mascara solida (ojiva + cuerpo + aletas); el flujo llega a Mach 1.
Salida: cohete_mach1.mp4 (renderizado schlieren).
"""
import sys
from functools import partial
from pathlib import Path

import imageio.v2 as imageio
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

G = 1.4
MACH = 1.0
NX, NY = 480, 240
LX, LY = 4.0, 2.0
DX = LX / NX
FPS, SECONDS = 30, 2
T_END = 4.0  # un recorrido de dominio a velocidad de la corriente libre
STEPS_PER_FRAME = 50
DT = T_END / (FPS * SECONDS * STEPS_PER_FRAME)  # dt fijo; CFL ~0.5 (se verifica abajo)

x = (jnp.arange(NX) + 0.5) * DX
y = (jnp.arange(NY) + 0.5) * DX
X, Y = jnp.meshgrid(x, y, indexing="ij")


def rocket_mask():
    """Cohete apuntando a +x: ojiva (x 0.8-1.6) + cuerpo (hasta 2.6) + dos aletas."""
    xn, xb, xe, r = 0.8, 1.6, 2.6, 0.15
    yc = LY / 2
    nose = (X >= xn) & (X < xb) & (jnp.abs(Y - yc) < r * jnp.sqrt(jnp.clip((X - xn) / (xb - xn), 0, 1)))
    body = (X >= xb) & (X <= xe) & (jnp.abs(Y - yc) < r)
    fin = (X >= xe - 0.35) & (X <= xe) & (jnp.abs(Y - yc) < r + 0.18 * (X - (xe - 0.35)) / 0.35) & (
        jnp.abs(Y - yc) > r - 0.02
    )
    return nose | body | fin


SOLID = rocket_mask()
# Estado libre (a, rho, p adimensionales): c=1, u=MACH.
RHO0, P0, U0 = 1.0, 1.0 / G, MACH


def prim_to_cons(rho, u, v, p):
    return jnp.stack([rho, rho * u, rho * v, p / (G - 1) + 0.5 * rho * (u**2 + v**2)])


def cons_to_prim(q):
    rho = q[0]
    u, v = q[1] / rho, q[2] / rho
    p = (G - 1) * (q[3] - 0.5 * rho * (u**2 + v**2))
    return rho, u, v, p


def flux(q, axis):
    rho, u, v, p = cons_to_prim(q)
    vn = u if axis == 0 else v
    f = vn * q
    f = f.at[1 + axis].add(p)
    f = f.at[3].add(p * vn)
    return f, vn, jnp.sqrt(G * p / rho)


def minmod(a, b):
    return 0.5 * (jnp.sign(a) + jnp.sign(b)) * jnp.minimum(jnp.abs(a), jnp.abs(b))


def hll_rhs(q, axis):
    ax = axis + 1
    qp = jnp.pad(q, [(0, 0)] + [(2, 2) if a == ax else (0, 0) for a in (1, 2)], mode="edge")
    d = jnp.diff(qp, axis=ax)
    sl = minmod(jnp.take(d, jnp.arange(0, d.shape[ax] - 1), ax), jnp.take(d, jnp.arange(1, d.shape[ax]), ax))
    n = q.shape[ax]
    qc = jnp.take(qp, jnp.arange(1, n + 3), ax)  # celdas -1..n
    sc = jnp.take(sl, jnp.arange(0, n + 2), ax)
    ql = jnp.take(qc + 0.5 * sc, jnp.arange(0, n + 1), ax)
    qr = jnp.take(qc - 0.5 * sc, jnp.arange(1, n + 2), ax)
    fl, vl, cl = flux(ql, axis)
    fr, vr, cr = flux(qr, axis)
    sL, sR = jnp.minimum(vl - cl, vr - cr), jnp.maximum(vl + cl, vr + cr)
    fh = jnp.where(sL >= 0, fl, jnp.where(sR <= 0, fr, (sR * fl - sL * fr + sL * sR * (qr - ql)) / (sR - sL)))
    return -jnp.diff(fh, axis=ax) / DX


def enforce_solid(q):
    """Penalizacion: dentro del cohete, aire en reposo (reservorio de estancamiento)."""
    rest = prim_to_cons(RHO0, 0.0, 0.0, P0)[:, None, None]
    return jnp.where(SOLID[None], rest, q)


def rhs(q):
    return hll_rhs(q, 0) + hll_rhs(q, 1)


@jax.jit
def step(q):
    q1 = enforce_solid(q + DT * rhs(q))
    return enforce_solid(0.5 * (q + q1 + DT * rhs(q1)))


@partial(jax.jit, static_argnums=1)
def advance(q, n):
    return jax.lax.fori_loop(0, n, lambda _, s: step(s), q)


def schlieren(q):
    rho = np.asarray(q[0])
    gx, gy = np.gradient(rho, DX)
    mag = np.log10(1 + 25 * np.hypot(gx, gy) / np.hypot(gx, gy).max() * 40)
    return np.clip(mag / mag.max() * 1.6, 0, 1)


def main(out_dir):
    q = enforce_solid(jnp.broadcast_to(prim_to_cons(RHO0, U0, 0.0, P0)[:, None, None], (4, NX, NY)))
    cfl = DT * (U0 + 1.0 + 2.0) / DX
    print(f"malla {NX}x{NY}, dt={DT:.5f}, CFL~{cfl:.2f} (con v_max ~ 4c)", flush=True)
    frames = []
    for i in range(FPS * SECONDS):
        q = advance(q, STEPS_PER_FRAME)
        assert bool(jnp.isfinite(q).all()), f"NaN en cuadro {i}"
        fig, ax = plt.subplots(figsize=(9.6, 4.8), dpi=100)
        ax.imshow(schlieren(q).T, origin="lower", cmap="gray", extent=(0, LX, 0, LY), vmin=0, vmax=1)
        ax.imshow(np.where(np.asarray(SOLID).T, 1.0, np.nan), origin="lower", cmap="Oranges",
                  extent=(0, LX, 0, LY), vmin=0, vmax=2)
        ax.set_title(f"Cohete a Mach {MACH:.1f}  -  schlieren (JAX, Euler 2D)  -  t = {(i + 1) * STEPS_PER_FRAME * DT:.2f}")
        ax.axis("off")
        fig.tight_layout(pad=0.3)
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
    out = Path(out_dir) / "cohete_mach1.mp4"
    imageio.mimsave(out, frames, fps=FPS, macro_block_size=2)
    imageio.imwrite(Path(out_dir) / "cohete_mach1_preview.png", frames[-1])
    print("listo:", out, f"({len(frames)} cuadros, {len(frames) / FPS:.1f} s)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
