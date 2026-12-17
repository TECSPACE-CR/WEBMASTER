"""Cohete a Mach 1 en 3D: Euler compresible en JAX (HLL + MUSCL-minmod + SSP-RK2).

Cuerpo de revolucion (ojiva + cilindro) con 4 aletas en cruz, como mascara solida.
Historia de Instagram (1080x1920, 9:16): cohete VERTICAL (nariz arriba) con PROPULSION (chorro supersonico
subexpandido), ondas de choque como volumen translucido (schlieren 3D), gases calientes emisivos, camara orbitando. Se renderiza con ray-marching en JAX (sin librerias 3D extra).

Variables de entorno:
  RES     celdas por unidad de longitud (120 -> 480x240x240 = 27.6 M celdas, el "mismo dx" del 2D; default 120)
  FRAMES  cuadros a generar (default 60; usar pocos para pruebas)
  OUT     carpeta de salida (default: .)
  DOWN    submuestreo del volumen para el render (default 2 si RES>=90, si no 1)
  IMG     ancho en px (default 1080; alto = ancho*16/9)
  ORBIT   grados que orbita la camara en el video (default 120)
  STEPS   muestras por rayo (default 192)
  TEXTO   1 = superpone titulos y leyendas de la historia (default 0: imagen limpia, sin letras)
  AZ, EL  camara fija en grados (azimut alrededor del eje, elevacion). Sin AZ: orbita de -40 a -40+ORBIT; EL default 12
  HEAT_GAIN  opacidad de los gases calientes (default 22; 0 = sin gases calientes)
  HEAT_T0    temperatura (adimensional; ambiente 0.71, escape 2.57) desde la que brilla el gas (default 1.15; bajarla = mas chorro visible)
  SHOCK_GAIN opacidad de las ondas de choque (default 14)
  SHOCK_T0   umbral del schlieren (0-1) para dibujar choques (default 0.45; subirlo = solo choques fuertes)
  NAME    nombre del PNG de salida (default cohete_mach1_3d_preview.png)
  SAVE_VOL ruta .npz: guarda el volumen simulado (solo con PREVIEW=1) para re-renderizar sin re-simular
  LOAD_VOL ruta .npz: omite la simulacion y renderiza desde un volumen guardado (rapido; ideal para probar camara y colores)
  PREVIEW 1 = simula todo pero renderiza solo el ultimo cuadro y guarda un PNG (sin video)
"""
import os
import time
from functools import partial
from pathlib import Path

import imageio.v2 as imageio
import jax
from jax.scipy.ndimage import map_coordinates
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

G, MACH = 1.4, 1.0
RES = int(os.environ.get("RES", 120))
FRAMES = int(os.environ.get("FRAMES", 60))
OUT = Path(os.environ.get("OUT", "."))
FPS = 30
LX, LY, LZ = 4.0, 2.0, 2.0
NX, NY, NZ = int(LX * RES), int(LY * RES), int(LZ * RES)
DX = 1.0 / RES
DT = 0.08 * DX  # CFL por direccion ~0.36 con |u|+c ~ 4.5 (chorro); suma de 3 direcciones < 0.6
STEPS_PER_FRAME = max(1, round(4.0 / (60 * DT)))  # 60 cuadros recorren ~4 unidades de tiempo
RHO0, P0, U0 = 1.0, 1.0 / G, MACH
YC, ZC = LY / 2, LZ / 2
DOWN = int(os.environ.get("DOWN", 2 if RES >= 90 else 1))
IMG_W = int(os.environ.get("IMG", 1080))
IMG_H = IMG_W * 16 // 9
ORBIT = float(os.environ.get("ORBIT", 120))
STEPS = int(os.environ.get("STEPS", 192))
PREVIEW = os.environ.get("PREVIEW", "0") == "1"
TEXTO = os.environ.get("TEXTO", "0") == "1"
AZ = float(os.environ["AZ"]) if "AZ" in os.environ else None
EL = float(os.environ.get("EL", 12))
HEAT_GAIN = float(os.environ.get("HEAT_GAIN", 22))
HEAT_T0 = float(os.environ.get("HEAT_T0", 1.15))
SHOCK_GAIN = float(os.environ.get("SHOCK_GAIN", 14))
SHOCK_T0 = float(os.environ.get("SHOCK_T0", 0.45))
NAME = os.environ.get("NAME", "cohete_mach1_3d_preview.png")
SAVE_VOL = os.environ.get("SAVE_VOL")
LOAD_VOL = os.environ.get("LOAD_VOL")
# Propulsion: estado de salida de la tobera en el marco del cohete (cola en x=2.6, el chorro sale hacia +x).
XE, RN = 2.6, max(0.07, 1.6 * DX)
RHO_E, U_E, P_E = 0.5, 2.6, 1.8 * P0  # caliente (T_e=3.6 T_amb), M_e~1.4, subexpandido (p_e=1.8 p_amb)


def rocket_mask():
    x = (jnp.arange(NX) + 0.5) * DX
    y = (jnp.arange(NY) + 0.5) * DX
    z = (jnp.arange(NZ) + 0.5) * DX
    X, Y, Z = x[:, None, None], y[None, :, None], z[None, None, :]
    dy, dz = jnp.abs(Y - YC), jnp.abs(Z - ZC)
    rr = jnp.sqrt(dy**2 + dz**2)
    xn, xb, xe, r = 0.8, 1.6, 2.6, 0.15
    nose = (X >= xn) & (X < xb) & (rr < r * jnp.sqrt(jnp.clip((X - xn) / (xb - xn), 0, 1)))
    body = (X >= xb) & (X <= xe) & (rr < r)
    s = jnp.clip((X - (xe - 0.35)) / 0.35, 0, 1)
    h, t = r + 0.18 * s, max(0.02, 1.2 * DX)  # espesor minimo para que las aletas existan en mallas gruesas
    fins = (X >= xe - 0.35) & (X <= xe) & (((dy < t) & (dz < h)) | ((dz < t) & (dy < h)))
    return nose | body | fins


def nozzle_mask():
    """Celdas de salida de la tobera (justo detras de la cola): se fijan al estado de escape en cada paso."""
    x = (jnp.arange(NX) + 0.5) * DX
    y = (jnp.arange(NY) + 0.5) * DX
    z = (jnp.arange(NZ) + 0.5) * DX
    X, Y, Z = x[:, None, None], y[None, :, None], z[None, None, :]
    rr = jnp.sqrt((Y - YC) ** 2 + (Z - ZC) ** 2)
    return (X > XE) & (X <= XE + max(3 * DX, 0.05)) & (rr < RN)


def prim_to_cons(rho, u, v, w, p):
    return jnp.stack([rho, rho * u, rho * v, rho * w, p / (G - 1) + 0.5 * rho * (u**2 + v**2 + w**2)])


def flux(q, axis):
    rho = q[0]
    vel = q[1:4] / rho
    p = (G - 1) * (q[4] - 0.5 * rho * jnp.sum(vel**2, axis=0))
    vn = vel[axis]
    f = vn * q
    f = f.at[1 + axis].add(p).at[4].add(p * vn)
    return f, vn, jnp.sqrt(G * p / rho)


def minmod(a, b):
    return 0.5 * (jnp.sign(a) + jnp.sign(b)) * jnp.minimum(jnp.abs(a), jnp.abs(b))


def hll_rhs(q, axis):
    ax = axis + 1
    n = q.shape[ax]
    qp = jnp.pad(q, [(0, 0)] + [(2, 2) if a == ax else (0, 0) for a in (1, 2, 3)], mode="edge")
    d = jnp.diff(qp, axis=ax)
    sl = minmod(jnp.take(d, jnp.arange(0, n + 3), ax), jnp.take(d, jnp.arange(1, n + 4), ax))
    qc = jnp.take(qp, jnp.arange(1, n + 3), ax)
    sc = jnp.take(sl, jnp.arange(0, n + 2), ax)
    ql = jnp.take(qc + 0.5 * sc, jnp.arange(0, n + 1), ax)
    qr = jnp.take(qc - 0.5 * sc, jnp.arange(1, n + 2), ax)
    fl, vl, cl = flux(ql, axis)
    fr, vr, cr = flux(qr, axis)
    sL, sR = jnp.minimum(vl - cl, vr - cr), jnp.maximum(vl + cl, vr + cr)
    fh = jnp.where(sL >= 0, fl, jnp.where(sR <= 0, fr, (sR * fl - sL * fr + sL * sR * (qr - ql)) / (sR - sL)))
    return -jnp.diff(fh, axis=ax) / DX


REST = None  # se fija en main (estado en reposo dentro del cohete)
EXH = None  # estado de escape de la tobera


def enforce(q, solid, nozzle):
    q = jnp.where(solid[None], REST[:, None, None, None], q)
    return jnp.where(nozzle[None], EXH[:, None, None, None], q)


def rhs(q):
    return hll_rhs(q, 0) + hll_rhs(q, 1) + hll_rhs(q, 2)


@partial(jax.jit, donate_argnums=0)
def advance(q, solid, nozzle):
    def one(_, s):
        q1 = enforce(s + DT * rhs(s), solid, nozzle)
        return enforce(0.5 * (s + q1 + DT * rhs(q1)), solid, nozzle)

    return jax.lax.fori_loop(0, STEPS_PER_FRAME, one, q)


@jax.jit
def prepare_volume(q):
    """(schlieren 3D en [0,1], temperatura T=p/rho), submuestreados por DOWN (max-pool). T_amb=0.71, T_escape=2.57."""
    rho = q[0]
    gx, gy, gz = jnp.gradient(rho, DX)
    g = jnp.sqrt(gx**2 + gy**2 + gz**2)
    sch = jnp.log1p(1000.0 * g / jnp.maximum(g.max(), 1e-12)) / jnp.log(1001.0)
    p = (G - 1) * (q[4] - 0.5 * jnp.sum(q[1:4] ** 2, axis=0) / rho)
    heat = p / rho  # temperatura adimensional; el umbral/ganancia se aplican al renderizar (HEAT_T0, HEAT_GAIN)
    vol = jnp.stack([sch, heat])
    if DOWN > 1:
        nx, ny, nz = (n // DOWN for n in sch.shape)
        vol = vol[:, : nx * DOWN, : ny * DOWN, : nz * DOWN].reshape(2, nx, DOWN, ny, DOWN, nz, DOWN).max(axis=(2, 4, 6))
    return vol


def solid_volume(solid):
    """Mascara suavizada (DOWN) + normales exteriores para el sombreado del cohete (host, una vez)."""
    from scipy.ndimage import gaussian_filter

    m = np.asarray(solid, dtype=np.float32)
    if DOWN > 1:
        nx, ny, nz = (n // DOWN for n in m.shape)
        m = m[: nx * DOWN, : ny * DOWN, : nz * DOWN].reshape(nx, DOWN, ny, DOWN, nz, DOWN).mean(axis=(1, 3, 5))
    gx, gy, gz = np.gradient(gaussian_filter(m, 1.0))
    n = -np.stack([gx, gy, gz])
    n /= np.maximum(np.linalg.norm(n, axis=0), 1e-9)
    return np.concatenate([m[None], n.astype(np.float32)])  # (4, nx, ny, nz)


def make_renderer():
    dxd = DX * DOWN
    vh = 1.75  # alto visible (unidades del dominio): x de ~0.15 a ~3.65, cohete vertical
    uh = vh * IMG_W / IMG_H
    u, v = jnp.meshgrid(jnp.linspace(-uh, uh, IMG_W), jnp.linspace(vh, -vh, IMG_H))
    steps, rad = STEPS, 3.6
    ts = jnp.linspace(rad - 2.0, rad + 2.0, steps)
    dt = 4.0 / steps
    center = jnp.array([1.9, LY / 2, LZ / 2])
    up = jnp.array([-1.0, 0.0, 0.0])  # -x hacia arriba: la nariz (x menor) apunta arriba y el chorro sale hacia abajo
    c_hot = jnp.array([[1.0, 0.30, 0.04], [1.0, 0.92, 0.55]])
    c_shock = jnp.array([[0.10, 0.35, 0.95], [0.55, 0.95, 1.00], [1.0, 1.0, 1.0]])
    c_body = jnp.array([1.0, 0.55, 0.18])
    bg = jnp.array([0.035, 0.045, 0.08])

    @jax.jit
    def render(vol2, body, az, el):
        c = jnp.cos(el) * jnp.array([0.0, jnp.cos(az), jnp.sin(az)]) + jnp.sin(el) * up  # orbita alrededor del eje
        d = -c
        eu = jnp.cross(d, up)
        eu /= jnp.linalg.norm(eu)
        ev = jnp.cross(eu, d)
        light = c + 0.6 * eu + 0.5 * ev
        light /= jnp.linalg.norm(light)
        o = center + rad * c
        origin = o + u[..., None] * eu + v[..., None] * ev  # (H, W, 3), a distancia 0 = plano pasando por el centro+rad*c
        vol = jnp.concatenate([vol2, body])  # (6, nx, ny, nz): schlieren, calor, mascara, normales

        def march(carry, t):
            col, trans = carry
            pts = origin + t * d  # origin esta a distancia rad del centro, hacia la camara; t en [rad-2.8, rad+2.8] cruza el volumen
            idx = jnp.moveaxis(pts / dxd - 0.5, -1, 0)
            f = jax.vmap(lambda ch: map_coordinates(ch, idx, 1, mode="constant", cval=0.0))(vol)
            s, h, m, n = f[0], f[1], f[2], jnp.moveaxis(f[3:6], 0, -1)
            h = jnp.clip((h - HEAT_T0) / (P_E / RHO_E - HEAT_T0), 0.0, 1.0)
            w = jnp.clip((s - SHOCK_T0) / (1.0 - SHOCK_T0), 0.0, 1.0)
            a_sh = 1.0 - jnp.exp(-SHOCK_GAIN * w * w * dt)
            col_sh = jnp.where(w[..., None] < 0.5, c_shock[0] + (c_shock[1] - c_shock[0]) * (w[..., None] * 2),
                               c_shock[1] + (c_shock[2] - c_shock[1]) * (w[..., None] * 2 - 1))
            lam = jnp.clip(jnp.sum(n * light, axis=-1), 0.0, 1.0)
            col_body = c_body * (0.28 + 0.72 * lam[..., None])
            a_h = 1.0 - jnp.exp(-HEAT_GAIN * h * dt)  # gases calientes (emisivos), por delante del choque
            col_h = c_hot[0] + (c_hot[1] - c_hot[0]) * h[..., None]
            c1 = col + (trans * a_h)[..., None] * col_h
            t1 = trans * (1.0 - a_h)
            c2 = c1 + (t1 * a_sh)[..., None] * col_sh
            t2 = t1 * (1.0 - a_sh)
            solid_hit = m > 0.5
            col_new = jnp.where(solid_hit[..., None], col + trans[..., None] * col_body, c2)
            return (col_new, jnp.where(solid_hit, 0.0, t2)), None

        (col, trans), _ = jax.lax.scan(march, (jnp.zeros((IMG_H, IMG_W, 3)), jnp.ones((IMG_H, IMG_W))), ts)
        return jnp.clip(col + trans[..., None] * bg, 0.0, 1.0)

    return render


def compose(img, t):
    """Pasa el render a un cuadro RGB final; superpone textos de historia solo si TEXTO=1."""
    k = IMG_W / 1080  # tipografia; zonas seguras de historias: ~250 px arriba y ~340 px abajo (de 1920)
    fig = plt.figure(figsize=(IMG_W / 100, IMG_H / 100), dpi=100, facecolor="#090c14")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img), ax.axis("off")
    if TEXTO:
        fy = lambda px: 1 - px / 1920  # noqa: E731
        fig.text(0.5, fy(310), "COHETE A MACH 1", color="white", ha="center", va="center", fontsize=46 * k, weight="bold")
        fig.text(0.5, fy(385), "Simulación 3D en JAX  ·  con propulsión", color="#8fd8ff", ha="center", va="center", fontsize=24 * k)
        fig.text(0.5, fy(1500), "Onda de choque de proa  ·  chorro supersónico  ·  aletas", color="white", ha="center", va="center", fontsize=20 * k)
        fig.text(0.5, fy(1560), f"Euler compresible  ·  t = {t:.2f}", color="#9aa7bd", ha="center", va="center", fontsize=17 * k)
    fig.canvas.draw()
    frame = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return frame


def camera(i):
    az = AZ if AZ is not None else -40.0 + ORBIT * i / max(FRAMES - 1, 1)  # sin AZ: orbita alrededor del eje
    return np.deg2rad(az), np.deg2rad(EL)


def main():
    global REST, EXH
    REST = prim_to_cons(RHO0, 0.0, 0.0, 0.0, P0)
    EXH = prim_to_cons(RHO_E, U_E, 0.0, 0.0, P_E)
    solid, nozzle = rocket_mask(), nozzle_mask()
    print(f"jax {jax.__version__} en {jax.devices()}", flush=True)
    body = jnp.asarray(solid_volume(np.asarray(solid)))
    render = make_renderer()
    OUT.mkdir(parents=True, exist_ok=True)
    t_end = FRAMES * STEPS_PER_FRAME * DT
    if LOAD_VOL:  # re-render rapido desde un volumen guardado (sin simular)
        t0 = time.time()
        vol2 = jnp.asarray(np.load(LOAD_VOL)["vol2"])
        az, el = camera(FRAMES - 1)
        imageio.imwrite(OUT / NAME, compose(np.asarray(render(vol2, body, az, el)), t_end))
        print(f"listo (desde {LOAD_VOL}): {OUT / NAME} en {time.time() - t0:.0f} s")
        return
    q = jnp.broadcast_to(prim_to_cons(RHO0, U0, 0.0, 0.0, P0)[:, None, None, None], (5, NX, NY, NZ))
    q = enforce(q, solid, nozzle)
    print(f"malla {NX}x{NY}x{NZ} = {NX * NY * NZ / 1e6:.1f} M celdas, dt={DT:.5f}, "
          f"{STEPS_PER_FRAME} pasos/cuadro, {FRAMES * STEPS_PER_FRAME} pasos en total; render {IMG_W}x{IMG_H}, DOWN={DOWN}", flush=True)
    frames, t0 = [], time.time()
    for i in range(FRAMES):
        q = advance(q, solid, nozzle)
        if PREVIEW and i < FRAMES - 1:
            if i % 5 == 0:
                print(f"paso {i + 1}/{FRAMES}  ({time.time() - t0:.0f} s)", flush=True)
            continue
        vol2 = prepare_volume(q)
        assert bool(jnp.isfinite(vol2).all()), f"NaN en cuadro {i}"
        if PREVIEW and SAVE_VOL:
            np.savez_compressed(SAVE_VOL, vol2=np.asarray(vol2))
            print(f"volumen guardado en {SAVE_VOL}", flush=True)
        az, el = camera(i)
        frames.append(compose(np.asarray(render(vol2, body, az, el)), (i + 1) * STEPS_PER_FRAME * DT))
        if i % 5 == 0 or i == FRAMES - 1:
            print(f"cuadro {i + 1}/{FRAMES}  ({time.time() - t0:.0f} s)", flush=True)
    imageio.imwrite(OUT / NAME, frames[-1])
    if PREVIEW:
        print(f"listo (solo imagen): {OUT / NAME} en {time.time() - t0:.0f} s")
        return
    imageio.mimsave(OUT / "cohete_mach1_3d.mp4", frames, fps=FPS, codec="libx264", pixelformat="yuv420p", quality=8, macro_block_size=1)
    print(f"listo: {OUT / 'cohete_mach1_3d.mp4'} ({len(frames)} cuadros, {len(frames) / FPS:.1f} s) en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
