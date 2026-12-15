"""postprocesar_videos.py — Postprocesado en local a partir de una única simulación JAX XLA.
Genera el video para Post (1080x1350) y para Historia/Reel (1080x1920) con barra de carga.

Uso:
  python postprocesar_videos.py ruta/a/simulacion_jax_20s.npz
"""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw):
        total = kw.get("total", len(it) if hasattr(it, "__len__") else None)
        for idx, item in enumerate(it, 1):
            if total and (idx % max(1, total // 20) == 0 or idx == total):
                print(f"\r{kw.get('desc', 'Progreso')}: {idx}/{total} ({100*idx/total:.0f}%)", end="", flush=True)
            yield item
        print()

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "kit_tobera" / "escena"
BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"

FORMATOS = {
    "post_1080x1350": dict(W=1080, H=1350, dist=8.20, off_x=-173.5),
    "historia_1080x1920": dict(W=1080, H=1920, dist=9.50, off_x=-201.0),
}

BLENDER_SCRIPT = r'''
import math, os, sys
import bpy
from mathutils import Vector

HERE = sys.argv[-6]
W, H, DIST, OFF_X, OUT = int(sys.argv[-5]), int(sys.argv[-4]), float(sys.argv[-3]), float(sys.argv[-2]), sys.argv[-1]
sys.path.insert(0, HERE)
import escena_base as B

B.iniciar()
B.rig.rotation_euler = (0.0, math.radians(90.0), 0.0)
B.off.location = (OFF_X, 0.0, 0.0)

wd = bpy.data.worlds.new("W"); B.sc.world = wd; wd.use_nodes = True
wd.node_tree.nodes["Background"].inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
def area(name, loc, size, energy, color, target=(0,0,0)):
    Ld = bpy.data.lights.new(name, "AREA"); Ld.energy = energy; Ld.size = size; Ld.color = color
    o = bpy.data.objects.new(name, Ld); B.sc.collection.objects.link(o); o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
area("Key",  (-1.6, -1.5, 1.5), 1.2, 170, (1, 0.93, 0.86))
area("Rim",  (0.8, 1.8, 1.0), 0.5, 240, (0.5, 0.7, 1.0))
area("Fill", (1.9, -1.0, 0.4), 1.5, 55, (1, 1, 1))
area("Top",  (0, 0.4, 2.2), 0.8, 70, (1, 1, 1))
cam = bpy.data.cameras.new("Cam"); cam.lens = 85
co = bpy.data.objects.new("Cam", cam); B.sc.collection.objects.link(co); B.sc.camera = co
co.location = (0.0, -DIST, 0.0)
co.rotation_euler = (Vector((0, 0, 0)) - co.location).to_track_quat("-Z", "Y").to_euler()

B.sc.render.film_transparent = True
B.sc.render.image_settings.color_mode = "RGBA"
B.render(OUT, samples=64, ancho=W, alto=H)
'''


def asegurar_toberas():
    script_tmp = HERE / "_render_tobera_rgba.py"
    script_tmp.write_text(BLENDER_SCRIPT, encoding="utf-8")
    for name, cfg in FORMATOS.items():
        png_out = HERE / f"tobera_{name}_rgba.png"
        if not png_out.exists():
            print(f"Renderizando máscara 3D de cobre para {name}...")
            subprocess.run([
                BLENDER, "--background", "--python", str(script_tmp), "--",
                str(HERE), str(cfg["W"]), str(cfg["H"]), str(cfg["dist"]), str(cfg["off_x"]), str(png_out)
            ], check=True)


def main():
    if len(sys.argv) < 2:
        print("Uso: python postprocesar_videos.py <simulacion_jax_20s.npz>")
        sys.exit(1)

    npz_path = Path(sys.argv[1])
    con_tobera = "--con-tobera" in sys.argv
    if con_tobera:
        asegurar_toberas()

    data = np.load(npz_path)
    xc = data["x_mm"]
    rc = data["r_mm"]
    frames_u8 = data["frames_u8"]  # (N_frames, nx, nr)
    m_max_sim = float(data["m_max_sim"])
    fps = float(data["fps"]) if "fps" in data else 24.0
    nx, nr = len(xc), len(rc)

    # LUT magma de alta precisión (1024 niveles) sobre Mach [0 .. 3.2]
    m_vis_max = 3.2
    lut_m = np.linspace(0.0, m_max_sim, 1024)
    lut = (matplotlib.colormaps["magma"](np.clip(lut_m / m_vis_max, 0.0, 1.0))[:, :3][:, ::-1] * 255).astype(np.uint8)

    prep = {}
    writers = {}
    for name, cfg in FORMATOS.items():
        W, H = cfg["W"], cfg["H"]
        Z_half = cfg["dist"] * (36.0 / 2.0) / 85.0 * 100.0
        X_half = Z_half * (W / H)
        py, px = np.mgrid[0:H, 0:W]
        Z_m = Z_half * (1.0 - 2.0 * (py + 0.5) / H)
        X_m = X_half * (2.0 * (px + 0.5) / W - 1.0)
        x_pix = -cfg["off_x"] - Z_m
        r_pix = np.abs(X_m)

        # Coordenadas continuas float32 para cv2.remap(..., INTER_CUBIC) -> visualización 100% suave
        map_x = ((x_pix - xc[0]) / (xc[-1] - xc[0]) * (nx - 1)).astype(np.float32)
        map_r = ((r_pix - rc[0]) / (rc[-1] - rc[0]) * (nr - 1)).astype(np.float32)
        mask_out = (x_pix < xc[0]) | (x_pix > xc[-1]) | (r_pix > rc[-1])

        if con_tobera:
            noz = cv2.imread(str(HERE / f"tobera_{name}_rgba.png"), cv2.IMREAD_UNCHANGED)
            a_noz = noz[:, :, 3:4].astype(np.float32) / 255.0
            bgr_noz = noz[:, :, :3].astype(np.float32)
        else:
            a_noz, bgr_noz = None, None

        prep[name] = (map_r, map_x, mask_out, a_noz, bgr_noz)
        writers[name] = cv2.VideoWriter(str(HERE / f"_raw_{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    for fidx in tqdm(range(len(frames_u8)), desc="Componiendo fluido suave (INTER_CUBIC)", unit="frame"):
        fr_f = frames_u8[fidx].astype(np.float32) * (1023.0 / 255.0)
        for name, (map_r, map_x, mask_out, a_noz, bgr_noz) in prep.items():
            # cv2.remap espera (col=r, row=x) sobre imagen (nx, nr)
            interp_f = cv2.remap(fr_f, map_r, map_x, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            interp_f[mask_out] = 0.0
            idx_lut = np.clip(np.rint(interp_f), 0, 1023).astype(np.int32)
            fluid_bgr = lut[idx_lut]
            if a_noz is not None:
                comp = (fluid_bgr.astype(np.float32) * (1.0 - a_noz) + bgr_noz * a_noz).astype(np.uint8)
            else:
                comp = fluid_bgr
            writers[name].write(comp)

    for name in FORMATOS:
        writers[name].release()
        raw_p = HERE / f"_raw_{name}.mp4"
        out_p = HERE / f"fluido_{name}.mp4"
        ffmpeg_exe = "ffmpeg"
        try:
            import imageio_ffmpeg
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            pass
        subprocess.run([ffmpeg_exe, "-y", "-i", str(raw_p), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "15", str(out_p)], check=True)
        raw_p.unlink(missing_ok=True)
        print("OK ->", out_p)


if __name__ == "__main__":
    main()
