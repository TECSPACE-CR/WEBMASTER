"""hoja_colormaps_t5.py — Extrae t = 5 s de nozzle_startup.mp4, reconstruye el campo Mach
y genera una hoja comparativa de colormaps + un archivo campo_t5.npz para Blender.
"""
import os
import sys
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO = os.path.join(HERE, "nozzle_startup.mp4")

COLORMAPS = [
    ("turbo", "turbo (actual)"),
    ("inferno", "inferno (combina con cobre)"),
    ("magma", "magma"),
    ("plasma", "plasma"),
    ("viridis", "viridis"),
    ("cividis", "cividis"),
    ("Spectral_r", "Spectral_r"),
    ("RdYlBu_r", "RdYlBu_r"),
]


def extraer_campo_t5(video_path=VIDEO, t_seg=5.0):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    frame_idx = int(round(t_seg * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"No se pudo leer el fotograma t={t_seg}s de {video_path}")

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # Detectar exactamente la caja del plot (borde #718096 vs fondo #101820)
    bg = np.array([16, 24, 32], dtype=np.float32) / 255.0
    diff = np.abs(rgb - bg).sum(axis=2)
    mask_nonbg = diff > 0.06
    rows = np.where(mask_nonbg[:, 200:700].mean(axis=1) > 0.75)[0]
    cols = np.where(mask_nonbg[450:630, :].mean(axis=0) > 0.75)[0]
    y0, y1 = int(rows.min()) + 2, int(rows.max()) - 2
    x0, x1 = int(cols.min()) + 2, int(cols.max()) - 2

    crop = rgb[y0:y1, x0:x1]  # H x W x 3
    crop_diff = diff[y0:y1, x0:x1]

    # Máscara de fluido (donde no es fondo #101820 ni borde gris)
    fluid_mask = crop_diff > 0.05

    # Invertir LUT 'turbo' (Mach 0..4.0) por mínima distancia RGB
    n_lut = 1024
    lut_t = np.linspace(0.0, 1.0, n_lut)
    lut_rgb = matplotlib.colormaps["turbo"](lut_t)[:, :3].astype(np.float32)

    pixels = crop.reshape(-1, 3)
    # Vectorizado en bloques para no gastar RAM
    idx = np.empty(pixels.shape[0], dtype=np.int32)
    bs = 32768
    for i in range(0, pixels.shape[0], bs):
        p = pixels[i:i + bs]
        d2 = ((p[:, None, :] - lut_rgb[None, :, :]) ** 2).sum(axis=2)
        idx[i:i + bs] = np.argmin(d2, axis=1)

    mach = (lut_t[idx].reshape(crop.shape[:2]) * 4.0).astype(np.float32)
    mach[~fluid_mask] = np.nan

    # Coordenadas físicas exactas según render_animation.py (xlim 0..164.96, ylim -35..35)
    # Nota: en imagen fila 0 es arriba (+35 mm) y última fila es abajo (-35 mm)
    x_mm = np.linspace(0.0, 164.96, crop.shape[1], dtype=np.float32)
    r_mm = np.linspace(35.0, -35.0, crop.shape[0], dtype=np.float32)
    return x_mm, r_mm, mach


def main():
    x_mm, r_mm, mach = extraer_campo_t5()

    # Guardar campo para superposición 3D en Blender
    npz_path = os.path.join(HERE, "campo_t5.npz")
    np.savez_compressed(npz_path, x_mm=x_mm, r_mm=r_mm, mach=mach)
    print("ok", npz_path)

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.6), dpi=130)
    fig.patch.set_facecolor("#0c1016")
    fig.suptitle(
        "Opciones de colormap · Simulación OpenFOAM (t = 5.0 s, Mach 0 – 4.0)",
        color="#eef2f6",
        fontsize=15,
        fontweight="bold",
        y=0.97,
    )

    extent = [float(x_mm[0]), float(x_mm[-1]), float(r_mm[-1]), float(r_mm[0])]
    for ax, (cmap_name, titulo) in zip(axes.flat, COLORMAPS):
        ax.set_facecolor("#101820")
        cmap = matplotlib.colormaps[cmap_name].copy()
        cmap.set_bad("#101820")
        im = ax.imshow(
            mach,
            extent=extent,
            origin="upper",
            cmap=cmap,
            vmin=0.0,
            vmax=4.0,
            aspect="equal",
        )
        ax.set_title(titulo, color="#dbe4ee", fontsize=11, pad=6)
        ax.set_xlim(0, 164.96)
        ax.set_ylim(-35, 35)
        ax.tick_params(colors="#9aa7b4", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#4a5568")
        cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.03)
        cbar.ax.tick_params(colors="#cbd5e0", labelsize=7)

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.93])
    out = os.path.join(HERE, "hoja_colormaps_t5.png")
    fig.savefig(out, facecolor=fig.get_facecolor(), dpi=130)
    plt.close(fig)
    print("ok", out)
    if "--no-open" not in sys.argv:
        os.startfile(out)


if __name__ == "__main__":
    main()
