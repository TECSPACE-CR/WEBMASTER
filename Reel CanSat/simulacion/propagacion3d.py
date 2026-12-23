"""Anima la onda de 915 MHz en 3D alrededor del CanSat (campo3d.npz) -> cuadros PNG.  uso: propagacion3d.py carpeta parte partes [un cuadro]
Volumen continuo: rojo = campo hacia arriba, azul = hacia abajo; opacidad proporcional a la amplitud (satura en TOPE).
Se oculta el campo a menos de unos 9 cm, que taparía la pieza."""
import os
import sys
import numpy as np
import pyvista as pv
from matplotlib.colors import ListedColormap
from scipy.ndimage import zoom

salida, parte, partes = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
CUADROS, CICLO, ANCHO, ALTO = 144, 24, 720, 1280
os.makedirs(salida, exist_ok=True)
d = np.load("campo3d.npz")
E, g = d["E"], d["g"] * 1000
E, g = zoom(E[..., 2], 2, order=3), np.linspace(g[0], g[-1], 2 * len(g))   # componente vertical, afinada
x, y, z = np.meshgrid(g, g, g, indexing="ij")
r = np.sqrt(x**2 + y**2 + z**2) + 1e-9
Et = E / (1 + (90 / r) ** 8) * np.clip((495 - r) / 90, 0, 1)      # sin campo cercano; se desvanece en el borde del cubo
TOPE = np.percentile(np.abs(E[(r > 170) & (r < 190)]), 90)       # amplitud que llega a la opacidad máxima
t = np.linspace(-1, 1, 256)
OPACIDAD = 255 * 0.5 * np.abs(t) ** 1.3
ROJO_AZUL = ListedColormap([(0.10, 0.36, 1.0) if v < 0 else (1.0, 0.13, 0.10) for v in t])
malla = pv.ImageData(dimensions=E.shape[:3], spacing=(g[1] - g[0],) * 3, origin=(g[0],) * 3)

m = np.load("../render/build/mecanica_mallas.npz")
COLOR = dict(cuerpo="#4a4f57", bahia="#4a4f57", tapa_frontal="#e8791c", puerta_giratoria="#e8791c", cuna="#25272b", cubierta="#25272b")
p = pv.Plotter(off_screen=True, window_size=(ANCHO, ALTO), lighting="three lights")
p.set_background("#07090d", top="#121722")
for n, c in COLOR.items():
    f = m[f"f_{n}"]
    q = pv.PolyData(m[f"v_{n}"] - [0, 0, 27.6], np.c_[np.full(len(f), 3), f].ravel())
    p.add_mesh(q, color=c, smooth_shading=True, split_sharp_edges=True, specular=0.3)
p.camera.view_angle = 24
p.add_text("Onda de radio de 915 MHz, simulada", position=(46, ALTO - 110), font_size=17, color="#eef0f4", font_file="C:/Windows/Fonts/bahnschrift.ttf")
p.add_text("Frenada unos 900 millones de veces. Antena y materiales supuestos.", position=(46, 60), font_size=10, color="#9aa3b0", font_file="C:/Windows/Fonts/bahnschrift.ttf")
p.add_text("Rojo: campo hacia arriba    Azul: hacia abajo\nMás transparente = más débil", position=(46, ALTO - 190), font_size=11, color="#c3c9d3", font_file="C:/Windows/Fonts/bahnschrift.ttf")
for i in ([int(sys.argv[4])] if len(sys.argv) > 4 else range(parte, CUADROS, partes)):
    s = (Et * np.exp(2j * np.pi * i / CICLO)).real
    malla["s"] = np.clip(s / TOPE, -1, 1).astype("f4").ravel(order="F")
    vol = p.add_volume(malla, scalars="s", cmap=ROJO_AZUL, opacity=OPACIDAD, clim=(-1, 1), name="onda", shade=False, show_scalar_bar=False,
                       opacity_unit_distance=70, mapper="smart")
    giro = 2 * np.pi * i / CUADROS
    ojo = np.array([np.cos(0.95 + giro), np.sin(0.95 + giro), 0.36])
    p.camera.position, p.camera.focal_point, p.camera.up = tuple(ojo * 3650), (0, 0, 0), (0, 0, 1)
    p.camera.clipping_range = (500, 6000)
    p.screenshot(f"{salida}/{i:03d}.png")
