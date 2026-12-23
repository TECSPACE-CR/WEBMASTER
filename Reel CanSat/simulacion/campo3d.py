"""Campo eléctrico complejo en un cubo de 1 m alrededor del CanSat -> campo3d.npz. Lo usan propagacion3d.py y Blender."""
import sys
import numpy as np
from antena_lora import F0, modelo
from mom import ganancia

n = int(sys.argv[1]) if len(sys.argv) > 1 else 56
h = modelo(placas=(0.0, -11.6, 11.6))
Z, I = h.resuelve(F0)
ef = ganancia(h, F0, Z, I)[3]
I = I * np.sqrt(0.05 / (0.5 * (1 / Z).real * ef))          # 50 mW radiados
g = np.linspace(-0.5, 0.5, n)
x, y, z = np.meshgrid(g, g, g, indexing="ij")
p = np.stack([x.ravel() + 0.022, 0.0224 - y.ravel(), z.ravel()], 1)   # ejes del CanSat: V = 22,4 - y de KiCad
E = np.concatenate([h.campo(F0, I, q).astype("complex64") for q in np.array_split(p, len(p) // 600)])
np.savez_compressed("campo3d.npz", E=E.reshape(n, n, n, 3) * np.array([1, -1, 1], "f4"), g=g)
print("campo en", len(p), "puntos")
