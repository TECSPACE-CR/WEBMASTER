"""Radiación 3D de la antena y campo instantáneo en el plano vertical -> antena_lora.png y campo_lora.npz (para la animación)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from antena_lora import F0, modelo
from mom import ganancia

h = modelo(placas=(0.0, -11.6, 11.6))
Z, I = h.resuelve(F0)
T, F, G, ef = ganancia(h, F0, Z, I, 61, 120)
g = 10 * np.log10(np.maximum(G, 1e-6))

# campo en el plano y = 21 mm (KiCad), centrado en la placa; escalado a 50 mW radiados (+17 dBm)
P = 0.5 * (1 / Z).real * ef
n, L = 200, 0.5
x, z = np.meshgrid(np.linspace(-L, L, n), np.linspace(-L, L, n))
pts = np.stack([x.ravel() + 0.022, np.full(x.size, 0.0211), z.ravel()], 1)
E = (h.campo(F0, I, pts) * np.sqrt(0.05 / P)).reshape(n, n, 3)
np.savez_compressed("campo_lora.npz", E=E.astype("complex64"), x=x[0], z=z[:, 0], theta=T[:, 0], phi=F[0], ganancia_dBi=g.astype("f4"))

plt.rcParams.update({"axes.unicode_minus": False, "font.family": "Bahnschrift", "text.color": "#e8eaee", "axes.labelcolor": "#aab0ba",
                     "xtick.color": "#aab0ba", "ytick.color": "#aab0ba"})
fig = plt.figure(figsize=(15, 7.6), facecolor="#0e1014")
fig.text(0.04, 0.93, "Cómo radia la antena LoRa del CanSat", size=24)
fig.text(0.04, 0.885, "Simulación propia por método de momentos a 915 MHz · antena con medidas supuestas · sin plástico ni FR4 · sin medir", size=12, color="#aab0ba")

ax = fig.add_axes([0.0, 0.02, 0.48, 0.84], projection="3d", facecolor="#0e1014")
r = np.clip(g + 20, 0, None) / 20
c = plt.cm.viridis(np.clip((g + 6) / 8, 0, 1))
X, Y, W = r * np.sin(T) * np.cos(F), -r * np.sin(T) * np.sin(F), r * np.cos(T)
ax.plot_surface(X, Y, W, facecolors=c, rstride=1, cstride=1, alpha=0.55, linewidth=0, antialiased=False, shade=False)
a = np.linspace(0, 2 * np.pi, 40)
A, B = np.meshgrid(a, [-0.13, 0.13])
ax.plot_surface(0.07 * np.cos(A), 0.07 * np.sin(A), B, color="#f4aa3e", shade=True)
ax.set_box_aspect((1, 1, 1)); ax.set_axis_off(); ax.view_init(18, -55)
for f in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
    f(-0.8, 0.8)
fig.text(0.06, 0.05, "Más lejos del centro = más señal en esa dirección", size=12, color="#aab0ba")
m = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(-6, 2))
b = fig.colorbar(m, cax=fig.add_axes([0.455, 0.2, 0.01, 0.45])); b.set_label("Ganancia (dBi)"); b.outline.set_visible(False)

ax = fig.add_axes([0.56, 0.1, 0.37, 0.72], facecolor="#0e1014")
ez = E[..., 2].real
s = np.arcsinh(ez / 1.5)
v = np.arcsinh(40 / 1.5)
im = ax.imshow(s, extent=(-50, 50, -50, 50), origin="lower", cmap="RdBu_r", vmin=-v, vmax=v, interpolation="bicubic")
ax.add_patch(Rectangle((-3.3, -2.76), 6.6, 12.2, fc="none", ec="#0e1014", lw=1.6))
ax.set_xlabel("cm"); ax.set_ylabel("cm"); ax.set_title("La onda saliendo del CanSat (un instante)", size=14, loc="left")
b = fig.colorbar(im, cax=fig.add_axes([0.94, 0.1, 0.01, 0.72]), ticks=np.arcsinh(np.array([-30, -5, -1, 0, 1, 5, 30]) / 1.5))
b.ax.set_yticklabels(["-30", "-5", "-1", "0", "1", "5", "30"]); b.set_label("Campo vertical (V/m), 50 mW radiados"); b.outline.set_visible(False)
fig.savefig("antena_lora.png", dpi=110, facecolor=fig.get_facecolor())
i = np.unravel_index(g.argmax(), g.shape)
print(f"máx {g.max():.2f} dBi en θ={np.degrees(T[i]):.0f}°, horizonte {g[30].min():.1f} a {g[30].max():.1f} dBi, cenit {g[0, 0]:.1f}, nadir {g[-1, 0]:.1f}, efic {ef:.0%}")
