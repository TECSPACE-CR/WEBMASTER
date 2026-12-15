"""vis2_presion_temperatura.py — Sección partida: arriba p/p0, abajo T/T0.
Modelo: isentrópico cuasi-1D, gamma = 1.4. NO es CFD.

Uso:  python vis2_presion_temperatura.py 256 vis2_p_T.png
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import escena_base as B
import tobera_flujo as F

SAMPLES, OUT = B.args("vis2_p_T.png")
MAPA_P, MAPA_T, EMIT = "magma", "turbo", 2.2
PMIN, PMAX = 0.0, 1.0
TMIN, TMAX = 0.40, 1.00
GLOW = False

z, r, M, T, p, rho, it = F.verificar()
zt = float(z[it])

B.iniciar()

# mitad superior: presión
uv, caras, val = F.malla(z, r, p, nr=33, lado=+1)
B.malla_color(uv, caras, [F.color(MAPA_P, (v - PMIN) / (PMAX - PMIN)) for v in val],
              y=B.Y_CAMPO, fuerza=EMIT, nombre="Presion", glow=GLOW)

# mitad inferior: temperatura
uv, caras, val = F.malla(z, r, T, nr=33, lado=-1)
B.malla_color(uv, caras, [F.color(MAPA_T, (v - TMIN) / (TMAX - TMIN)) for v in val],
              y=B.Y_CAMPO, fuerza=EMIT, nombre="Temperatura", glow=GLOW)

# eje de simetría y etiquetas dentro del canal
B.punteada([(0.4, 0.0), (B.L - 0.4, 0.0)], y=B.Y_LINEAS, lw=0.05, paso=1.0)
oscuro = B.emisivo("Oscuro", (0.012, 0.008, 0.016), 1.0)
B.text("p / p0", 3.5, 11.2, size=B.TXT_LABEL, y=B.Y_SONICA, align='LEFT', mat=oscuro)
B.text("T / T0", 3.5, -11.2, size=B.TXT_LABEL, y=B.Y_SONICA, align='LEFT')
B.text("0.973", 13.0, 11.2, size=B.TXT_TICK, y=B.Y_SONICA, align='LEFT', mat=oscuro)
B.text("0.992", 13.0, -11.2, size=B.TXT_TICK, y=B.Y_SONICA, align='LEFT')
B.text("0.068", B.L - 7.5, 7.8, size=B.TXT_TICK, y=B.Y_SONICA)
B.text("0.465", B.L - 7.5, -7.8, size=B.TXT_TICK, y=B.Y_SONICA)
B.polyline([(zt, -1.6), (zt, 1.6)], y=B.Y_SONICA, lw=0.07)
B.text("garganta", zt - 2.8, 5.2, size=B.TXT_TICK, y=B.Y_SONICA)

# ------------------------------------------------------- dos barras de color
def barra_doble(u0, u1, mapa, vmin, vmax, ticks, titulo):
    v0, v1 = B.top + 8.5, B.top + 12.0
    uvb, cb, tb = F.barra(u0, u1, v0, v1, n=64)
    B.malla_color(uvb, cb, [F.color(mapa, t) for t in tb], y=B.Y, fuerza=3.0, nombre="B" + titulo)
    B.polyline([(u0, v0), (u1, v0), (u1, v1), (u0, v1)], cerrada=True, lw=0.05)
    for t in ticks:
        u = u0 + (u1 - u0) * (t - vmin) / (vmax - vmin)
        B.polyline([(u, v0), (u, v0 - 0.9)], lw=0.05)
        B.text(f"{t:g}", u, v0 - 2.6, size=B.TXT_TICK)
    B.text(titulo, (u0 + u1) / 2, v1 + 2.5, size=B.TXT_TITULO)

barra_doble(1.0, B.L / 2 - 2.0, MAPA_P, PMIN, PMAX, [0, 0.5, 1.0], "p / p0")
barra_doble(B.L / 2 + 2.0, B.L - 1.0, MAPA_T, TMIN, TMAX, [0.4, 0.7, 1.0], "T / T0")

B.logos()

B.escena()
B.render(OUT, SAMPLES)
