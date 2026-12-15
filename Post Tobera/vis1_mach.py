"""vis1_mach.py — Contorno de Mach en la sección, línea sónica y líneas de corriente.
Modelo: isentrópico cuasi-1D, gamma = 1.4. NO es CFD.

Uso:  python vis1_mach.py 256 vis1_mach.png
Requiere en la misma carpeta: escena_base.py, tobera_flujo.py, dims.json,
media_tobera.ply, perfil_campana_Rao_mm.csv, logo_tecspace.png, logo_aess.png
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import escena_base as B
import tobera_flujo as F

SAMPLES, OUT = B.args("vis1_mach.png")
MAPA, MMAX, EMIT = "inferno", 2.4, 2.2
GLOW = False  # True deja que la lámina ilumine el cobre (más dramático, cambia el cobre)

# ------------------------------------------------------- física (y verificación obligatoria)
z, r, M, T, p, rho, it = F.verificar()
zt = float(z[it])

# ------------------------------------------------------- escena
B.iniciar()

# lámina del campo, recortada exactamente por el contorno interior
uv, caras, val = F.malla(z, r, M, nr=49, lado=0)
cols = [F.color(MAPA, v / MMAX) for v in val]
B.malla_color(uv, caras, cols, y=B.Y_CAMPO, fuerza=EMIT, nombre="Mach", glow=GLOW)

# líneas de corriente (caudales iguales entre líneas, consistente con el cuasi-1D)
for L_ in F.lineas_corriente(z, r, n=6):
    B.polyline(L_, y=B.Y_LINEAS, lw=0.045)

# línea sónica y etiquetas dentro del canal
rt = float(min(r))
B.polyline([(zt, -rt + 0.1), (zt, rt - 0.1)], y=B.Y_SONICA, lw=0.11)
B.text("M = 1", zt - 2.6, 0.0, rot=math.pi / 2, size=B.TXT_LABEL, y=B.Y_SONICA)
B.text("M = 0.20", 7.0, 0.0, rot=math.pi / 2, size=B.TXT_LABEL, y=B.Y_SONICA)
B.text("M = 2.40", B.L + 2.8, 0.0, rot=math.pi / 2, size=B.TXT_LABEL)

# ------------------------------------------------------- barra de color
bu0, bu1, bv0, bv1 = 2.0, B.L - 2.0, B.top + 8.5, B.top + 12.0
uvb, cb, tb = F.barra(bu0, bu1, bv0, bv1, n=80)
B.malla_color(uvb, cb, [F.color(MAPA, t) for t in tb], y=B.Y, fuerza=3.0, nombre="Barra")
B.polyline([(bu0, bv0), (bu1, bv0), (bu1, bv1), (bu0, bv1)], cerrada=True, lw=0.05)
for m in (0.0, 0.5, 1.0, 1.5, 2.0, 2.4):
    u = bu0 + (bu1 - bu0) * m / MMAX
    B.polyline([(u, bv0), (u, bv0 - 0.9)], lw=0.05)
    B.text(f"{m:.1f}", u, bv0 - 2.6, size=B.TXT_TICK)
B.text("Mach", (bu0 + bu1) / 2, bv1 + 2.5, size=B.TXT_TITULO)

# ------------------------------------------------------- logos
B.logos()

B.escena()
B.render(OUT, SAMPLES)
