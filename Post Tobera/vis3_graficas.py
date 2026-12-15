"""vis3_graficas.py — M(x), p/p0(x) y T/T0(x) dibujadas en el plano de corte, con el
mismo eje x que la pieza. El panel va ARRIBA de la tobera, no abajo: el piso de la
escena está en v = -35.3 mm locales y no deja altura utilizable bajo las cotas.
Modelo: isentrópico cuasi-1D, gamma = 1.4. NO es CFD.

Uso:  python vis3_graficas.py 256 vis3_graficas.png
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import escena_base as B
import tobera_flujo as F

SAMPLES, OUT = B.args("vis3_graficas.png")

z, r, M, T, p, rho, it = F.verificar()
zt = float(z[it])

B.iniciar()

# marco del panel más cuadrado, en milímetros del modelo
V0, V1 = B.top + 3.5, B.top + 28.5      # 0 y 1 del eje vertical normalizado (alto 25 mm)
U0, U1 = 0.0, B.L                        # mismo eje x que la pieza

ambar = B.emisivo("Ambar", (1.00, 0.65, 0.18), 3.5)
cian = B.emisivo("Cian", (0.40, 0.85, 1.00), 3.5)

# título compacto del gráfico
B.text("Flujo cuasi-1D", (U0 + U1) / 2, V1 + 2.6, size=B.TXT_TITULO)

# ejes
B.polyline([(U0, V0), (U1, V0)], lw=0.06)
B.polyline([(U0, V0), (U0, V1)], lw=0.06)
for val, et in ((0.0, "0"), (0.5, "0.5"), (1.0, "1")):
    v = V0 + (V1 - V0) * val
    B.polyline([(U0 - 1.0, v), (U0, v)], lw=0.06)
    B.text(et, U0 - 2.2, v, size=B.TXT_TICK, align='RIGHT')

# línea de la garganta, del panel hasta la pieza
B.punteada([(zt, V1), (zt, B.rt + B.w + 0.6)], lw=0.055, paso=1.1)
B.text("garganta · M = 1", zt, V0 - 2.4, size=B.TXT_TICK)

# curvas con estilo distinto: sólida (M/2.4), discontinua (T/T0), punteada (p/p0)
def traza(y, mat, etiqueta, ev, estilo="solida"):
    pts = F.curva(z, y, U0, U1, V0, V1, U0, U1, 0.0, 1.0)
    if estilo == "solida":
        B.polyline(pts, mat=mat, lw=0.14)
    elif estilo == "guiones":
        B.curva_estilizada(pts, mat=mat, lw=0.13, trazo=1.8, hueco=1.0)
    elif estilo == "punteada":
        B.curva_estilizada(pts, mat=mat, lw=0.16, trazo=0.55, hueco=0.70)
    B.text(etiqueta, U1 + 1.8, V0 + (V1 - V0) * ev, size=B.TXT_LABEL, align='LEFT', mat=mat)

traza(M / 2.4, None, "M / 2.4", 1.0, estilo="solida")
traza(T, cian, "T / T0", T[-1], estilo="guiones")
traza(p, ambar, "p / p0", p[-1], estilo="punteada")

# valores de salida
B.text("M = 2.40", U1 + 1.8, V1 - 2.7, size=B.TXT_TICK, align='LEFT')
B.text("0.465", U1 + 1.8, V0 + (V1 - V0) * T[-1] - 2.7, size=B.TXT_TICK, align='LEFT', mat=cian)
B.text("0.068", U1 + 1.8, V0 + (V1 - V0) * p[-1] - 2.7, size=B.TXT_TICK, align='LEFT', mat=ambar)

B.logos(vb=B.top + 34.0)

B.escena()
B.render(OUT, SAMPLES)
