"""vis3_graficas.py — M(x), p/p0(x) y T/T0(x) dibujadas en el plano de corte, con el
mismo eje x que la pieza. El panel va ARRIBA de la tobera, no abajo: el piso de la
escena está en v = -35.3 mm locales y no deja altura utilizable bajo las cotas.
Modelo: isentrópico cuasi-1D, gamma = 1.4. NO es CFD.

Uso:  python vis3_graficas.py 256 vis3_graficas.png
"""
import escena_base as B
import tobera_flujo as F

SAMPLES, OUT = B.args("vis3_graficas.png")

z, r, M, T, p, rho, it = F.verificar()
zt = float(z[it])

B.iniciar()

# marco del panel, en milímetros del modelo
V0, V1 = B.top + 3.5, B.top + 17.0      # 0 y 1 del eje vertical normalizado
U0, U1 = 0.0, B.L                        # mismo eje x que la pieza

ambar = B.emisivo("Ambar", (1.00, 0.72, 0.35), 3.5)
cian = B.emisivo("Cian", (0.55, 0.80, 1.00), 3.5)

# ejes
B.polyline([(U0, V0), (U1, V0)], lw=0.05)
B.polyline([(U0, V0), (U0, V1)], lw=0.05)
for val, et in ((0.0, "0"), (0.5, "0.5"), (1.0, "1")):
    v = V0 + (V1 - V0) * val
    B.polyline([(U0 - 0.9, v), (U0, v)], lw=0.05)
    B.text(et, U0 - 2.0, v, size=1.5, align='RIGHT')

# línea de la garganta, del panel hasta la pieza
B.punteada([(zt, V1), (zt, B.rt + B.w + 0.6)], lw=0.05, paso=1.1)
B.text("garganta  ·  M = 1", zt, V0 - 2.4, size=1.5)

# curvas
def traza(y, mat, etiqueta, ev):
    pts = F.curva(z, y, U0, U1, V0, V1, U0, U1, 0.0, 1.0)
    B.polyline(pts, mat=mat, lw=0.10)
    B.text(etiqueta, U1 + 1.6, V0 + (V1 - V0) * ev, size=1.6, align='LEFT', mat=mat)

traza(M / 2.4, None, "M / 2.4", 1.0)
traza(p, ambar, "p / p0", p[-1])
traza(T, cian, "T / T0", T[-1])

# valores de salida
B.text("M = 2.40", U1 + 1.6, V1 - 2.2, size=1.4, align='LEFT')
B.text("0.068", U1 + 1.6, V0 + (V1 - V0) * p[-1] - 1.9, size=1.4, align='LEFT', mat=ambar)
B.text("0.465", U1 + 1.6, V0 + (V1 - V0) * T[-1] - 1.9, size=1.4, align='LEFT', mat=cian)

B.cotas_simples()
B.logos()
B.nota("modelo isentrópico cuasi-1D, γ = 1.4 (aire)   ·   ue = 568 m/s con T0 = 300 K")

B.escena()
B.render(OUT, SAMPLES)
