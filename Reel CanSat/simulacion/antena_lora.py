"""Antena de resorte de la OBCC a 915 MHz: hilo + plano de tierra mallado de 44 x 44 mm. Aire (sin FR4 ni PETG).
Ejes de la placa en mm: x, y como en KiCad (y hacia abajo), z hacia arriba."""
import json
import os
import sys
import numpy as np
from mom import Hilos, ganancia

AQUI = os.path.dirname(os.path.abspath(__file__))
F0 = 915e6
R, H, PASO, X, Z0 = 2.35, 0.35, 1.4, -3.6, 1.5   # medidas SUPUESTAS de pcb/lib/antena.py


def modelo(largo=17.0, recta=0.0, pasos=14, placas=(0.0,), malla=5.5):
    """`recta` > 0: hilo vertical de esa longitud en vez del resorte. `placas`: alturas de los planos (el 1.º lleva la antena)."""
    n, t, a = [], [], []

    def nodo(p):
        n.append(p)
        return len(n) - 1

    def tramo(i, j, r):
        t.append((i, j))
        a.append(r)

    xs = [0, 5.6, 11, 16.5, 22, 27.5, 33, 38.5, 44]
    ys = [0, 6, 12, 16.5, 21.05, 25.5, 30, 37, 44]
    for z in placas:
        g = {(i, j): nodo((x, y, z)) for i, x in enumerate(xs) for j, y in enumerate(ys) if not (x < 5.6 and 12 < y < 30)}
        for (i, j), k in g.items():
            for q in ((i + 1, j), (i, j + 1)):
                if q in g:
                    tramo(k, g[q], malla / (2 * np.pi))
        if z == placas[0]:
            tierra = g[1, 4]
        elif len(placas) > 1:                    # bus trasero: une los planos en el borde del zócalo
            for i in (3, 4, 5):
                tramo(previo[i, 8], g[i, 8], 0.8)
        previo = g
    z = placas[0]
    pad = nodo((3, 21.05, z))
    tramo(tierra, pad, 0.4)
    fuente = (len(t) - 1, tierra)
    pie = nodo((3, 21.05, z + Z0))
    tramo(pad, pie, H)
    if recta:
        ult = pie
        for s in np.linspace(0, recta, 24)[1:]:
            k = nodo((3, 21.05, z + Z0 + s)); tramo(ult, k, H); ult = k
    else:
        m = nodo((1, 21.05, z + Z0)); tramo(pie, m, H)
        ult = m
        N = int(round(largo / PASO * pasos))
        for s in range(N + 1):
            f = 2 * np.pi * s / pasos
            k = nodo((X + R * np.cos(f), 21.05 + R * np.sin(f), z + Z0 + s * PASO / pasos)); tramo(ult, k, H); ult = k
    return Hilos(np.array(n) / 1000, t, np.array(a) / 1000, fuente)


def resonancia(h, fs):
    X_ = np.array([h.resuelve(f)[0].imag for f in fs])
    c = np.where((X_[:-1] < 0) & (X_[1:] >= 0))[0]
    return [float(fs[i] - X_[i] * (fs[i + 1] - fs[i]) / (X_[i + 1] - X_[i])) for i in c]


def resumen(nombre, h):
    Z, I = h.resuelve(F0)
    _, _, G, ef = ganancia(h, F0, Z, I)
    des = 1 - abs((Z - 50) / (Z + 50)) ** 2
    d = dict(nombre=nombre, Z=[Z.real, Z.imag], ganancia_dBi=10 * np.log10(G.max()), eficiencia=ef,
             potencia_que_entra=des, realizada_dBi=10 * np.log10(G.max() * des), tramos=len(h.t))
    print(f"{nombre:34s} Z = {Z.real:7.1f} {Z.imag:+8.1f}j Ω · {d['ganancia_dBi']:5.2f} dBi · efic. {ef:4.0%} · entra {des:5.1%} "
          f"· neta {d['realizada_dBi']:6.1f} dBi", flush=True)
    return d


if __name__ == "__main__":
    fs = np.arange(300e6, 1500e6, 40e6)
    r = []
    base = modelo()
    r.append(resumen("resorte actual (17 mm)", base))
    print("  hilo total:", round(1000 * base.L[-round(17 / PASO * 14) - 3:].sum()), "mm; resonancias MHz:", [round(x / 1e6) for x in resonancia(base, fs)], flush=True)
    r.append(resumen("resorte actual, malla más fina", modelo(pasos=20)))
    r.append(resumen("actual + PDS y sensores en el bus", modelo(placas=(0.0, -11.6, 11.6))))
    for mm in (5, 6, 7, 8, 9, 10, 12):
        h = modelo(mm)
        r.append(resumen(f"resorte de {mm} mm", h))
        r[-1]["resonancias"] = resonancia(h, fs)
        print("  resonancias MHz:", [round(x / 1e6) for x in r[-1]["resonancias"]], flush=True)
    for mm in (70, 76, 82):
        r.append(resumen(f"hilo recto de {mm} mm", modelo(recta=mm)))
    json.dump(r, open(os.path.join(AQUI, "resultados.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
