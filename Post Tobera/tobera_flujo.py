"""tobera_flujo.py — física cuasi-1D isentrópica y geometría del campo de flujo
para la tobera campana Rao de TECSPACE.

Sin dependencias fuera de numpy (va dentro de bpy, donde no hay scipy ni matplotlib).
Unidades: mm para la geometría, adimensional para el campo.

Modelo: flujo compresible isentrópico cuasi-1D, gamma = 1.4 (aire).
Bernoulli NO se usa: solo es válido para M < 0.3 y aquí el flujo va de M = 0.20 a M = 2.40.
"""
import os, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ASSET_DIR = os.path.join(HERE, "kit_tobera", "escena")
G = 1.4  # gamma, aire

# ---------------------------------------------------------------- relaciones
def area_ratio(M, g=G):
    """A/A* para un Mach dado."""
    return (1.0 / M) * ((2.0 / (g + 1.0)) * (1.0 + (g - 1.0) / 2.0 * M * M)) ** ((g + 1.0) / (2.0 * (g - 1.0)))

def mach_de_area(ar, supersonico, g=G, tol=1e-12):
    """Invierte A/A* por biseccion. Rama subsonica antes de la garganta, supersonica despues."""
    if ar <= 1.0 + 1e-14:
        return 1.0
    a, b = (1.0, 60.0) if supersonico else (1e-7, 1.0)
    fa = area_ratio(max(a, 1e-7), g) - ar
    for _ in range(200):
        m = 0.5 * (a + b)
        fm = area_ratio(max(m, 1e-7), g) - ar
        if fa * fm <= 0.0:
            b = m
        else:
            a, fa = m, fm
        if b - a < tol:
            break
    return 0.5 * (a + b)

def isentropicas(M, g=G):
    """Devuelve (T/T0, p/p0, rho/rho0)."""
    M = np.asarray(M, float)
    T = 1.0 / (1.0 + (g - 1.0) / 2.0 * M * M)
    p = T ** (g / (g - 1.0))
    rho = T ** (1.0 / (g - 1.0))
    return T, p, rho

def velocidad(M, T0=300.0, g=G, R=287.05):
    """Velocidad local [m/s] para una temperatura de estancamiento T0 [K]."""
    T, _, _ = isentropicas(M, g)
    return np.asarray(M, float) * np.sqrt(g * R * T * T0)

# ---------------------------------------------------------------- perfil
def perfil(csv=None):
    """Contorno interior exacto: z [mm], radio [mm]."""
    csv = csv or os.path.join(ASSET_DIR, "perfil_campana_Rao_mm.csv")
    d = np.loadtxt(csv, delimiter=",", skiprows=1)
    return d[:, 0].copy(), d[:, 1].copy()

def remuestrear(z, r, n=320):
    """Remuestrea el contorno en n estaciones, forzando un nodo exacto en la garganta."""
    zt = float(z[np.argmin(r)])
    zz = np.unique(np.concatenate([np.linspace(z[0], z[-1], n), [zt]]))
    rr = np.interp(zz, z, r)
    return zz, rr

def campo_1d(z, r, g=G):
    """Mach en cada estacion a partir de A/A* = (r/rt)^2. Rama subsonica antes de la garganta."""
    rt = float(np.min(r))
    it = int(np.argmin(r))
    ar = (r / rt) ** 2
    M = np.empty_like(ar)
    for i, a in enumerate(ar):
        M[i] = mach_de_area(float(a), supersonico=(i > it))
    M[it] = 1.0
    return M, rt, it

# ---------------------------------------------------------------- colormaps
LUT = {
    "inferno": [
        (0.00011, 0.00004, 0.00107),
        (0.00108, 0.00087, 0.00620),
        (0.00327, 0.00218, 0.01763),
        (0.00745, 0.00336, 0.03807),
        (0.01518, 0.00370, 0.06876),
        (0.02817, 0.00312, 0.10347),
        (0.04631, 0.00283, 0.13033),
        (0.06875, 0.00356, 0.14631),
        (0.09549, 0.00514, 0.15443),
        (0.12696, 0.00731, 0.15727),
        (0.16360, 0.00992, 0.15610),
        (0.20583, 0.01290, 0.15149),
        (0.25389, 0.01628, 0.14371),
        (0.30784, 0.02020, 0.13307),
        (0.36742, 0.02489, 0.11998),
        (0.43200, 0.03074, 0.10507),
        (0.50050, 0.03828, 0.08912),
        (0.57133, 0.04825, 0.07300),
        (0.64247, 0.06155, 0.05755),
        (0.71156, 0.07927, 0.04345),
        (0.77619, 0.10252, 0.03114),
        (0.83414, 0.13242, 0.02082),
        (0.88357, 0.16999, 0.01256),
        (0.92308, 0.21613, 0.00643),
        (0.95161, 0.27164, 0.00270),
        (0.96834, 0.33724, 0.00198),
        (0.97264, 0.41357, 0.00545),
        (0.96415, 0.50111, 0.01523),
        (0.94327, 0.59992, 0.03511),
        (0.91276, 0.70883, 0.07226),
        (0.88490, 0.82228, 0.14047),
        (0.89966, 0.92417, 0.25332),
        (0.97373, 0.99628, 0.37352),
    ],
    "magma": [
        (0.00011, 0.00004, 0.00107),
        (0.00106, 0.00091, 0.00583),
        (0.00307, 0.00241, 0.01603),
        (0.00648, 0.00412, 0.03394),
        (0.01218, 0.00548, 0.06227),
        (0.02174, 0.00579, 0.10209),
        (0.03687, 0.00510, 0.14631),
        (0.05728, 0.00492, 0.18041),
        (0.08176, 0.00618, 0.20076),
        (0.11028, 0.00858, 0.21216),
        (0.14341, 0.01172, 0.21838),
        (0.18181, 0.01530, 0.22119),
        (0.22611, 0.01919, 0.22119),
        (0.27691, 0.02332, 0.21841),
        (0.33467, 0.02772, 0.21269),
        (0.39964, 0.03251, 0.20385),
        (0.47168, 0.03797, 0.19188),
        (0.55004, 0.04459, 0.17700),
        (0.63289, 0.05327, 0.15987),
        (0.71677, 0.06544, 0.14173),
        (0.79591, 0.08333, 0.12471),
        (0.86309, 0.10960, 0.11189),
        (0.91345, 0.14607, 0.10631),
        (0.94779, 0.19269, 0.10931),
        (0.97001, 0.24847, 0.12074),
        (0.98367, 0.31262, 0.14019),
        (0.99114, 0.38481, 0.16759),
        (0.99393, 0.46505, 0.20324),
        (0.99296, 0.55356, 0.24777),
        (0.98896, 0.65070, 0.30211),
        (0.98289, 0.75676, 0.36737),
        (0.97613, 0.87198, 0.44446),
        (0.97080, 0.98063, 0.52175),
    ],
    "turbo": [
        (0.03006, 0.00619, 0.04403),
        (0.04144, 0.02286, 0.17142),
        (0.05131, 0.05183, 0.35936),
        (0.05845, 0.09363, 0.57130),
        (0.06204, 0.14820, 0.77017),
        (0.06166, 0.21511, 0.92426),
        (0.05440, 0.29523, 0.99718),
        (0.03758, 0.39162, 0.95420),
        (0.02160, 0.50023, 0.83380),
        (0.01193, 0.61352, 0.68339),
        (0.00892, 0.72094, 0.54189),
        (0.01344, 0.81123, 0.42914),
        (0.03205, 0.88790, 0.31235),
        (0.07580, 0.94841, 0.20478),
        (0.15318, 0.98683, 0.12310),
        (0.25972, 0.99789, 0.07118),
        (0.37185, 0.97738, 0.04454),
        (0.48585, 0.92157, 0.03513),
        (0.61188, 0.83681, 0.03455),
        (0.73942, 0.73441, 0.03816),
        (0.85432, 0.62499, 0.04203),
        (0.94018, 0.51758, 0.04156),
        (0.98447, 0.41196, 0.03420),
        (0.99077, 0.30362, 0.02425),
        (0.96310, 0.20754, 0.01503),
        (0.90712, 0.13257, 0.00830),
        (0.82971, 0.08083, 0.00438),
        (0.73736, 0.04900, 0.00255),
        (0.63144, 0.02851, 0.00140),
        (0.51657, 0.01552, 0.00066),
        (0.39907, 0.00776, 0.00033),
        (0.28577, 0.00348, 0.00041),
        (0.19564, 0.00123, 0.00082),
    ],
}

def color(nombre, t):
    """Color lineal (r,g,b) del mapa perceptual para t en [0,1]. Las LUT ya estan
    convertidas de sRGB a lineal, que es lo que espera Blender en Base Color / Emission."""
    tab = LUT[nombre]
    n = len(tab) - 1
    t = min(max(float(t), 0.0), 1.0) * n
    i = int(math.floor(t))
    i = min(i, n - 1)
    f = t - i
    a, b = tab[i], tab[i + 1]
    return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]))

def normaliza(v, vmin, vmax):
    return (np.asarray(v, float) - vmin) / (vmax - vmin)

# ---------------------------------------------------------------- geometria del campo
def malla(z, r, val, nr=49, inset=0.05, lado=0):
    """Lamina del canal en el plano de corte, recortada por el contorno interior.

    z, r : contorno (mm). val : valor del campo en cada estacion (cuasi-1D, constante en el radio).
    lado : 0 canal completo (-r..+r), +1 mitad superior, -1 mitad inferior.
    Devuelve (uv, caras, t) con uv = [(u, v)] en mm y t = valor por vertice.
    """
    rr = np.maximum(np.asarray(r, float) - inset, 1e-6)
    if lado == 0:
        eta = np.linspace(-1.0, 1.0, nr)
    elif lado > 0:
        eta = np.linspace(0.0, 1.0, nr)
    else:
        eta = np.linspace(-1.0, 0.0, nr)
    nz = len(z)
    uv, t = [], []
    for i in range(nz):
        for e in eta:
            uv.append((float(z[i]), float(e * rr[i])))
            t.append(float(val[i]))
    caras = []
    for i in range(nz - 1):
        for j in range(len(eta) - 1):
            a = i * len(eta) + j
            caras.append((a, a + 1, a + len(eta) + 1, a + len(eta)))
    return uv, caras, t

def lineas_corriente(z, r, n=7, inset=0.05):
    """Lineas de corriente consistentes con el modelo cuasi-1D: con rho*u uniforme en
    cada seccion, la funcion de corriente cumple psi ~ (r/R)^2, asi que cada linea es
    r = c * R(z) con c = sqrt(k/n). Caudales iguales entre lineas consecutivas."""
    rr = np.maximum(np.asarray(r, float) - inset, 1e-6)
    out = []
    for k in range(1, n + 1):
        c = math.sqrt(k / float(n)) * 0.96
        out.append([(float(z[i]), float(c * rr[i])) for i in range(len(z))])
        out.append([(float(z[i]), float(-c * rr[i])) for i in range(len(z))])
    return out

def barra(u0, u1, v0, v1, n=64):
    """Rectangulo para la barra de color: (uv, caras, t) con t = 0..1 de izquierda a derecha."""
    uv, t, caras = [], [], []
    for i in range(n + 1):
        f = i / float(n)
        u = u0 + f * (u1 - u0)
        uv += [(u, v0), (u, v1)]
        t += [f, f]
    for i in range(n):
        a = 2 * i
        caras.append((a, a + 2, a + 3, a + 1))
    return uv, caras, t

def curva(x, y, u0, u1, v0, v1, xmin, xmax, ymin, ymax):
    """Mapea datos (x, y) a coordenadas del plano de corte dentro del marco dado."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    uu = u0 + (u1 - u0) * (x - xmin) / (xmax - xmin)
    vv = v0 + (v1 - v0) * (np.clip(y, ymin, ymax) - ymin) / (ymax - ymin)
    return [(float(a), float(b)) for a, b in zip(uu, vv)]

# ---------------------------------------------------------------- control
def verificar(verbose=True):
    """Chequeo numerico obligatorio antes de renderizar."""
    z, r = perfil()
    z, r = remuestrear(z, r)
    M, rt, it = campo_1d(z, r)
    T, p, rho = isentropicas(M)
    ok = (abs(M[it] - 1.0) < 1e-6 and abs(M[-1] - 2.40) < 5e-4 and abs(p[-1] - 0.0684) < 5e-5)
    if verbose:
        print("--- verificacion cuasi-1D isentropica (gamma = %.1f) ---" % G)
        print("  garganta  z = %.4f mm   A/A* = %.6f   M = %.6f" % (z[it], (r[it] / rt) ** 2, M[it]))
        print("  camara    M = %.4f  T/T0 = %.4f  p/p0 = %.4f" % (M[0], T[0], p[0]))
        print("  salida    M = %.4f  T/T0 = %.4f  p/p0 = %.4f  rho/rho0 = %.4f" % (M[-1], T[-1], p[-1], rho[-1]))
        print("  ue (T0 = 300 K) = %.1f m/s" % velocidad(M[-1]))
        print("  resultado:", "OK" if ok else "FUERA DE TOLERANCIA")
    if not ok:
        raise SystemExit("verificacion fallida")
    return z, r, M, T, p, rho, it

if __name__ == "__main__":
    verificar()
