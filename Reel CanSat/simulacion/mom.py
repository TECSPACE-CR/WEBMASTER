"""Método de momentos de hilo fino (Galerkin, funciones triangulares, núcleo reducido) en espacio libre. Unidades SI."""
import numpy as np

C0, MU, EPS = 299792458.0, 4e-7 * np.pi, 8.8541878128e-12
SIGMA = 5.8e7                                    # cobre
GX, GW = np.polynomial.legendre.leggauss(4)
GX, GW = (GX + 1) / 2, GW / 2                    # en [0, 1]


class Hilos:
    """nodos (N,3), tramos (M,2) y radio por tramo; `fuente` = (tramo, nodo) donde se conecta el generador."""

    def __init__(self, nodos, tramos, radios, fuente):
        self.n, self.t, self.a = np.asarray(nodos, float), np.asarray(tramos, int), np.asarray(radios, float)
        self.p, q = self.n[self.t[:, 0]], self.n[self.t[:, 1]]
        self.L = np.linalg.norm(q - self.p, axis=1)
        self.u = (q - self.p) / self.L[:, None]
        # base: en un nodo con g tramos, g-1 funciones que emparejan el primero con cada uno de los demás
        self.base = []                           # ((tramo, extremo, signo), (tramo, extremo, signo))
        for k in range(len(self.n)):
            r = [(s, int(self.t[s, 1] == k)) for s in range(len(self.t)) if k in self.t[s]]
            r.sort(key=lambda x: (x[0] == fuente[0] and k == fuente[1]))   # el de la fuente, el último
            for s, e in r[1:]:
                (s0, e0) = r[0]
                self.base.append(((s0, e0, 1 if e0 else -1), (s, e, -1 if e else 1)))   # entra por r[0], sale por s
                if s == fuente[0] and k == fuente[1]:
                    self.gen = len(self.base) - 1
        # matriz tramo-extremo → base: corriente en cada extremo (sentido p→q)
        self.B = np.zeros((2 * len(self.t), len(self.base)))
        for j, par in enumerate(self.base):
            for s, e, sg in par:
                self.B[2 * s + e, j] += sg
        self._estatico()

    def _estatico(self):
        """Integrales de 1/R y s/R de cada tramo fuente en los puntos de cada tramo de observación (exactas)."""
        self.obs = self.p[:, None] + self.u[:, None] * self.L[:, None, None] * GX[None, :, None]       # (M,4,3)
        d = self.obs.reshape(-1, 3)[:, None] - self.p[None]
        z = np.einsum("ijk,jk->ij", d, self.u)
        a2 = (np.repeat(self.a, 4)[:, None] ** 2 + self.a[None] ** 2) / 2
        rho2 = np.maximum((d ** 2).sum(-1) - z ** 2, 0) + a2
        r0, r1 = np.sqrt(z ** 2 + rho2), np.sqrt((self.L - z) ** 2 + rho2)
        self.I0 = np.arcsinh((self.L - z) / np.sqrt(rho2)) + np.arcsinh(z / np.sqrt(rho2))
        self.I1 = (r1 - r0 + z * self.I0) / self.L                       # ∫ (s/L)/R ds
        s = self.L[:, None] * GX[None]
        self.R = np.sqrt((z[:, :, None] - s[None]) ** 2 + rho2[:, :, None])
        self.uu = self.u @ self.u.T

    def resuelve(self, f, perdidas=True):
        """Corrientes con 1 V en la fuente: devuelve la impedancia y la corriente en los extremos de cada tramo."""
        w = 2 * np.pi * f
        k, M = w / C0, len(self.t)
        g = (np.exp(-1j * k * self.R) - 1) / self.R * self.L[None, :, None]
        P0 = self.I0 + g @ GW
        P1 = self.I1 + g @ (GW * GX)
        forma = lambda P: P.reshape(M, 4, M)
        P0, P1 = forma(P0), forma(P1)
        h = [1 - GX, GX]                         # corriente en p (0) y en q (1)
        fuentes = [P0 - P1, P1]
        Z = np.zeros((2 * M, 2 * M), complex)
        carga = np.einsum("i,mij->mj", GW, P0) / (4 * np.pi * EPS * 1j * w)      # potencial medio por (dI/ds)
        for i in (0, 1):
            for j in (0, 1):
                A = np.einsum("i,mij->mj", GW * h[i], fuentes[j]) * self.L[:, None]
                Z[i::2, j::2] = 1j * w * MU / (4 * np.pi) * A * self.uu + (1 if i == j else -1) * carga / self.L[None]
        if perdidas:                             # efecto piel en el hilo
            Rs = np.sqrt(w * MU / (2 * SIGMA)) / (2 * np.pi * self.a) * self.L
            for i in (0, 1):
                for j in (0, 1):
                    Z[2 * np.arange(M) + i, 2 * np.arange(M) + j] += Rs * (1 / 3 if i == j else 1 / 6)
        V = np.zeros(self.B.shape[1], complex)
        V[self.gen] = 1
        x = np.linalg.solve(self.B.T @ Z @ self.B, V)
        return 1 / x[self.gen], self.B @ x

    def campo_lejano(self, f, I, dirs):
        """r·E(dir) sin el factor de fase, para direcciones unitarias (K,3)."""
        w = 2 * np.pi * f
        k = w / C0
        pts = self.obs.reshape(-1, 3)
        Iq = (I[0::2, None] * (1 - GX) + I[1::2, None] * GX) * GW * self.L[:, None]
        J = (Iq[:, :, None] * self.u[:, None]).reshape(-1, 3)
        N = np.exp(1j * k * dirs @ pts.T) @ J
        N -= (N * dirs).sum(1)[:, None] * dirs
        return -1j * w * MU / (4 * np.pi) * N

    def campo(self, f, I, pts):
        """E complejo (V/m) en puntos (K,3) fuera de los hilos: dipolos elementales con su campo cercano."""
        k = 2 * np.pi * f / C0
        src = self.obs.reshape(-1, 3)
        Iq = (I[0::2, None] * (1 - GX) + I[1::2, None] * GX) * GW * self.L[:, None]
        J = (Iq[:, :, None] * self.u[:, None]).reshape(-1, 3)
        E = np.zeros((len(pts), 3), complex)
        for a in range(0, len(pts), 2000):
            d = pts[a:a + 2000, None] - src[None]
            R = np.linalg.norm(d, axis=2)
            n = d / R[..., None]
            Jn = np.einsum("ijk,jk->ij", n, J)
            x = 1 / (1j * k * R)
            g = -1j * k * np.sqrt(MU / EPS) * np.exp(-1j * k * R) / (4 * np.pi * R)
            E[a:a + 2000] = np.einsum("ij,jk->ik", g * (1 + x + x ** 2), J) \
                - np.einsum("ij,ijk->ik", g * (1 + 3 * x + 3 * x ** 2) * Jn, n)
        return E


def esfera(nt=37, nf=72):
    t, f = np.linspace(0, np.pi, nt), np.linspace(0, 2 * np.pi, nf + 1)
    T, F = np.meshgrid(t, f, indexing="ij")
    return T, F, np.stack([np.sin(T) * np.cos(F), np.sin(T) * np.sin(F), np.cos(T)], -1)


def ganancia(h, f, Z, I, nt=37, nf=72):
    """Ganancia (lineal, sin desadaptación) en la esfera y eficiencia de radiación."""
    T, F, D = esfera(nt, nf)
    E = h.campo_lejano(f, I, D.reshape(-1, 3))
    U = ((np.abs(E) ** 2).sum(1) / (2 * np.sqrt(MU / EPS))).reshape(T.shape)
    Pent = 0.5 * (1 / Z).real
    Prad = np.trapezoid(np.trapezoid(U * np.sin(T), F[0], axis=1), T[:, 0])
    return T, F, 4 * np.pi * U / Pent, Prad / Pent


if __name__ == "__main__":                       # validación: dipolo de media onda y conservación de la potencia
    f = C0
    for n in (20, 40, 60):
        z = np.linspace(-0.25, 0.25, n + 1)
        h = Hilos(np.c_[0 * z, 0 * z, z], np.c_[np.arange(n), np.arange(1, n + 1)], np.full(n, 1e-4), (n // 2, n // 2))
        Z, I = h.resuelve(f, perdidas=False)
        _, _, G, ef = ganancia(h, f, Z, I, 91, 24)
        print(f"dipolo λ/2, {n} tramos: Z = {Z:.1f} Ω (teoría ≈ 73+j42) · {10 * np.log10(G.max()):.2f} dBi (2,15) · Prad/Pent = {ef:.3f}")
