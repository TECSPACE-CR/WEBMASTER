"""Banda sonora propia, sintetizada con numpy (sin muestras de terceros): música y efectos sincronizados con las tomas.  mezcla(datos, voz) -> estéreo"""
import os
import numpy as np

SR = 48000
MUSICA = 0.045                                                              # 45 % del nivel de la primera versión (0,10)
rng = np.random.default_rng(1)
t_ = lambda d: np.arange(int(d * SR)) / SR


def filtra(x, f0, f1):
    X, f = np.fft.rfft(x), np.fft.rfftfreq(len(x), 1 / SR)
    X *= 1 / (1 + (f / f1) ** 4) * (f / f0) ** 2 / (1 + (f / f0) ** 2)
    return np.fft.irfft(X, len(x))


def barrido(d=0.5, pico=0.6, f0=300, f1=2200):
    """Silbido de transición: ruido de banda estrecha que sube de f0 a f1."""
    t = t_(d)
    e = np.where(t < d * pico, (t / d / pico) ** 3, ((d - t) / d / (1 - pico)) ** 2)
    base = filtra(rng.normal(size=len(t)), 40, 260)                         # ruido grave llevado a la frecuencia del barrido
    fase = 2 * np.pi * np.cumsum(f0 * (f1 / f0) ** (t / d)) / SR
    return e * base / np.abs(base).max() * np.sin(fase) * 1.6


def golpe(d=0.9, f=52):
    t = t_(d)
    return np.sin(2 * np.pi * (f * t + 90 * 0.04 * (1 - np.exp(-t / 0.04)))) * np.exp(-t / (d / 4)) + 0.25 * filtra(rng.normal(size=len(t)), 80, 900) * np.exp(-t / 0.05)


def tono(f, d, tau, arm=(1, .35, .12)):
    t = t_(d)
    return sum(a * np.sin(2 * np.pi * f * (i + 1) * t) for i, a in enumerate(arm)) * np.exp(-t / tau) * np.minimum(1, t / 0.004)


def viento(d, f=900):
    n = filtra(rng.normal(size=int(d * SR)), 150, f)
    t = t_(d)[:len(n)]
    return n * (0.7 + 0.3 * np.sin(2 * np.pi * 0.9 * t) * np.sin(2 * np.pi * 0.37 * t)) * np.minimum(1, np.minimum(t / 0.15, (d - t) / 0.15))


def helices(d):
    t = t_(d)
    f = 2 * np.pi * np.cumsum(105 + 5 * np.sin(2 * np.pi * .8 * t)) / SR
    return (np.sign(np.sin(f)) * .3 + np.sin(2 * f) * .5 + np.sin(3.02 * f) * .4) * (.8 + .2 * np.sin(2 * np.pi * 21 * t)) * np.minimum(1, np.minimum(t / 0.05, (d - t) / 0.4))


def motor(d):
    t = t_(d)
    f = 2 * np.pi * np.cumsum(330 + 160 * np.minimum(1, t / 0.15)) / SR
    return (np.sign(np.sin(f)) * .35 + filtra(rng.normal(size=len(t)), 900, 3500) * .5) * np.minimum(1, np.minimum(t / 0.03, (d - t) / 0.05))


def mezcla(datos, voz, partes=False):
    ini, T = {}, 0.0
    for n, d in datos["tomas"]:
        ini[n], T = T, T + d
    N = int(T * SR)
    mus, efx = np.zeros((N + SR * 3, 2)), np.zeros((N + SR * 3, 2))

    def pone(pista, x, t, g=1.0, pan=0.0):
        i = max(0, int(t * SR))
        x = x[:len(pista) - i]
        pista[i:i + len(x), 0] += x * g * (1 - max(0, pan))
        pista[i:i + len(x), 1] += x * g * (1 + min(0, pan))
    # música: 120 pulsos por minuto, la menor. Secciones: intriga, ritmo, técnica, caída, suspenso y cierre
    nota = lambda n: 440 * 2 ** ((n - 69) / 12)
    A, B = [(57, 60, 64, 71), (53, 57, 60, 67), (48, 52, 55, 62), (55, 59, 62, 69)], [(50, 53, 57, 64), (53, 57, 60, 67), (57, 60, 64, 71), (52, 56, 59, 62)]
    abre, cierra = ini["t11"], ini["t11"] + 3.95
    zona = lambda t: "intriga" if t < ini["t02"] else "ritmo" if t < ini["t05"] else "tecnica" if t < ini["t09"] else "vuelo" if t < abre else "suspenso" if t < cierra else "cierre"
    arpegios = {"intriga": (0, 2), "ritmo": (0, 1, 2, 3, 2, 1, 2, 1), "tecnica": (0, 3, 1, 3), "vuelo": (0, 1, 2, 3, 0, 2, 1, 3), "suspenso": (0, 0), "cierre": (3, 2, 1, 2, 3, 1, 2, 0)}
    bombo, caja = golpe(0.35, 48), filtra(rng.normal(size=int(.16 * SR)), 900, 3800) * np.exp(-t_(.16) / .035)
    plat = filtra(filtra(rng.normal(size=int(.05 * SR)), 7500, 15000), 7500, 15000) * np.exp(-t_(.05) / .010)
    fin = ini["t13"] + 3.05
    k = 0
    while k * 0.125 < fin:
        t = k * 0.125
        z = zona(t)
        a = (B if z in ("tecnica", "suspenso", "vuelo") else A)[int(t // 2) % 4]
        if k % 16 == 0:
            d = 2.6
            u = t_(d)
            colch = sum(np.sin(2 * np.pi * nota(n - 12) * u * c + 0.6 * np.sin(2 * np.pi * 0.35 * u + n)) for n in a for c in (0.997, 1, 1.004)) * np.minimum(1, np.minimum(u / .5, (d - u) / .6))
            for lado, q in ((-.6, colch), (.6, np.roll(colch, 700))):
                pone(mus, q, t, 0.011, lado)
        paso = {"intriga": 4, "suspenso": 4, "tecnica": 2, "ritmo": 2, "vuelo": 1, "cierre": 1}[z]
        if k % paso == 0:
            j = arpegios[z][(k // paso) % len(arpegios[z])]
            brillo = {"vuelo": .30, "cierre": .35}.get(z, .16)
            pone(mus, tono(nota(a[j] + (12 if z in ("vuelo", "cierre", "tecnica") else 0)), .6, .16, (1, brillo, brillo / 3)), t, 0.050 * (1.25 if k % 4 == 0 else 1), 0.45 * (-1) ** (k // paso))
        if z in ("ritmo", "vuelo", "cierre"):
            if k % 8 in (0, 5) if z == "ritmo" else k % 4 == 0:
                pone(mus, bombo, t, 0.32)
            if k % 8 == 4:
                pone(mus, caja, t, 0.13)
            if k % 2 == 0 or z != "ritmo":
                pone(mus, plat, t, 0.10 if k % 4 == 2 else 0.05, 0.35)
        elif z == "tecnica" and k % 4 == 2:
            pone(mus, tono(1250, .04, .010, (1,)), t, 0.05, -0.4)
        elif z == "suspenso" and k % 8 in (0, 2):                           # latido
            pone(mus, bombo, t, 0.30)
        if z in ("ritmo", "vuelo", "cierre") and k % 8 in (0, 3, 6):
            pone(mus, tono(nota(a[0] - 24), .32, .15, (1, .4, .12)), t, 0.15)
        elif z == "tecnica" and k % 16 == 0:
            pone(mus, tono(nota(a[0] - 24), 1.4, .7, (1, .3)), t, 0.12)
        k += 1
    for n in (45, 57, 60, 64, 71):                                          # acorde final con caída larga
        pone(mus, tono(nota(n), 2.2, .9, (1, .3, .1)), fin, 0.07)
    if os.path.exists("musica.wav"):                                        # música de ACE-Step: niveles según la misión
        import soundfile as sf
        x, sr = sf.read("musica.wav")
        assert sr == SR
        mus[:] = 0
        n = min(len(x), N)
        nivel = np.interp(np.arange(n) / SR, [0, ini["t02"] - .13, ini["t02"] - .12, ini["t02"], ini["t02"] + .01, ini["t05"], ini["t05"] + .4, ini["t09"] - .3, ini["t09"], abre, abre + .3, cierra - .25, cierra - .2, cierra, cierra + .02, T], [.7, .7, 0, 0, 1, 1, .7, .7, 1, 1, .5, .5, 0, 0, 1.15, 1.15])
        mus[:n] = x[:n] / np.sqrt((x ** 2).mean()) * MUSICA * nivel[:, None]
    # efectos
    for n in ("t02", "t03", "t04", "t09", "t13"):
        pone(efx, barrido(0.36), ini[n] - 0.22, 0.20)
    for n, dt, g in (("t01", 1.12, .5), ("t03", .70, .45), ("t05", 1.72, .75), ("t06", .42, .5), ("t08", .40, .5), ("t09", 1.5, .8), ("t10", 2.15, .3), ("t11", 3.95, 1.0), ("t12", 1.70, .95), ("t13", 3.05, .9)):
        pone(efx, golpe(), ini[n] + dt, 0.75 * g)
    for t, d, g in ((1.15, 2.85, .30), (ini["t05"], 1.75, .30), (ini["t07"], 4.0, .20), (ini["t11"], 3.9, .22), (ini["t11"] + 3.9, 3.6, .10)):
        pone(efx, viento(d), t, g)
    pone(efx, helices(4.0) * np.linspace(1, .15, int(4 * SR)), 0, 0.060)
    pone(efx, helices(4.0) * np.linspace(1, .45, int(4 * SR)), ini["t04"], 0.045)
    pone(efx, motor(1.1), ini["t11"] + 0.65, 0.10)
    pone(efx, barrido(0.9, .85, 200, 1600), ini["t11"] + 3.05, 0.34)
    for n, ts in (("t03", (2.4, 3.8, 4.9)), ("t08", (.9, 1.6, 3.1)), ("t13", (.45, .73, 1.01, 1.29)), ("t02", (1.5, 1.9)), ("t06", (.9,)), ("t09", (1.7,))):
        for i, x in enumerate(ts):
            pone(efx, tono(nota(81 + 3 * i), .25, .05), ini[n] + x, 0.12)
    for i in range(6):
        pone(efx, tono(1900 if i % 2 else 1500, .06, .05, (1,)), ini["t10"] + 1.35 + .16 * i, 0.05)
    pone(efx, barrido(1.0, .97, 180, 1500), ini["t01"] + 2.9, 0.26)
    corte = int(ini["t02"] * SR)
    mus[corte - int(.12 * SR):corte] *= 0.0
    efx[corte - int(.06 * SR):corte] *= 0.2
    # sala: ecos cortos y cola difusa en estéreo
    def sala(x, seg, g):
        cola = rng.normal(size=(int(seg * SR), 2)) * np.exp(-t_(seg) / (seg / 5))[:, None]
        n = 2 ** int(np.ceil(np.log2(len(x) + len(cola))))
        q = np.fft.irfft(np.fft.rfft(x, n, axis=0) * np.fft.rfft(cola / np.sqrt((cola ** 2).sum(0)), n, axis=0), n, axis=0)[:len(x)]
        return x + g * np.stack([filtra(q[:, c], 250, 5000) for c in (0, 1)], 1)
    mus, efx = mus if os.path.exists("musica.wav") else sala(mus, 1.3, 0.30), sala(efx, 0.9, 0.22)
    # con voz, la música baja y deja libre la zona de 1 a 4 kHz
    v = np.pad(voz, (0, len(mus) - len(voz)))
    env = np.sqrt(np.maximum(0, np.convolve(v ** 2, np.ones(4800) / 4800, "same")))
    hay = np.clip(np.convolve(env, np.ones(9600) / 9600, "same") / 0.05, 0, 1)[:, None]
    media = np.stack([filtra(mus[:, c], 1200, 3800) for c in (0, 1)], 1)
    musica, resto = (mus - 0.45 * hay * media) * (1 - 0.45 * hay) * 1.05, efx * (1 - 0.72 * hay) * 0.66 + v[:, None]
    if partes:                                                              # por separado, para comparar canciones y volúmenes
        return musica[:N], resto[:N]
    y = musica + resto
    y = np.tanh(y[:N] * 1.05)
    y[-int(.3 * SR):] *= np.linspace(1, 0, int(.3 * SR))[:, None]
    return y / np.abs(y).max() * 0.92
