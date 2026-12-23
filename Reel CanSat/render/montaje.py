"""Une cuadros/, la voz, la banda sonora y los subtítulos cinéticos en un mp4 (ffmpeg y Pillow).  python montaje.py voz_el [salida.mp4]"""
import glob
import json
import os
import subprocess
import sys
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont
from sonido import SR, mezcla

VOZ, SALIDA, FPS = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "mision.mp4", 24
datos = json.load(open("narracion.json", encoding="utf-8"))
ini, T = {}, 0.0
for n, d in datos["tomas"]:
    ini[n], T = T, T + d
W, H = Image.open(sorted(glob.glob("cuadros/t01_*.png"))[0]).size
LETRA = (glob.glob("/usr/share/fonts/truetype/lato/Lato-Black.ttf") + ["C:/Windows/Fonts/arialbd.ttf"])[0]
fuentes = {}
letra = lambda h: fuentes.setdefault(round(h), ImageFont.truetype(LETRA, round(h)))
logo = Image.open("logo_tecspace_blanco.png").convert("RGBA")
pista, palabras = np.zeros(int(T * SR) + SR), []


def carga(ruta, hueco):
    """Quita silencios de los extremos, iguala el volumen y, si no cabe, acelera hasta 1,3 sin cambiar el tono."""
    a, sr = sf.read(ruta)
    fuerte = np.flatnonzero(np.abs(a) > 0.03 * np.abs(a).max())
    a = a[max(0, fuerte[0] - sr // 50):fuerte[-1] + sr // 12]
    v = min(1.3, max(1.0, len(a) / sr / hueco))
    print(f"  {ruta}: {len(a) / sr:.2f} s en {hueco:.2f} s, velocidad {v:.2f}")
    sf.write("tmp.wav", a / np.sqrt(np.mean(a ** 2)) * 0.11, sr, subtype="FLOAT")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", "tmp.wav", "-af", f"atempo={v},highpass=f=80,acompressor=threshold=-20dB:ratio=3:attack=5:release=80:makeup=2,aresample={SR}", "-ac", "1", "-c:a", "pcm_f32le", "tmp2.wav"], check=True)
    return sf.read("tmp2.wav")[0]


for i, x in enumerate(datos["frases"]):
    a, t = carga(f"{VOZ}/{i:02d}.wav", x["max"]), ini[x["toma"]] + x["ini"]
    p = int(t * SR)
    pista[p:p + len(a)] += a[:len(pista) - p]
    ps = x["texto"].split()
    peso = [len(q) + 2 + 4 * (q[-1] in ",:") + 7 * (q[-1] in ".?!") for q in ps]
    esc, d = np.cumsum([0] + peso) / sum(peso), len(a) / SR
    grupo, g = [], []
    for q, u0, u1 in zip(ps, esc, esc[1:]):                                 # grupos cortos, cortados en la puntuación
        g.append((q, t + d * u0, t + d * u1))
        if q[-1] in ",:.?!" or len(g) == 4 or sum(len(z[0]) for z in g) > 17:
            grupo.append(g)
            g = []
    if g:
        if len(g) == 1 and grupo and len(grupo[-1]) < 4 and grupo[-1][-1][0][-1] not in ",:.?!":
            grupo[-1] += g
        else:
            grupo.append(g)
    palabras += [(z, z[0][1], min(z[-1][2] + 0.12, t + d + 0.25)) for z in grupo]


palabras[-1] = (*palabras[-1][:2], T)                                      # la pregunta final se queda hasta el cierre
palabras = [(g, a, min(b, sig[1])) for (g, a, b), sig in zip(palabras, palabras[1:] + [(0, 1e9)])]   # nunca dos grupos a la vez


def subtitulo(capa, s):
    """Tipografía cinética: el grupo entra con rebote y la palabra que suena se pinta de naranja y crece."""
    for g, t0, t1 in palabras:
        if t0 <= s < t1:
            u = s - t0
            esc = 1 + 0.22 * np.exp(-u * 16) * np.cos(u * 32) if u < 0.4 else 1.0
            h = H * 0.040 * esc
            f = letra(h)
            esp = f.getlength(" ") * 1.75
            ancho = sum(f.getlength(q[0]) for q in g) + esp * (len(g) - 1)
            if ancho > W * 0.90:
                f = letra(h * W * 0.90 / ancho)
                esp = f.getlength(" ") * 1.75
                ancho = sum(f.getlength(q[0]) for q in g) + esp * (len(g) - 1)
            d, x, y = ImageDraw.Draw(capa), (W - ancho) / 2, H * 0.795
            for q, a, b in g:
                viva = a <= s < b
                w = f.getlength(q)
                f2 = letra(f.size * 1.06) if viva else f
                d.text((x + w / 2 + H * .002, y + H * .003), q, font=f2, fill=(0, 0, 0, 150), anchor="mm", stroke_width=round(H * 0.0045), stroke_fill=(0, 0, 0, 150))
                d.text((x + w / 2, y), q, font=f2, fill=(255, 132, 38) if viva else "white", anchor="mm", stroke_width=round(H * 0.0028), stroke_fill=(8, 10, 16))
                x += w + esp


os.makedirs("final", exist_ok=True)
for f in glob.glob("final/*.jpg"):
    os.remove(f)
k = 0
for n, d in datos["tomas"]:
    ultimo = None
    for f in range(1, round(d * FPS) + 1):
        ruta = f"cuadros/{n}_{f:04d}.png"
        ultimo = ruta if os.path.exists(ruta) else ultimo                   # con --paso 2 repite el anterior
        im, s, u = Image.open(ultimo).convert("RGB"), k / FPS, (f - 1) / FPS
        if n == "t01" and u > d - 0.13:
            im = Image.new("RGB", im.size)
        capa = Image.new("RGBA", im.size)
        subtitulo(capa, s)
        if n == "t13" and u > 3.05:
            v = u - 3.05
            e = 0.70 * W * (1 + 0.25 * np.exp(-v * 9) * np.cos(v * 20))
            q = logo.resize((round(e), round(e * logo.height / logo.width)), Image.LANCZOS)
            capa.alpha_composite(q, ((W - q.width) // 2, round(H * 0.17 - q.height / 2)))
        im.paste(capa, (0, 0), capa)
        im.save(f"final/{k:05d}.jpg", quality=95)
        k += 1
sf.write("pista.wav", mezcla(datos, pista[:int(T * SR)]), SR)
subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-i", "final/%05d.jpg", "-i", "pista.wav", "-c:v", "libx264", "-crf", "18", "-preset", "slow", "-pix_fmt", "yuv420p",
                "-af", "loudnorm=I=-14:TP=-1.5:LRA=9", "-ar", "48000", "-ac", "2", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", SALIDA], check=True)
print(SALIDA, round(os.path.getsize(SALIDA) / 1e6, 1), "MB", T, "s,", k, "cuadros")
