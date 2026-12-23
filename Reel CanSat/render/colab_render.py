"""Renderiza cansat.blend en Google Colab (GPU). Autónomo: descarga Blender, activa OptiX/CUDA y deja un zip.

En Colab (Entorno de ejecución > GPU), tras subir cansat.blend y este archivo a /content:
    !python colab_render.py                               # finales: resolución completa, 768 muestras
    !python colab_render.py --escala 25 --muestras 64     # prueba rápida
Es reanudable: las escenas con su PNG ya en --salida se saltan. No usa credenciales ni sube nada."""
import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

ESCENAS = ("portada", "despiece", "explosionada", "electronica", "detalle", "post", "historia")
BASE = "https://download.blender.org/release/Blender5.2/"
APT = "libxi6 libxxf86vm1 libxfixes3 libxrender1 libxkbcommon0 libsm6 libice6 libgl1 libegl1 libx11-6 libxext6 xz-utils"


def opciones(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--blend", default="cansat.blend")
    p.add_argument("--salida", default="renders")
    p.add_argument("--escenas", default=",".join(ESCENAS))
    p.add_argument("--escala", type=int, default=100, help="porcentaje de la resolución final")
    p.add_argument("--muestras", type=int, default=768)
    p.add_argument("--umbral", type=float, default=0.015, help="ruido admitido del muestreo adaptativo")
    p.add_argument("--blender", default="", help="ejecutable ya instalado (no descarga)")
    p.add_argument("--cpu", action="store_true", help="solo para probar el flujo sin GPU")
    p.add_argument("--dentro", default="", help=argparse.SUPPRESS)
    return p.parse_args(argv)


def dentro_de_blender():
    """Corre dentro de Blender: configura Cycles y renderiza una sola escena."""
    import bpy
    o = opciones(sys.argv[sys.argv.index("--") + 1:])
    sc = bpy.data.scenes[o.dentro]
    bpy.context.window.scene = sc
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for tipo in () if o.cpu else ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = tipo
        except TypeError:
            continue
        prefs.refresh_devices()
        gpus = [d for d in prefs.devices if d.type == tipo]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == tipo
            sc.cycles.device = "GPU"
            print(f"DISPOSITIVO {tipo}: {', '.join(d.name for d in gpus)}", flush=True)
            break
    else:
        if not o.cpu:
            sys.exit("Cycles no encontró GPU con OptiX ni CUDA")
        sc.cycles.device = "CPU"
    c, r = sc.cycles, sc.render
    r.resolution_percentage = o.escala
    c.samples, c.use_adaptive_sampling, c.adaptive_threshold = o.muestras, True, o.umbral
    c.adaptive_min_samples = min(64, o.muestras)
    c.use_denoising, c.denoiser = True, "OPENIMAGEDENOISE"
    c.denoising_input_passes, c.denoising_prefilter = "RGB_ALBEDO_NORMAL", "ACCURATE"
    c.denoising_use_gpu = not o.cpu
    r.use_persistent_data = False
    r.image_settings.file_format, r.image_settings.color_mode, r.image_settings.color_depth = "PNG", "RGB", "16"
    final = os.path.join(os.path.abspath(o.salida), o.dentro + ".png")
    r.filepath = final[:-4] + ".parcial.png"
    bpy.ops.render.render(write_still=True, scene=sc.name)
    os.replace(r.filepath, final)                # solo existe el PNG definitivo si terminó


def instala_blender():
    """Descarga la última 5.2.x oficial para Linux."""
    import re
    pide = lambda u, m="GET": urllib.request.urlopen(urllib.request.Request(u, method=m, headers={"User-Agent": "render"}), timeout=60)
    indice = pide(BASE).read().decode()
    versiones = set(re.findall(r"blender-(5\.2\.\d+)-linux-x64\.tar\.xz", indice))
    if not versiones:
        sys.exit(f"No hay Blender 5.2.x para Linux en {BASE}")
    v = max(versiones, key=lambda x: int(x.split(".")[2]))
    nombre = f"blender-{v}-linux-x64"
    exe = os.path.abspath(f"{nombre}/blender")
    if os.path.exists(exe):
        return exe
    url = BASE + nombre + ".tar.xz"
    with pide(url, "HEAD") as h:
        print(f"descargando {url} ({int(h.headers['Content-Length']) / 1e6:.0f} MB)", flush=True)
    with pide(url) as origen, open(nombre + ".tar.xz", "wb") as destino:
        shutil.copyfileobj(origen, destino, 1 << 20)
    subprocess.run(["tar", "-xf", nombre + ".tar.xz"], check=True)
    os.remove(nombre + ".tar.xz")
    return exe


def main():
    o = opciones(sys.argv[1:])
    try:
        gpu = "ninguna (--cpu)" if o.cpu else subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        sys.exit("No hay GPU: en Colab, Entorno de ejecución > Cambiar tipo > GPU")
    print("GPU:", gpu, flush=True)
    if not os.path.exists(o.blend):
        sys.exit(f"Falta {o.blend}")
    exe = o.blender
    if not exe:
        if shutil.which("apt-get"):
            sudo = [] if os.geteuid() == 0 else ["sudo"]
            subprocess.run(sudo + ["apt-get", "update", "-qq"], check=False)
            subprocess.run(sudo + ["apt-get", "install", "-y", "-qq", *APT.split()], check=True, stdout=subprocess.DEVNULL)
        exe = instala_blender()
    # la prueba y los finales no comparten carpeta: así la reanudación no confunde resoluciones
    carpeta = o.salida if o.escala == 100 else f"{o.salida}_{o.escala}"
    os.makedirs(carpeta, exist_ok=True)
    escenas, fallos = o.escenas.split(","), []
    for i, n in enumerate(escenas, 1):
        png = os.path.join(carpeta, n + ".png")
        if os.path.exists(png):
            print(f"[{i}/{len(escenas)}] {n}: ya estaba, se salta", flush=True)
            continue
        print(f"[{i}/{len(escenas)}] {n}: renderizando a {o.escala} % y {o.muestras} muestras…", flush=True)
        t, ultimo, cola = time.time(), 0, []
        args = ["--dentro", n, "--salida", carpeta, "--escala", str(o.escala), "--muestras", str(o.muestras), "--umbral", str(o.umbral)] + ["--cpu"] * o.cpu
        p = subprocess.Popen([exe, "-b", "--factory-startup", os.path.abspath(o.blend), "--python-exit-code", "1",
                              "--python", os.path.abspath(__file__), "--", *args],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        for linea in p.stdout:
            cola = (cola + [linea])[-30:]
            avance = "Sample" in linea or "Denois" in linea
            if "DISPOSITIVO" in linea or "Saved:" in linea or (avance and time.time() - ultimo > 20):
                ultimo = time.time() if avance else ultimo
                print("   ", linea.strip(), flush=True)
        if p.wait() or not os.path.exists(png):
            fallos.append(n)
            print("".join(cola), f"FALLÓ {n}", flush=True)
        else:
            print(f"    listo en {(time.time() - t) / 60:.1f} min", flush=True)
    zipname = carpeta.rstrip("/\\") + ".zip"
    with zipfile.ZipFile(zipname, "w") as z:
        for n in ESCENAS:
            png = os.path.join(carpeta, n + ".png")
            if os.path.exists(png):
                z.write(png, n + ".png")
    print("resultados:", os.path.abspath(zipname))
    if fallos:
        sys.exit("escenas con error: " + ", ".join(fallos))


try:
    import bpy  # noqa: F401
    en_blender = True
except ImportError:
    en_blender = False
if __name__ == "__main__":
    dentro_de_blender() if en_blender else main()
