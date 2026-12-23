"""Renderiza en Colab (GPU) las tomas de reel.blend con Cycles; salta los cuadros que ya existen.
  python colab_reel.py [--tomas t01,t02] [--alto 960] [--muestras 24] [--paso 1] [--cuadros 30,60]      (reel.blend y vdb/ en la misma carpeta)"""
import os
import subprocess
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))


def dentro():
    import bpy
    arg = sys.argv[sys.argv.index("--") + 1:]
    val = lambda k, d: arg[arg.index(k) + 1] if k in arg else d
    bpy.ops.wm.open_mainfile(filepath=os.path.join(AQUI, "reel.blend"))
    for v in bpy.data.volumes:                                              # Windows guarda la ruta con \\
        v.filepath = os.path.join(AQUI, "vdb", f"{v.name}_001.vdb")
    pref = bpy.context.preferences.addons["cycles"].preferences
    pref.compute_device_type = "OPTIX"
    pref.get_devices()
    for d in pref.devices:
        d.use = d.type == "OPTIX"
    salida = os.path.join(AQUI, "cuadros")
    os.makedirs(salida, exist_ok=True)
    fijos = [int(x) for x in val("--cuadros", "").split(",") if x]
    for n in val("--tomas", ",".join(s.name for s in bpy.data.scenes if s.camera)).split(","):
        sc = bpy.context.window.scene = bpy.data.scenes[n]
        r, c = sc.render, sc.cycles
        r.engine, c.device, c.samples, c.use_adaptive_sampling, c.adaptive_threshold = "CYCLES", "GPU", int(val("--muestras", 24)), True, 0.05
        c.use_denoising, c.denoiser, c.denoising_use_gpu = True, "OPENIMAGEDENOISE", True
        c.max_bounces, c.transparent_max_bounces, c.volume_bounces = 4, 24, 0
        r.use_persistent_data = True
        r.use_motion_blur, r.motion_blur_shutter, r.motion_blur_position = True, 0.5, "START"
        r.resolution_percentage = round(int(val("--alto", 960)) / 19.2)
        r.image_settings.file_format, r.image_settings.color_mode = "PNG", "RGB"
        for k in fijos or range(1, sc.frame_end + 1, int(val("--paso", 1))):
            ruta = os.path.join(salida, f"{n}_{k:04d}.png")
            if k <= sc.frame_end and not os.path.exists(ruta):
                sc.frame_set(k)
                r.filepath = ruta
                bpy.ops.render.render(write_still=True, scene=n)
        print("TOMA", n, flush=True)


if __name__ == "__main__":
    if "bpy" in sys.modules or "--" in sys.argv:
        dentro()
    else:
        with open(os.environ.get("LOG", "reel.log"), "w") as log:
            sys.exit(subprocess.call([os.environ.get("BLENDER", "blender"), "-b", "--factory-startup", "--python-exit-code", "1", "--python", __file__, "--", *sys.argv[1:]], stdout=log, stderr=log))
