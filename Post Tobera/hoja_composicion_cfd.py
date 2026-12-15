"""hoja_composicion_cfd.py — Hoja comparativa de opciones verticales (4:5 y 9:16) en fondo negro."""
import os
import sys
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))


def cargar_fuente(size):
    for ruta in (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"):
        if os.path.exists(ruta):
            return ImageFont.truetype(ruta, size)
    return ImageFont.load_default()


def main():
    v1 = Image.open(os.path.join(HERE, "comp_v_4x5.png")).convert("RGB")
    v2 = Image.open(os.path.join(HERE, "comp_v_9x16.png")).convert("RGB")

    target_vh = 720
    v1r = v1.resize((int(v1.width * target_vh / v1.height), target_vh), Image.Resampling.LANCZOS)
    v2r = v2.resize((int(v2.width * target_vh / v2.height), target_vh), Image.Resampling.LANCZOS)

    pad = 28
    hdr = 56
    lbl = 32
    total_w = pad + v1r.width + pad + v2r.width + pad
    total_h = hdr + lbl + target_vh + pad

    canvas = Image.new("RGB", (total_w, total_h), (12, 16, 22))
    draw = ImageDraw.Draw(canvas)
    f_t = cargar_fuente(22)
    f_s = cargar_fuente(17)

    draw.text((pad, 14), "Reencuadre vertical · Vista lateral pura, fondo negro (magma, t = 5 s)", fill=(235, 240, 245), font=f_t)

    draw.text((pad, hdr), "V1 · Vertical 4:5 (Instagram)", fill=(180, 200, 220), font=f_s)
    canvas.paste(v1r, (pad, hdr + lbl))

    x_v2 = pad + v1r.width + pad
    draw.text((x_v2, hdr), "V2 · Vertical 9:16 (Reels / Shorts)", fill=(180, 200, 220), font=f_s)
    canvas.paste(v2r, (x_v2, hdr + lbl))

    out = os.path.join(HERE, "hoja_composicion_cfd.png")
    canvas.save(out)
    print("ok", out)
    if "--no-open" not in sys.argv:
        os.startfile(out)


if __name__ == "__main__":
    main()
