"""hoja_visualizaciones.py — Genera una hoja de contacto 1x3 con las tres visualizaciones."""
import os
import sys
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))

PANELES = [
    ("vis1_mach.png", "VIS 1 · Mach"),
    ("vis2_p_T.png", "VIS 2 · Presión y Temperatura"),
]


def cargar_fuente(size):
    for ruta in (
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if os.path.exists(ruta):
            return ImageFont.truetype(ruta, size)
    return ImageFont.load_default()


def main():
    imgs = []
    for fname, titulo in PANELES:
        p = os.path.join(HERE, fname)
        if not os.path.exists(p):
            raise FileNotFoundError(f"Falta {p}")
        imgs.append((Image.open(p).convert("RGB"), titulo))

    pw, ph = imgs[0][0].size
    pad = 24
    header_h = 56
    label_h = 36
    total_w = pad * (len(imgs) + 1) + pw * len(imgs)
    total_h = header_h + label_h + ph + pad

    canvas = Image.new("RGB", (total_w, total_h), (12, 16, 22))
    draw = ImageDraw.Draw(canvas)
    f_title = cargar_fuente(24)
    f_sub = cargar_fuente(18)

    draw.text((pad, 16), "TECSPACE · Post Tobera (vista general en baja resolución)", fill=(235, 240, 245), font=f_title)

    for idx, (im, titulo) in enumerate(imgs):
        if im.size != (pw, ph):
            im = im.resize((pw, ph), Image.Resampling.LANCZOS)
        x = pad + idx * (pw + pad)
        y_lbl = header_h + 4
        y_img = header_h + label_h
        draw.text((x, y_lbl), titulo, fill=(180, 200, 220), font=f_sub)
        canvas.paste(im, (x, y_img))

    out = os.path.join(HERE, "hoja_visualizaciones.png")
    canvas.save(out)
    print("ok", out)
    if "--no-open" not in sys.argv:
        os.startfile(out)


if __name__ == "__main__":
    main()
