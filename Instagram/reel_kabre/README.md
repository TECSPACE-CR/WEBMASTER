# Reel: Kabré, la supercomputadora del CeNAT

Reel vertical de 25,6 s (1080×1920, 30 fps) para `@tecspace_cr`, en colaboración con CeNAT.

![Vista previa, un cuadro por segundo](vista_previa.png)

| Archivo | Qué es |
|---|---|
| [`reel_kabre_v3.mp4`](https://github.com/TECSPACE-CR/WEBMASTER/releases/tag/reel-kabre-v3) | Video final (86 MB, en Releases) |
| `web/` | Escenas en three.js, textos y tiempos de cada palabra |
| `render.py` | Renderiza por tramos con Playwright, Edge y ffmpeg |
| `audio.py` | Sintetiza música y efectos, y los mezcla con la voz |
| `tiempos.py` | Une las tomas de voz y calcula los tiempos |
| `voz/` | Locución final, una pista por frase |

## Guion

1. ¿Alguna vez tu laptop no pudo con un experimento?
2. A Carlos le faltan seis días de entrenamiento.
3. A María se le llenó la memoria.
4. Y el render de José no termina.
5. Para esto está Kabré, la supercomputadora del CeNAT.
6. Tiene GPU y nodos con hasta un tera de RAM.
7. Pedí acceso con tu correo institucional.
8. Mandás el trabajo y cerrás la laptop.
9. ¿Vos qué correrías? Seguinos en TECSPACE.

Los personajes son ficticios. La voz se generó con IA y la música se sintetiza en `audio.py`. El acceso a Kabré está sujeto a aprobación: <https://kabre.cenat.ac.cr>.

`tiempos.py` necesita las tomas de voz originales, que no están aquí; para renderizar bastan `web/`, `voz/` y `audio_v3.wav`.
