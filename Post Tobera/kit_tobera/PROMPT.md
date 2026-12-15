# Prompt para Claude — Visualización de flujo en una tobera campana (TECSPACE)

> Copia todo lo que está debajo de la línea y pégalo en Claude, adjuntando el ZIP `kit_tobera.zip` (o al menos `tobera_campana_Rao.stl`).

---

Hola Claude. Quiero hacer renders para Instagram de una **tobera de cohete tipo campana** en **vista de sección**, mostrando **el flujo dentro de la tobera** (simulación o modelo físico del flujo) y quizás otras visualizaciones interesantes. Te adjunto un kit con el modelo y la escena de referencia. **La escena, la cámara, la iluminación y los materiales tienen que ser los mismos que en la referencia**, para que los posts se vean como una serie.

## 1. Archivos del kit

- `tobera_campana_Rao.stl`: la tobera completa en **mm**. Es una malla cerrada (watertight). El eje del flujo es **+Z**: la entrada de la cámara está en z = 0 y la salida en z = 44.96.
- `escena/escena_seccion.py`: script **Blender 5.x (bpy, Cycles)** que reproduce exactamente la imagen de referencia `referencias/01_seccion_cotas_logos.png`. **Úsalo como base y no reconstruyas la escena desde cero.** Funciona con `pip install bpy` (Python 3.13) y se corre así: `python escena_seccion.py 256 salida.png`.
- `escena/media_tobera.ply`: media tobera ya cortada, en coordenadas locales de la escena: u = eje (mm), y = normal al plano de corte (la mitad está en y ≥ 0) y v = radio (mm).
- `escena/dims.json`: las medidas clave que usa el script.
- `escena/perfil_campana_Rao_mm.csv`: el contorno interior exacto, z (mm) contra radio (mm), con 200+ puntos. **Úsalo como frontera de la geometría del flujo.**
- `escena/logo_tecspace.png` y `escena/logo_aess.png`: logos blancos con fondo transparente. Van en el plano de las cotas, encima de la cota general.
- `referencias/`: tres archivos. `01_seccion_cotas_logos.png` es la referencia principal; `02_render_cobre.png` es la tobera completa en cobre; `03_plano.pdf` es el plano acotado.

## 2. Geometría (mm)

| Parámetro | Valor |
|---|---|
| Radio de garganta r_t | 10.00 (Ø20.00), en z = 28.53 |
| Cámara | Ø34.64 interior, tramo recto de 15.00 (Ac/A* = 3.0) |
| Convergente | cono de 45° + arco R15.00 (= 1.5 r_t) tangente en la garganta |
| Divergente | arco R3.82 (= 0.382 r_t) hasta θn = 22°, luego parábola de Rao (Bézier cuadrática) hasta la salida con θe = 14° |
| Puntos de la Bézier (z, r) | N = (29.96, 10.28), Q = (39.56, 14.16), E = (44.96, 15.50) |
| Salida | Ø31.00 interior, Ø34.88 exterior |
| Pared | 2.0 mm, sin espesor adicional |
| Largo total | 44.96 (15.00 de cámara + 13.53 de convergente + 16.43 de divergente) |
| Relación de áreas de salida | ε = Ae/A* = 2.403 |
| Longitud del divergente | 80 % de un cono equivalente de 15° |

Diseño: **Mach de salida 2.4 con γ = 1.4** (aire). El contorno salió de las notas *Rocket Propulsion* de Kyle Niemeyer, sección "Nozzle design / Bell nozzle": https://kyleniemeyer.github.io/rocket-propulsion/fundamentals/nozzle-design/

## 3. Física: qué modelo usar (importante)

- **Bernoulli NO aplica aquí.** Bernoulli es para flujo incompresible (Mach < 0.3), y en esta tobera el flujo pasa de M ≈ 0.2 a M = 2.4. Lo correcto es **flujo compresible isentrópico**. Si se muestra Bernoulli, que sea solo como comparación ("por qué Bernoulli falla aquí").
- **Modelo cuasi-1D isentrópico** (rápido y exacto para el núcleo del flujo):
  - Relación área–Mach: `A/A* = (1/M)·[(2/(γ+1))·(1 + (γ−1)/2·M²)]^((γ+1)/(2(γ−1)))`. Usa la rama subsónica antes de la garganta y la supersónica después.
  - Relaciones isentrópicas: `T/T0 = 1/(1 + (γ−1)/2·M²)`, `p/p0 = (T/T0)^(γ/(γ−1))` y `ρ/ρ0 = (T/T0)^(1/(γ−1))`.
  - Valores para revisar tu cálculo:

    | Estación | Mach | T/T0 | p/p0 | ρ/ρ0 |
    |---|---|---|---|---|
    | Cámara (A/A* = 3) | 0.197 | 0.992 | 0.973 | 0.981 |
    | Garganta | 1.000 | 0.833 | 0.528 | 0.634 |
    | Salida | 2.400 | 0.465 | 0.0684 | 0.147 |

  - Con aire a T0 = 300 K, la velocidad de salida es ≈ 568 m/s.
- **Campo 2D/axisimétrico** (opcional, más realista): elige una de estas dos vías.
  - (a) **CFD real**: Euler o RANS axisimétrico compresible, por ejemplo **SU2** o **OpenFOAM `rhoCentralFoam`**, usando el contorno del CSV. Condiciones: entrada de presión total p0 y T0, salida supersónica, eje de simetría y pared sin deslizamiento (o deslizamiento si es Euler).
  - (b) **Método de características axisimétrico** para el divergente.

  Si usas la extensión radial del cuasi-1D como campo 2D, **etiquétalo honestamente** como "modelo isentrópico cuasi-1D, ideal". No lo presentes como CFD.
- **Pluma de escape** (opcional): si la presión de salida es menor que la ambiente (sobreexpandida), aparecen **diamantes de choque (Mach diamonds)**. Para esta tobera, pe/p0 = 0.0684. Con p0 ≈ 20 bar sale pe ≈ 1.37 bar, una pluma subexpandida leve; con p0 ≈ 10 bar queda sobreexpandida. Si la incluyes, debe venir de una simulación o de un cálculo coherente con esto.

## 4. Escena y materiales (NO cambiar; ya están en `escena_seccion.py`)

- **Formato**: 1080 × 1350 (4:5, post de Instagram). Cycles, 256 samples, con denoise. Color management AgX con look "AgX – Medium High Contrast".
- **Modelo**: media tobera cortada por el plano axial; la mitad que queda está detrás del corte, en y ≥ 0. Escala 0.01 (45 mm → 0.45 u). Va en un empty "Rig" con rotación Z = 16°, y la geometría está desplazada por el empty "Off" a (−(L/2 + 2), 0, −9) mm locales.
- **Materiales**:
  - **Cobre** (superficies): Principled con Base (0.93, 0.55, 0.36), Metallic 1, Roughness 0.24, Anisotropic 0.4.
  - **Corte** (cara de sección): Base (0.98, 0.62, 0.42), Metallic 1, Roughness 0.42.
  - **Piso**: plano de 200 u, Base (0.0035, 0.0038, 0.0045), Metallic 0, Roughness 0.4, Specular IOR Level 0.08.
  - **Mundo**: (0.006, 0.007, 0.009).
- **Luces** (todas Area, apuntando al origen):
  - **Key**: (−1.6, −1.5, 1.5), tamaño 1.2, 170 W, color (1, 0.93, 0.86).
  - **Rim**: (0.8, 1.8, 1.0), tamaño 0.5, 240 W, color (0.5, 0.7, 1.0).
  - **Fill**: (1.9, −1.0, 0.4), tamaño 1.5, 50 W, blanco.
  - **Top**: (0, 0.4, 2.2), tamaño 0.8, 70 W, blanco.
- **Cámara**: 85 mm, distancia 2.75, elevación 13°, azimut −6° (desde −Y), mirando al origen.
- **Cotas y gráficos**: blancos y emisivos (Emission 3.5), sin sombra. Líneas con bevel de 0.085 mm (unidades del modelo), flechas cónicas de 1.5 × 0.42 mm y texto de 2.0 mm, todo **en el plano de corte**, 0.25 mm delante de la cara (y = −0.25).
- **Logos**: TECSPACE (5 mm de alto) | separador | AESS (14 mm de alto), centrados sobre la cota general, en el mismo plano y con el mismo material blanco emisivo.

## 5. Cómo mostrar el flujo en la sección

- El campo (Mach, presión, temperatura o velocidad) va como una **lámina dentro del canal, en el plano de corte** (y ≈ −0.1 mm), recortada exactamente por el contorno interior del CSV. Tiene que llenar el hueco entre las paredes de cobre sin taparlas.
- Usa un **mapa de color perceptual** (inferno, magma o turbo) con **barra de color** y unidades, en blanco y en el mismo plano que las cotas.
- Las líneas de corriente, vectores o partículas también van en ese plano, en blanco o con el mismo mapa de color.
- Puedes **simplificar las cotas** (dejar largo total, Ø garganta, Ø salida, θn y θe) si el flujo necesita espacio visual.

## 6. Menú de visualizaciones (que ella elija una o varias, idealmente como carrusel)

1. **Contorno de Mach** en la sección, con la línea sónica M = 1 marcada en la garganta y líneas de corriente.
2. **Presión y temperatura**: dos medias secciones o un "split" (arriba p/p0, abajo T/T0).
3. **Gráficas alineadas con la tobera**: M(x), p/p0(x) y T/T0(x) dibujadas en el mismo plano debajo de la sección, con el mismo eje x que la pieza.
4. **Estilo schlieren o sombrografía** (gradiente de densidad, gris sobre negro). Se ve muy "laboratorio".
5. **Pluma de escape con diamantes de choque**, saliendo de la tobera, con emisión naranja-azulada.
6. **Partículas o "streaks"** acelerando por la garganta, con color por velocidad. Puede ser también un reel de 1080×1920.
7. **Lámina de ecuaciones**: área–Mach, relaciones isentrópicas y empuje `F = ṁ·ue + (pe − pa)·Ae`, con la tobera de fondo. Incluir "por qué no Bernoulli".
8. **Comparación campana vs. cono de 15°**: factor de divergencia λ = (1 + cos α)/2 ≈ 0.983 para el cono, frente a una campana más corta y con flujo más axial.

## 7. Entregables y controles

- PNG de 1080×1350 por cada visualización, más el script `.py` que la genera.
- Antes de entregar:
  - Verifica numéricamente que M = 1 en la garganta, M = 2.40 y p/p0 = 0.0684 a la salida.
  - Revisa visualmente que la lámina de flujo no se salga de las paredes.
  - Revisa que todos los textos sean legibles en un celular.
- En cada imagen, una nota pequeña con el modelo usado ("isentrópico cuasi-1D, γ = 1.4", o "CFD Euler axisimétrico, SU2", según corresponda).
- Propón un caption corto para cada post.

Pregúntame cuál visualización quiero antes de empezar, a menos que te diga "haz las que creas mejores".
