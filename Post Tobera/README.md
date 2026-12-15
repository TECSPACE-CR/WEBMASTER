# Visualizaciones de flujo — tobera campana Rao (TECSPACE)

Tres visualizaciones construidas sobre `escena_seccion.py`: misma cámara (85 mm, d = 2.75,
elevación 13°, azimut −6°), mismas luces, mismos materiales, mismo AgX, mismo 1080 × 1350.

## Instalación

Copia los scripts de visualización junto a la carpeta `kit_tobera/escena/`, que contiene
`dims.json`, `media_tobera.ply`, `perfil_campana_Rao_mm.csv` y los dos logos:

```
Post Tobera/
  escena_base.py
  tobera_flujo.py
  vis1_mach.py
  vis2_presion_temperatura.py
  vis3_graficas.py
  kit_tobera/
    escena/
      dims.json
      media_tobera.ply
      perfil_campana_Rao_mm.csv
      logo_tecspace.png
      logo_aess.png
```

Luego, con Python 3.13:

```powershell
Set-Location "Post Tobera"
py -3.13 -m venv .venv313
$python = ".\.venv313\Scripts\python.exe"
& $python -m pip install bpy numpy pillow
& $python escena_base.py 256 "$PWD\ref.png"                 # reproduce la referencia original
& $python vis1_mach.py 256 "$PWD\vis1_mach.png"
& $python vis2_presion_temperatura.py 256 "$PWD\vis2_p_T.png"
& $python vis3_graficas.py 256 "$PWD\vis3_graficas.png"
```

Cada script corre `tobera_flujo.verificar()` antes de construir nada y aborta si la
garganta no da M = 1 o la salida no da M = 2.40 y p/p0 = 0.0684.

## Qué es cada archivo

| Archivo | Qué hace |
|---|---|
| `escena_base.py` | `escena_seccion.py` refactorizado. Mismos números, mismas cotas. Añade `cotas_simples()`, `emisivo()`, `malla_color()`, `punteada()` y `nota()`. Ejecutado solo, reproduce la referencia. |
| `tobera_flujo.py` | Relación área–Mach invertida por bisección, relaciones isentrópicas, lámina del canal recortada por el CSV, líneas de corriente, barras de color. Solo numpy: funciona dentro de bpy. |
| `vis1_mach.py` | Contorno de Mach (inferno 0 → 2.4), línea sónica en la garganta, 12 líneas de corriente, barra de color. |
| `vis2_presion_temperatura.py` | Sección partida: arriba p/p0 (magma 0 → 1), abajo T/T0 (turbo 0.40 → 1.00), dos barras. |
| `vis3_graficas.py` | M/2.4, p/p0 y T/T0 en el mismo eje x que la pieza, con la línea de la garganta bajando hasta el estrechamiento. |
| `preview_*.png` | Previsualizaciones planas, hechas proyectando la geometría con la misma cámara sobre el render de referencia. **No son el render final**: no tienen cobre nuevo, luces ni AgX, y conservan las cotas completas del original (los scripts usan el juego reducido). |

## Perillas

- `MAPA` en `vis1_mach.py`: `"inferno"`, `"magma"` o `"turbo"`. Inferno combina con el cobre;
  turbo deja ver más estructura en la cámara subsónica, que en inferno queda casi negra.
- `EMIT`: fuerza de emisión de la lámina (2.2). Las cotas van en 3.5.
- `GLOW = False`: la lámina no aporta luz, así el cobre queda idéntico a la referencia.
  Con `True` el campo ilumina la pared interior de la mitad trasera. Más dramático,
  pero el cobre deja de coincidir con los otros posts de la serie.
- `nr` en `F.malla(...)`: filas radiales de la lámina. 49 va sobrado para un campo cuasi-1D.

## Decisiones que conviene que revises

1. **Las gráficas van arriba, no abajo.** El piso de la escena está en v = −35.3 mm locales
   y las directrices de las cotas inferiores llegan a −28.3: quedan 7 mm, insuficientes para
   tres curvas. Poner el panel abajo exige bajar el piso, y eso mueve la sombra y rompe la
   serie. Arriba hay 15 mm libres entre la pieza y los logos.
2. **Sin cotas geométricas** en las visualizaciones de Mach, presión/temperatura y gráficas;
   se conservan las etiquetas de flujo y los ejes de las gráficas.
3. **El campo es constante en cada sección**, porque eso es exactamente lo que dice el
   modelo cuasi-1D. Las bandas verticales son el modelo, no un artefacto. Las líneas de
   corriente sí son consistentes con él: con ρu uniforme, ψ ∝ (r/R)², así que cada línea es
   r = c·R(z) y entre líneas consecutivas pasa el mismo caudal.
4. **γ en el texto.** Si la fuente por defecto de Blender no trae la gamma minúscula, cambia
   `γ` por `gamma` en las llamadas a `B.nota(...)`.

## Modelo

Flujo compresible isentrópico cuasi-1D, γ = 1.4 (aire). Bernoulli no aplica: solo vale para
M < 0.3 y aquí el flujo va de M = 0.197 a M = 2.400.

| Estación | A/A* | M | T/T0 | p/p0 | ρ/ρ0 |
|---|---|---|---|---|---|
| Cámara | 3.0000 | 0.1974 | 0.9923 | 0.9732 | 0.9808 |
| Garganta (z = 28.5337) | 1.0000 | 1.0000 | 0.8333 | 0.5283 | 0.6339 |
| Salida | 2.4031 | 2.4000 | 0.4647 | 0.0684 | 0.1472 |

Con T0 = 300 K: Te = 139.4 K y ue = 568.1 m/s.
