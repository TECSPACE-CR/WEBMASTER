"""Reel de la misión (versión 2): una escena de Blender por toma -> render/build/reel.blend. Todo es geometría 3D; sin personas ni manos.
  blender -b --python-exit-code 1 --python render/animacion.py -- [--render t01,t02|todas] [--paso 2] [--alto 960] [--cuadros 30,60]
Borrador en Workbench (la toma de la onda, en EEVEE). 1 unidad = 10 mm, 24 cuadros/s."""
import math
import os
import random
import sys
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from escena import BUILD, MECANICA, PLACAS, RAIZ, cargar, grupo   # noqa: E402

FPS, CZ = 24, 6.1                                   # CZ: mitad de la altura del CanSat (0 a 12,2)
FUENTE = "C:/Windows/Fonts/bahnschrift.ttf"
NARANJA, ROJO, AZUL, VERDE, BLANCO = (1.0, 0.36, 0.06), (1.0, 0.07, 0.05), (0.06, 0.25, 1.0), (0.1, 0.75, 0.25), (0.9, 0.92, 0.95)
CIELO, NOCHE = (0.36, 0.60, 0.86), (0.012, 0.016, 0.026)
FUENTES = {}
random.seed(4)


# ---------------------------------------------------------------- utilidades
def mat(nombre, color, luz=0.0, alfa=1.0, rugoso=0.5):
    m = bpy.data.materials.get(nombre)
    if m:
        return m
    m = bpy.data.materials.new(nombre)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*color, 1)
    p.inputs["Roughness"].default_value = rugoso
    p.inputs["Alpha"].default_value = alfa
    p.inputs["Emission Color"].default_value = (*color, 1)
    p.inputs["Emission Strength"].default_value = min(luz, 0.9)             # más quema el color
    m.diffuse_color = (*color, alfa)
    return m


def color_vista():
    """Workbench usa diffuse_color: se copia el color base real y, si viene de una textura, uno representativo."""
    for m in bpy.data.materials:
        p = m.node_tree and next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not p or tuple(m.diffuse_color)[:3] != tuple(bpy.types.Material.bl_rna.properties["diffuse_color"].default_array)[:3]:
            continue
        e, n = p.inputs["Base Color"], m.name.lower()
        if not e.is_linked:
            m.diffuse_color = (*e.default_value[:3], 1)
        elif "placa" in n or "pcb" in n:
            m.diffuse_color = (0.02, 0.22, 0.07, 1)
        elif "petg" in n:
            m.diffuse_color = (*(NARANJA if "naranja" in n else (0.05, 0.055, 0.065)), 1)
        else:
            m.diffuse_color = (0.6, 0.6, 0.62, 1)


def toma(nombre, segundos, fondo, lente=35):
    sc = bpy.context.window.scene = bpy.data.scenes.new(nombre)
    r = sc.render
    r.resolution_x, r.resolution_y, r.fps = 1080, 1920, FPS
    sc.frame_start, sc.frame_end = 1, round(segundos * FPS)
    sc.world = bpy.data.worlds.new(nombre)
    sc.world.color = fondo
    sc.world.use_nodes = True
    nt = sc.world.node_tree                                                # la cámara ve el fondo; las piezas reciben una luz de relleno neutra
    rayo, mezcla, luz = nt.nodes.new("ShaderNodeLightPath"), nt.nodes.new("ShaderNodeMix"), nt.nodes["Background"]
    mezcla.data_type = "RGBA"
    dia, zoc = fondo == CIELO, {i.identifier: i for i in mezcla.inputs}
    nt.links.new(rayo.outputs["Is Camera Ray"], zoc["Factor_Float"])
    zoc["A_Color"].default_value = (0.30, 0.38, 0.50, 1) if dia else (0.42, 0.45, 0.52, 1)
    zoc["B_Color"].default_value = (*fondo, 1)
    nt.links.new(next(o for o in mezcla.outputs if o.identifier == "Result_Color"), luz.inputs["Color"])
    r.engine = "BLENDER_WORKBENCH"
    s = sc.display.shading
    s.light, s.color_type, s.background_type = "STUDIO", "MATERIAL", "WORLD"
    s.show_shadows, s.shadow_intensity, s.show_cavity = True, 0.35, True
    sc.display.render_aa = "8"
    sc.view_settings.view_transform = "Standard"
    cam = bpy.data.objects.new(f"camara.{nombre}", bpy.data.cameras.new(nombre))
    cam.data.lens, cam.data.clip_start, cam.data.clip_end = lente, 0.05, 20000
    foco = pon(sc, bpy.data.objects.new(f"foco.{nombre}", None))
    c = cam.constraints.new("TRACK_TO")
    c.target, c.track_axis, c.up_axis = foco, "TRACK_NEGATIVE_Z", "UP_Y"
    pon(sc, cam)
    sc.camera = cam
    sol = pon(sc, bpy.data.objects.new(f"sol.{nombre}", bpy.data.lights.new(nombre, "SUN")))
    sol.data.energy, sol.rotation_euler, sol.data.angle = 2.0 if dia else 1.2, (math.radians(-38), math.radians(18), 0), 0.05
    if not dia:                                                             # luz de estudio desde la cámara
        frente = pon(sc, bpy.data.objects.new(f"frente.{nombre}", bpy.data.lights.new(nombre + "f", "SUN")), cam)
        frente.data.energy, frente.data.angle, frente.rotation_euler = 1.6, 0.6, (math.radians(-28), math.radians(-24), 0)
    return sc, cam, foco


def pon(sc, o, padre=None):
    sc.collection.objects.link(o)
    if padre:
        o.parent = padre
    return o


def clave(o, campo, t, valor, i=-1):
    if i >= 0:
        getattr(o, campo)[i] = valor
    else:
        setattr(o, campo, valor)
    o.keyframe_insert(campo, index=i, frame=1 + t * FPS)


def visible(o, desde, hasta=None):
    clave(o, "hide_render", 0, desde > 0)
    if desde > 0:
        clave(o, "hide_render", desde, False)
    if hasta:
        clave(o, "hide_render", hasta, True)


def malla(sc, nombre, v, c, m, padre=None, suave=False):
    me = bpy.data.meshes.new(nombre)
    me.from_pydata([tuple(p) for p in v], [], c)
    me.materials.append(m)
    if suave:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        if suave == "arista":
            me.set_sharp_from_angle(angle=math.radians(35))
    return pon(sc, bpy.data.objects.new(nombre, me), padre)


def caja(sc, centro, lados, m, padre=None):
    v = [(centro[0] + a * lados[0] / 2, centro[1] + b * lados[1] / 2, centro[2] + c * lados[2] / 2) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
    return malla(sc, "caja", v, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], m, padre)


def tubo(sc, a, b, r, m, padre=None, r2=None, n=20):
    a, b = Vector(a), Vector(b)
    q = (b - a).to_track_quat("Z", "Y")
    v = [p + q @ Vector((k * math.cos(2 * math.pi * i / n), k * math.sin(2 * math.pi * i / n), 0)) for p, k in ((a, r), (b, r if r2 is None else r2)) for i in range(n)]
    return malla(sc, "tubo", v, [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [tuple(range(n))[::-1], tuple(range(n, 2 * n))], m, padre, "arista")


def bola(sc, r, m, padre=None, n=24, abajo=None):
    v = [(r * math.sin(math.pi * i / n) * math.cos(2 * math.pi * j / n), r * math.sin(math.pi * i / n) * math.sin(2 * math.pi * j / n), r * math.cos(math.pi * i / n)) for i in range(n + 1) for j in range(n)]
    o = malla(sc, "bola", v, [(i * n + j, (i + 1) * n + j, (i + 1) * n + (j + 1) % n, i * n + (j + 1) % n) for i in range(n) for j in range(n)], m, padre, True)
    if abajo:
        o.data.materials.append(abajo)
        for k, p in enumerate(o.data.polygons):
            p.material_index = int(k // n >= n // 2)
    return o


def linea(sc, puntos, r, m, padre=None):
    c = bpy.data.curves.new("linea", "CURVE")
    c.dimensions, c.bevel_depth, c.bevel_resolution = "3D", r, 3
    s = c.splines.new("POLY")
    s.points.add(len(puntos) - 1)
    for p, q in zip(s.points, puntos):
        p.co = (*q, 1)
    c.materials.append(m)
    return pon(sc, bpy.data.objects.new("linea", c), padre)


def dibuja(o, t0, t1):
    clave(o.data, "bevel_factor_end", t0, 0.0)
    clave(o.data, "bevel_factor_end", t1, 1.0)


def rotulo(sc, cam, texto, x, y, alto, m, prof=1.0):
    """Texto 3D fijo a la cámara; x, y en -1..1 de la imagen, alto como fracción de la altura."""
    c = bpy.data.curves.new("texto", "FONT")
    c.body, c.font, c.align_x, c.align_y = texto, bpy.data.fonts.load(FUENTE, check_existing=True), "CENTER", "CENTER"
    c.materials.append(m)
    o = pon(sc, bpy.data.objects.new("texto", c), cam)
    mh = prof * 18 / cam.data.lens
    o.location, o.scale = (x * mh * 9 / 16, y * mh, -prof), (alto * 2 * mh,) * 3
    return o


def anclado(cam, o, x, y, tam, prof=1.0):
    """Fija un objeto a la cámara; tam = escala en fracción de la media altura."""
    mh = prof * 18 / cam.data.lens
    o.parent, o.location, o.scale = cam, (x * mh * 9 / 16, y * mh, -prof), (tam * mh,) * 3
    return o


# ---------------------------------------------------------------- actores
def cansat(sc, sin=()):
    raiz = pon(sc, bpy.data.objects.new(f"cansat.{sc.name}", None))
    G = {}
    for g in PLACAS + MECANICA:
        if g not in sin:
            eje, objs = grupo(sc, FUENTES, g)
            eje.parent, eje.location.z = raiz, -CZ
            G[g] = (eje, objs)
    return raiz, G


def plano(nombre, color, alfa=1.0, fuerza=0.9):
    """Material sin sombras (gráficos en pantalla)."""
    m = bpy.data.materials.get(nombre)
    if m:
        return m
    m = bpy.data.materials.new(nombre)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    e, t, x, s = (nt.nodes.new("ShaderNode" + q) for q in ("Emission", "BsdfTransparent", "MixShader", "OutputMaterial"))
    e.inputs["Color"].default_value, e.inputs["Strength"].default_value, x.inputs[0].default_value = (*color, 1), fuerza, alfa
    nt.links.new(t.outputs[0], x.inputs[1])
    nt.links.new(e.outputs[0], x.inputs[2])
    nt.links.new(x.outputs[0], s.inputs["Surface"])
    m.diffuse_color = (*color, alfa)
    return m


def ruido(nombre, c1, c2, escala, rugoso=0.9, c3=None):
    """Material con variación de color por ruido, en coordenadas del objeto."""
    m = mat(nombre, c1, rugoso=rugoso)
    nt = m.node_tree
    if nt.nodes.get("Noise Texture"):
        return m
    co, tx, ra = nt.nodes.new("ShaderNodeTexCoord"), nt.nodes.new("ShaderNodeTexNoise"), nt.nodes.new("ShaderNodeValToRGB")
    tx.inputs["Scale"].default_value, tx.inputs["Detail"].default_value = escala, 6
    ra.color_ramp.elements[0].position, ra.color_ramp.elements[1].position = 0.36, 0.64
    ra.color_ramp.elements[0].color, ra.color_ramp.elements[1].color = (*c1, 1), (*c2, 1)
    if c3:
        ra.color_ramp.elements.new(0.5).color = (*c3, 1)
    nt.links.new(co.outputs["Object"], tx.inputs["Vector"])
    nt.links.new(tx.outputs["Fac"], ra.inputs[0])
    nt.links.new(ra.outputs[0], nt.nodes["Principled BSDF"].inputs["Base Color"])
    return m


def bisel(o, r, n=3):
    b = o.modifiers.new("bisel", "BEVEL")
    b.width, b.segments, b.limit_method = r, n, "ANGLE"
    return o


def junta(sc, objs, nombre):
    """Une mallas sueltas en una sola (para repetirla)."""
    v, c, mi, mats = [], [], [], []
    for o in objs:
        b = len(v)
        v += [tuple(o.matrix_basis @ q.co) for q in o.data.vertices]
        for x in o.data.materials:
            if x not in mats:
                mats.append(x)
        for p in o.data.polygons:
            c.append([b + i for i in p.vertices])
            mi.append(mats.index(o.data.materials[p.material_index]))
        bpy.data.objects.remove(o)
    me = bpy.data.meshes.new(nombre)
    me.from_pydata(v, [], c)
    for x in mats:
        me.materials.append(x)
    me.polygons.foreach_set("material_index", mi)
    return me


def copia(sc, me, loc, giro=0.0, esc=1.0, padre=None):
    o = pon(sc, bpy.data.objects.new(me.name, me), padre)
    o.location, o.rotation_euler, o.scale = loc, (0, 0, giro), (esc,) * 3 if isinstance(esc, (int, float)) else esc
    return o


def rebote(o, t, t1=None, giro=0.9):
    """Entrada elástica con giro 3D y salida rápida."""
    for dt, e in ((0, 0.001), (0.17, 1.14), (0.29, 0.94), (0.40, 1.03), (0.50, 1.0)):
        clave(o, "scale", t + dt, (e,) * 3)
    clave(o, "rotation_euler", t, (0.25, giro, 0))
    clave(o, "rotation_euler", t + 0.40, (0.0, -0.05 * math.copysign(1, giro), 0))
    if t1:
        clave(o, "scale", t1 - 0.14, (1,) * 3)
        clave(o, "scale", t1, (0.001,) * 3)
    for h in o.children_recursive:
        visible(h, t, t1)


def tarjeta(sc, cam, x, y, titulo, bajo, t, t1=None, color=NARANJA, ancho=0.50, alto=0.15, tam=0.058, giro=0.9):
    """Tarjeta 3D flotante con rebote. x en -1..1 del ancho, y en -1..1 del alto; medidas en medias alturas. Devuelve el soporte."""
    a = anclado(cam, pon(sc, bpy.data.objects.new("anclaje", None)), x, y, 1.0)
    s = pon(sc, bpy.data.objects.new("tarjeta", None), a)
    sombra, panel, filo = plano("tarjeta_sombra", (0, 0, 0), 0.35), plano("tarjeta_panel", (0.012, 0.022, 0.045), 0.90), plano(f"filo{color}", color)
    for w, h, m, dx, z in ((ancho, alto, sombra, 0.010, -0.02), (ancho, alto, panel, 0, 0)):
        n, r = 8, 0.022
        v = [(cx * (w / 2 - r) + r * math.cos(q) + dx, cy * (h / 2 - r) + r * math.sin(q) - dx, z) for cx, cy, q0 in ((1, 1, 0), (-1, 1, .5), (-1, -1, 1), (1, -1, 1.5)) for q in [(q0 + .5 * i / n) * math.pi for i in range(n + 1)]]
        malla(sc, "panel", v, [tuple(range(len(v)))], m, s)
    caja(sc, (-ancho / 2 + 0.016, 0, 0.004), (0.010, alto - 0.045, 0.006), filo, s)
    for txt, yy, e, m in ((titulo, 0.024 if bajo else 0, tam, plano("texto_blanco", BLANCO)), (bajo, -0.040, tam * 0.60, plano("texto_gris", (0.55, 0.64, 0.74)))):
        if txt:
            c = bpy.data.curves.new("texto", "FONT")
            c.body, c.font, c.align_x, c.align_y, c.size = txt, bpy.data.fonts.load(FUENTE, check_existing=True), "LEFT", "CENTER", e * 1.3
            c.materials.append(m)
            o = pon(sc, bpy.data.objects.new("texto", c), s)
            o.location = (-ancho / 2 + 0.040, yy + (alto / 2 - 0.075 if alto > 0.2 else 0), 0.008)
    rebote(s, t, t1, giro)
    for o in s.children_recursive:
        o.visible_shadow = False
    return s


def temblor(o, t0, t1, amp, f=1.0, cae=False):
    """Temblor de cámara: suma de senos incomensurables; cae = se apaga (golpe)."""
    for k in range(int(t0 * FPS), int(t1 * FPS) + 1):
        t = k / FPS
        a = amp * (max(0, 1 - (t - t0) / (t1 - t0)) ** 2 if cae else 1)
        clave(o, "delta_location", t, [a * (math.sin(f * w1 * t + i) + 0.6 * math.sin(f * w2 * t + 2 * i)) for i, (w1, w2) in enumerate(((7.3, 17.1), (6.1, 19.7), (8.9, 14.3)))])


def latigo(sc, cam, foco, entra=0, sale=0, d=0.17, fuerza=0.15):
    """Barrido ultrarrápido al entrar o salir de la toma (+1 derecha, -1 izquierda); lo borra el desenfoque de movimiento."""
    T = sc.frame_end / FPS
    for signo, t0, t1 in ((-entra, 0, d), (sale, T - d, T - 1 / FPS)):
        if signo:
            sc.frame_set(round(1 + (t1 if t0 == 0 else t0) * FPS))
            v = foco.matrix_world.translation - cam.matrix_world.translation
            r = v.cross(Vector((0, 0, 1))).normalized() * v.length * fuerza * signo
            n = 6
            for i in range(n + 1):
                u = i / n
                clave(foco, "delta_location", t0 + (t1 - t0) * u, r * ((1 - u) ** 2 if t0 == 0 else u * u))


def enfoca(cam, foco, f):
    cam.data.dof.use_dof, cam.data.dof.focus_object, cam.data.dof.aperture_fstop = True, foco, f


def cota(sc, a, b, texto, t, mira, alto=0.9, desvio=(0, 0, 0), padre=None, color=BLANCO, r=0.045):
    """Cota 3D: línea que se dibuja entre a y b con remates, y texto mirando a la cámara."""
    m = plano(f"cota{color}", color)
    a, b, d = Vector(a), Vector(b), Vector(desvio)
    l = linea(sc, [a + d, b + d], r, m, padre)
    dibuja(l, t, t + 0.35)
    for p in (a, b):
        visible(tubo(sc, p + d * 0.2, p + d * 1.25, r * 0.7, m, padre, n=8), t)
    c = bpy.data.curves.new("cota", "FONT")
    c.body, c.font, c.align_x, c.align_y, c.size = texto, bpy.data.fonts.load(FUENTE, check_existing=True), "CENTER", "CENTER", alto
    c.materials.append(m)
    s = pon(sc, bpy.data.objects.new("cota_texto", None), padre)
    s.location = (a + b) / 2 + d * 2.1
    q = s.constraints.new("COPY_ROTATION")
    q.target = mira
    e = pon(sc, bpy.data.objects.new("cota_rebote", None), s)
    pon(sc, bpy.data.objects.new("cota", c), e)
    rebote(e, t + 0.2)


# ---------------------------------------------------------------- escenario
def cielo(sc, z_suelo=None):
    """Degradado de cielo para la cámara."""
    nt = sc.world.node_tree
    mez = next(n for n in nt.nodes if n.type == "MIX")
    co, sep, ra = nt.nodes.new("ShaderNodeTexCoord"), nt.nodes.new("ShaderNodeSeparateXYZ"), nt.nodes.new("ShaderNodeValToRGB")
    e = ra.color_ramp.elements
    e[0].position, e[0].color, e[1].position, e[1].color = 0.0, (0.74, 0.86, 0.94, 1), 0.75, (0.05, 0.20, 0.55, 1)
    e.new(0.18).color = (0.38, 0.62, 0.86, 1)
    nt.links.new(co.outputs["Generated"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], ra.inputs[0])
    nt.links.new(ra.outputs[0], next(i for i in mez.inputs if i.identifier == "B_Color"))


def nube_malla(sc, semilla):
    me = bpy.data.meshes.get(f"nube{semilla}")
    if me:
        return me
    g, m, objs = random.Random(semilla), mat("nube", (0.95, 0.96, 0.98), 0.12, rugoso=1), []
    for i in range(16):
        x = g.uniform(-1, 1)
        o = bola(sc, g.uniform(0.22, 0.46) * (1.15 - abs(x)), m, None, 14)
        o.location = (x, g.uniform(-0.32, 0.32), g.uniform(-0.05, 0.22) * (1.2 - abs(x)))
        o.scale.z = 0.75
        o.matrix_basis = Matrix.LocRotScale(o.location, None, o.scale)
        objs.append(o)
    me = junta(sc, objs, f"nube{semilla}")
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    return me


def nubes(sc, n, rmin, rmax, zmin, zmax, tam, vel=0.0, centro=(0, 0), semilla=1):
    """Nubes repartidas en un anillo; con vel suben en bucle (caída del CanSat) y dan paralaje."""
    g = random.Random(semilla)
    for i in range(n):
        a, d, z = g.uniform(0, 6.283), rmin + (rmax - rmin) * g.random() ** 0.7, g.uniform(zmin, zmax)
        e = tam * g.uniform(0.6, 1.5) * (0.5 + d / rmax)
        o = copia(sc, nube_malla(sc, i % 4), (centro[0] + d * math.cos(a), centro[1] + d * math.sin(a), z), g.uniform(0, 6.28), (e, e * 0.8, e * 0.55))
        if vel:
            H = zmax - zmin
            for k in range(0, sc.frame_end + 2):
                clave(o, "location", (k - 1) / FPS, zmin + (z - zmin + vel * k / FPS) % H, 2)
            sin_salto(o)


def arboles(sc, n, rmin, rmax, z=0.0, semilla=5):
    g = random.Random(semilla)
    mallas = []
    for v in range(4):
        me = bpy.data.meshes.get(f"arbol{v}")
        if not me:
            q, objs = random.Random(v), []
            hoja = ruido(f"hoja{v % 2}", (0.025, 0.13, 0.05), (0.07, 0.24, 0.08), 9)
            objs.append(tubo(sc, (0, 0, -0.05), (0, 0, 0.45), 0.035, mat("tronco", (0.18, 0.10, 0.05)), n=10, r2=0.02))
            pisos = 5 + v % 2
            for k in range(pisos):
                z0, r0 = 0.16 + 0.74 * k / pisos, 0.235 * (1 - 0.80 * k / pisos)
                nn = 26
                vs = [((r0 * (1.0 if i % 2 else 0.72) * q.uniform(0.88, 1.1)) * math.cos(6.2832 * i / nn), (r0 * (1.0 if i % 2 else 0.72) * q.uniform(0.88, 1.1)) * math.sin(6.2832 * i / nn), z0 - (0.035 if i % 2 else 0)) for i in range(nn)]
                vs += [(0, 0, z0 + 0.27 * (1 - 0.35 * k / pisos)), (0, 0, z0 + 0.05)]
                objs.append(malla(sc, "copa", vs, [(i, (i + 1) % nn, nn) for i in range(nn)] + [((i + 1) % nn, i, nn + 1) for i in range(nn)], hoja))
            me = junta(sc, objs, f"arbol{v}")
        mallas.append(me)
    for i in range(n):
        a, d = g.uniform(0, 6.283), rmin + (rmax - rmin) * g.random()
        e = g.uniform(330, 760)
        copia(sc, mallas[i % 4], (d * math.cos(a), d * math.sin(a), z), g.uniform(0, 6.28), (e, e, e * g.uniform(0.85, 1.25)))


def hierba(sc, radio, n=90, centro=(0, 0), libre=0.0):
    """Parches de hierba, flores y piedras cerca de la cámara."""
    me = bpy.data.meshes.get("hierba")
    if not me:
        g, v, c, mi = random.Random(2), [], [], []
        for _ in range(420):
            x, y, a, h, w = g.uniform(-30, 30), g.uniform(-30, 30), g.uniform(0, 6.28), g.uniform(3, 8.5), g.uniform(0.22, 0.42)
            dx, dy, cx, cy = w * math.cos(a), w * math.sin(a), g.uniform(-2.2, 2.2), g.uniform(-2.2, 2.2)
            b = len(v)
            v += [(x - dx, y - dy, -0.3), (x + dx, y + dy, -0.3), (x + dx * .7 + cx * .35, y + dy * .7 + cy * .35, h * .55), (x - dx * .7 + cx * .35, y - dy * .7 + cy * .35, h * .55), (x + cx, y + cy, h)]
            c += [(b, b + 1, b + 2, b + 3), (b + 3, b + 2, b + 4)]
            mi += [g.random() < 0.35] * 2
        for _ in range(9):
            x, y, h = g.uniform(-28, 28), g.uniform(-28, 28), g.uniform(5, 9)
            b = len(v)
            v += [(x + 0.9 * math.cos(q * 1.0472), y + 0.9 * math.sin(q * 1.0472), h + 0.3 * (q % 2)) for q in range(6)]
            c.append(tuple(range(b, b + 6)))
            mi.append(2)
        me = bpy.data.meshes.new("hierba")
        me.from_pydata(v, [], c)
        for q in (mat("brizna", (0.10, 0.30, 0.06)), mat("brizna2", (0.24, 0.42, 0.09)), mat("flor", (0.95, 0.75, 0.15))):
            me.materials.append(q)
        me.polygons.foreach_set("material_index", [int(q) for q in mi])
    pie = bpy.data.meshes.get("piedra")
    if not pie:
        g, o = random.Random(6), bola(sc, 1, ruido("roca", (0.22, 0.21, 0.20), (0.42, 0.40, 0.37), 2.5), None, 9)
        for q in o.data.vertices:
            q.co *= g.uniform(0.78, 1.12)
        pie = junta(sc, [o], "piedra")
    g = random.Random(8)
    for i in range(n):
        a, d = g.uniform(0, 6.283), radio * math.sqrt(g.random())
        x, y = centro[0] + d * math.cos(a), centro[1] + d * math.sin(a)
        if math.hypot(x - centro[0], y - centro[1]) > libre:
            copia(sc, me, (x, y, 0), g.uniform(0, 6.28), g.uniform(0.8, 1.3))
            if i % 4 == 0:
                e = g.uniform(1.5, 7)
                copia(sc, pie, (x + 9, y - 7, 0.2 * e), a, (e, e * 1.2, e * 0.65))


def terreno(sc, z=0.0, plano_=700):
    n, L = 110, 16000
    rng = np.random.default_rng(3)
    g = np.linspace(-1, 1, n)
    g = np.sign(g) * np.abs(g) ** 2.0 * L
    X, Y = np.meshgrid(g, g, indexing="ij")
    R, Z = np.hypot(X, Y), np.zeros_like(X)
    for f, a in ((1 / 5200, 900), (1 / 2300, 380), (1 / 900, 90)):
        p = rng.uniform(0, 6.28, 4)
        Z += a * (np.sin(X * f * 6.28 + p[0]) * np.cos(Y * f * 5.1 + p[1]) + 0.6 * np.sin((X + Y) * f * 4.2 + p[2]))
    Z = z + np.maximum(Z, -200) * np.clip((R - plano_) / 6500, 0, 1) ** 1.3
    v = np.stack([X, Y, Z], -1).reshape(-1, 3)
    c = [(i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1) for i in range(n - 1) for j in range(n - 1)]
    return malla(sc, "terreno", v, c, ruido("pradera", (0.055, 0.17, 0.035), (0.21, 0.31, 0.07), 0.0045, c3=(0.11, 0.24, 0.05)), suave=True)


def anillo(sc, R, r, m, padre=None, n=64, k=10):
    v = [((R + r * math.cos(b)) * math.cos(a), (R + r * math.cos(b)) * math.sin(a), r * math.sin(b)) for a in np.linspace(0, 2 * math.pi, n, False) for b in np.linspace(0, 2 * math.pi, k, False)]
    return malla(sc, "anillo", v, [(i * k + j, ((i + 1) % n) * k + j, ((i + 1) % n) * k + (j + 1) % k, i * k + (j + 1) % k) for i in range(n) for j in range(k)], m, padre, True)


# ---------------------------------------------------------------- actores
def dron(sc):
    raiz = pon(sc, bpy.data.objects.new("dron", None))
    osc, neg, nar, met = mat("dron", (0.07, 0.08, 0.10), rugoso=0.35), mat("dron_negro", (0.015, 0.015, 0.018), rugoso=0.6), mat("dron_acento", NARANJA, rugoso=0.35), mat("aluminio", (0.6, 0.63, 0.67), rugoso=0.3)
    bisel(caja(sc, (0, 0, 0), (13, 9, 3.4), osc, raiz), 0.8)
    bisel(caja(sc, (0, 0, 2.2), (9, 6.4, 1.4), nar, raiz), 0.5)
    bisel(caja(sc, (0, 0, 3.4), (6.4, 4.2, 1.6), neg, raiz), 0.3)                       # batería y cinta
    caja(sc, (0, 0, 3.5), (1.1, 4.5, 1.75), nar, raiz)
    tubo(sc, (-3.8, 0, 2.6), (-3.8, 0, 6.6), 0.22, neg, raiz)
    tubo(sc, (-3.8, 0, 6.4), (-3.8, 0, 6.9), 1.4, neg, raiz, n=30)                    # antena GPS
    for x in (-5.4, 5.4):
        for y in (-3.4, 3.4):
            tubo(sc, (x, y, 1.6), (x, y, 1.95), 0.33, met, raiz, n=6)
    gim = pon(sc, bpy.data.objects.new("gimbal", None), raiz)                          # cámara
    gim.location = (0, 5.6, -0.9)
    bola(sc, 1.25, neg, gim, 20)
    tubo(sc, (0, 0.8, 0), (0, 1.55, 0), 0.72, osc, gim)
    tubo(sc, (0, 1.5, 0), (0, 1.6, 0), 0.50, mat("lente", (0.02, 0.05, 0.12), rugoso=0.05), gim)
    for sx in (-1, 1):
        for sy in (-1, 1):
            q = Vector((14 * sx, 13 * sy, 1.5))
            tubo(sc, (4 * sx, 3 * sy, 0.4), q, 0.85, neg, raiz, r2=0.62)
            linea(sc, [(4.5 * sx, 3.4 * sy, 1.35), (9 * sx, 8.1 * sy, 2.0), (13 * sx, 12.0 * sy, 2.2)], 0.13, nar, raiz)
            tubo(sc, (q.x, q.y, 0.2), (q.x, q.y, 1.5), 1.35, neg, raiz)
            tubo(sc, (q.x, q.y, 1.6), (q.x, q.y, 2.9), 1.5, nar, raiz, r2=1.35)
            for a in range(9):
                w = a * 2 * math.pi / 9
                caja(sc, (q.x + 1.2 * math.cos(w), q.y + 1.2 * math.sin(w), 1.55), (0.3, 0.3, 0.5), mat("cobre", (0.72, 0.36, 0.14), rugoso=0.3), raiz)
            tubo(sc, (q.x, q.y, 2.9), (q.x, q.y, 3.9), 0.35, met, raiz, r2=0.2)
            bola(sc, 0.34, plano("led_v" if sy > 0 else "led_r", (0.1, 1, 0.3) if sy > 0 else (1, 0.08, 0.05), 1, 3), raiz, 10).location = (q.x * 1.09, q.y * 1.09, 0.7)
            h = pon(sc, bpy.data.objects.new("helice", None), raiz)
            h.location = (q.x, q.y, 3.4)
            v, c, n = [], [], 14                                                        # pala con torsión y cuerda variable
            for lado in (1, -1):
                for i in range(n + 1):
                    u = i / n
                    cu, tor = (0.35 + 1.25 * math.sin(math.pi * min(1, u * 1.05)) ** 0.7) * (1 - 0.35 * u), 0.55 * (1 - 0.7 * u)
                    for b in (-0.5, 0.5):
                        v.append((lado * 8.4 * u, lado * cu * b, cu * b * tor))
                b0 = 0 if lado > 0 else 2 * (n + 1)
                c += [(b0 + 2 * i, b0 + 2 * i + 2, b0 + 2 * i + 3, b0 + 2 * i + 1) for i in range(n)]
            malla(sc, "pala", v, c, neg, h, True)
            for k in range(0, sc.frame_end + 2):
                clave(h, "rotation_euler", (k - 1) / FPS, (0, 0, sx * sy * 1.9 * k))
        pinza = pon(sc, bpy.data.objects.new(f"pinza{sx}", None), raiz)
        bisel(caja(sc, (3.75 * sx, 0, -4.0), (0.6, 2.6, 5.2), nar, pinza), 0.15)
        bisel(caja(sc, (3.5 * sx, 0, -6.4), (0.5, 2.2, 0.5), neg, pinza), 0.1)
        tubo(sc, (3.75 * sx, -1.6, -1.7), (3.75 * sx, 1.6, -1.7), 0.3, met, pinza)
        tubo(sc, (5.6 * sx, -5, -1.4), (7.2 * sx, -5, -8.8), 0.3, neg, raiz)          # tren de aterrizaje
        tubo(sc, (5.6 * sx, 4, -1.4), (7.2 * sx, 4, -8.8), 0.3, neg, raiz)
        tubo(sc, (7.2 * sx, -8, -8.8), (7.2 * sx, 7.5, -8.8), 0.35, neg, raiz)
    return raiz


def estacion(sc, loc, giro=0.0, mira=None):
    """Estación en tierra: maleta con pantalla y antena Yagi sobre trípode que sigue a `mira`. Devuelve (raíz, soporte de la pantalla)."""
    raiz = pon(sc, bpy.data.objects.new("estacion", None))
    raiz.location, raiz.rotation_euler = loc, (0, 0, giro)
    osc, met, nar, neg = mat("equipo", (0.05, 0.06, 0.08), rugoso=0.55), mat("aluminio", (0.6, 0.63, 0.67), rugoso=0.3), mat("dron_acento", NARANJA, rugoso=0.35), mat("dron_negro", (0.015, 0.015, 0.018), rugoso=0.6)
    for a in (90, 210, 330):
        u = Vector((math.cos(math.radians(a)), math.sin(math.radians(a)), 0))
        tubo(sc, Vector((0, 0, 72)) + u * 2, u * 22 + Vector((0, 0, 26)), 1.35, osc, raiz)
        tubo(sc, u * 21 + Vector((0, 0, 28)), u * 35, 0.95, met, raiz)
        tubo(sc, u * 20.4 + Vector((0, 0, 29.5)), u * 22.6 + Vector((0, 0, 25)), 1.9, nar, raiz)
        tubo(sc, u * 34 + Vector((0, 0, 1.6)), u * 35.6 + Vector((0, 0, -0.5)), 1.7, neg, raiz)
        tubo(sc, (0, 0, 44), u * 15 + Vector((0, 0, 42)), 0.5, met, raiz)
    tubo(sc, (0, 0, 40), (0, 0, 121), 1.4, met, raiz)
    tubo(sc, (0, 0, 68), (0, 0, 75), 3.0, osc, raiz)
    tubo(sc, (0, 0, 119), (0, 0, 124), 2.3, nar, raiz)
    yagi = pon(sc, bpy.data.objects.new("yagi", None), raiz)
    yagi.location, yagi.rotation_euler = (0, 0, 125), (0, math.radians(-38), 0)
    if mira:
        c = yagi.constraints.new("TRACK_TO")
        c.target, c.track_axis, c.up_axis = mira, "TRACK_X", "UP_Z"
    caja(sc, (19, 0, 0), (68, 1.5, 1.5), nar, yagi)
    for i, x in enumerate((-13, -3, 8, 20, 33, 47)):
        tubo(sc, (x, -9.0 + i * .35, 1.0), (x, 9.0 - i * .35, 1.0), 0.42, met, yagi)
        caja(sc, (x, 0, 1.0), (1.6, 2.2, 1.2), neg, yagi)
    linea(sc, [(-3, 0, -1), (-10, 0, -4), (-7, 2, -14)], 0.45, neg, yagi)
    linea(sc, [(1.8, 1, 112), (3.2, 2, 95), (1.6, 2.2, 80), (3.5, 3, 60), (9, 4, 30), (13, 2, 8), (18, 0, 2.5), (21, -4, 8), (19, -6, 17)], 0.45, neg, raiz)   # cable coaxial
    bisel(caja(sc, (44, -8, 17), (52, 36, 32), osc, raiz), 2)
    for z in (8, 17, 26):
        caja(sc, (44, 10.2, z), (44, 0.8, 1.6), neg, raiz)
    for x in (26, 62):
        bisel(caja(sc, (x, 10.8, 30), (5, 1.6, 7), nar, raiz), 0.5)
    bisel(caja(sc, (44, -8, 34.3), (53, 37, 2.2), neg, raiz), 0.6)
    for f in range(4):                                                                  # teclado
        for k in range(13):
            bisel(caja(sc, (27.5 + k * 2.75, 6 - f * 2.75, 35.9), (2.3, 2.3, 0.8), osc if (f, k) not in ((0, 0), (3, 12)) else nar, raiz), 0.2, 1)
    tubo(sc, (17, -6, 17), (19.5, -6, 17), 1.1, mat("laton", (0.75, 0.55, 0.2), rugoso=0.25), raiz)
    pan = pon(sc, bpy.data.objects.new("pantalla", None), raiz)
    pan.location, pan.rotation_euler = (44, -14, 36), (math.radians(80), 0, 0)
    bisel(caja(sc, (0, 16, -1.2), (51, 33, 2.0), osc, pan), 0.9)
    caja(sc, (0, 16, 0), (46.5, 28.5, 0.1), plano("pantalla_fondo", (0.008, 0.022, 0.045)), pan)
    return raiz, pan


def tablero(sc, pan, t0):
    """Tablero de datos en la pantalla de la estación."""
    def texto(s, x, y, h, m, t):
        c = bpy.data.curves.new("texto", "FONT")
        c.body, c.font, c.align_y, c.size = s, bpy.data.fonts.load(FUENTE, check_existing=True), "CENTER", h
        c.materials.append(m)
        o = pon(sc, bpy.data.objects.new("texto", c), pan)
        o.location = (x, y, 0.35)
        visible(o, t)
    bl, gr = plano("texto_blanco", BLANCO), plano("texto_gris", (0.55, 0.64, 0.74))
    texto("TECSPACE", -21.5, 27.4, 2.4, plano("t_nar", NARANJA), 0)
    texto("datos de ejemplo", 6.5, 27.4, 1.7, gr, 0)
    for i, (n, col, f, ph) in enumerate((("ALTURA", (0.25, 0.7, 1.0), 0.0, 0), ("TEMPERATURA", (1.0, 0.45, 0.12), 0.30, 1), ("INCLINACIÓN", (0.25, 1.0, 0.5), 0.9, 2))):
        y, m = 20.6 - i * 7.4, plano(f"t{i}", col)
        texto(n, -21.5, y + 1.6, 2.0, gr, t0 + 0.15 * i)
        caja(sc, (8.5, y, 0.2), (28, 5.6, 0.1), plano("rejilla", (0.02, 0.05, 0.09)), pan)
        o = linea(sc, [(-5 + k * 0.45, y + (1.9 - 3.6 * k / 60 if i == 0 else 1.7 * math.sin(k * f * 0.55 + ph)), 0.5) for k in range(60)], 0.24, m, pan)
        dibuja(o, t0 + 0.15 * i, t0 + 0.15 * i + 1.6)


def sin_salto(o, eje=None):
    """En los bucles, el salto de vuelta queda constante: el desenfoque de movimiento no deja una raya de lado a lado."""
    for cb in o.animation_data.action.layers[0].strips[0].channelbags:
        for f in cb.fcurves:
            if f.data_path == "location":
                k = f.keyframe_points
                y = [p.co.y for p in k]
                paso = sorted(abs(b - a) for a, b in zip(y, y[1:]))[len(y) // 2] if len(y) > 2 else 0
                for p, a, b in zip(k, y, y[1:]):
                    p.interpolation = "CONSTANT" if abs(b - a) > 6 * paso + 0.5 else "LINEAR"


def viento(sc, t0, t1, radio=14, alto=60, n=46, vel=95, centro=(0, 0, 0)):
    """Rayas que suben: dan velocidad a la caída."""
    m = plano("raya", (0.95, 0.97, 1.0), 0.20)
    for _ in range(n):
        a, d, f = random.uniform(0, 6.28), random.uniform(radio * .55, radio * 1.6), random.random()
        o = tubo(sc, (0, 0, 0), (0, 0, random.uniform(1.5, 4)), 0.022, m, n=5)
        o.location = (centro[0] + d * math.cos(a), centro[1] + d * math.sin(a), 0)
        for k in range(int(t0 * FPS), int(t1 * FPS) + 1):
            z = (f * alto + vel * k / FPS) % alto - alto / 2
            clave(o, "location", k / FPS, centro[2] + z, 2)
        sin_salto(o)
        visible(o, t0, t1)


N_T, N_S, GAJOS = 48, 10, 8
# z del borde, desplazamiento en y, radio, altura de la copa, arrugas, confluencia de cordones, guía de la cinta (y, z)
VUELO = {"plegado": (8.9, 0.2, 1.7, 2.3, 0.25, (0.2, 8.9), (0.0, 9.0)), "fuera": (13.6, 5.0, 1.8, 4.5, 0.35, (3.6, 12.6), (1.2, 12.0)),
         "estirado": (39, 0.6, 1.5, 13, 0.30, (0.6, 18.5), (0.5, 12.5)), "medio": (40, 0.3, 4.5, 11, 0.25, (0.3, 18.5), (0.5, 12.5)),
         "rebote": (37, 0.0, 12.0, 5.0, 0.05, (0.0, 18.5), (0.5, 12.5)), "abierto": (38.5, 0.0, 10.5, 7.6, 0.05, (0.0, 18.5), (0.5, 12.5)),
         "pulso": (38.2, 0.0, 11.1, 6.9, 0.07, (0.0, 18.5), (0.5, 12.5)),
         "medio_caido": (20, 12.0, 9.0, 5.0, 0.35, (4.0, 14.0), (2.0, 12.3)), "caido": (0.6, 24.0, 11.5, 2.4, 0.55, (9.0, 4.0), (3.4, 11.5))}


def forma(e):
    """Vértices de la tela y de los cordones (ejes del CanSat, z desde su base) para un estado."""
    zb, dy, R, H, arr, (cy, cz), (gy, gz) = VUELO[e]
    v = []
    for i in range(N_S + 1):
        f = i / N_S * math.pi / 2
        for j in range(N_T):
            a = 2 * math.pi * j / N_T
            gajo = abs(math.sin(a * GAJOS / 2))
            r = R * math.sin(f) * (1 + 0.07 * gajo + arr * math.sin(5 * a + 7 * f) * 0.8 * math.sin(f))
            v.append((r * math.cos(a), dy + r * math.sin(a), zb + H * math.cos(f) + arr * 0.9 * math.sin(3 * a + 9 * f) - 0.05 * R * gajo * (f > 1.5)))
    borde = v[-N_T:]
    caminos = [[(0, -1.0, 9.3), (0, gy, gz), (0, cy, cz)]] + [[(0, cy, cz), borde[k * N_T // GAJOS]] for k in range(GAJOS)]
    for c in caminos:
        for i, p in enumerate(c):
            d = (Vector(c[min(i + 1, len(c) - 1)]) - Vector(c[max(i - 1, 0)])).normalized()
            q = d.to_track_quat("Z", "Y")
            g = 0.13 if len(c) == 3 else 0.05
            v += [Vector(p) + q @ Vector((g * math.cos(k * math.pi / 3), g * math.sin(k * math.pi / 3), 0)) for k in range(6)]
    return v, [len(c) for c in caminos]


def paracaidas(sc, raiz, momentos):
    """Paracaídas con formas clave. momentos = [(segundo, estado)]."""
    v, tramos = forma(momentos[0][1])
    c = [(i * N_T + j, i * N_T + (j + 1) % N_T, (i + 1) * N_T + (j + 1) % N_T, (i + 1) * N_T + j) for i in range(N_S) for j in range(N_T)]
    b, tela = (N_S + 1) * N_T, len(c)
    for n in tramos:
        c += [(b + i * 6 + k, b + i * 6 + (k + 1) % 6, b + (i + 1) * 6 + (k + 1) % 6, b + (i + 1) * 6 + k) for i in range(n - 1) for k in range(6)]
        b += 6 * n
    o = malla(sc, "paracaidas", v, c, mat("tela_naranja", (1.0, 0.30, 0.04), rugoso=0.8), raiz, True)
    o.location.z = -CZ
    o.data.materials.append(mat("tela_blanca", (0.92, 0.92, 0.9), rugoso=0.8))
    o.data.materials.append(mat("cordon", (0.85, 0.85, 0.8)))
    for k, p in enumerate(o.data.polygons):
        p.material_index = 2 if k >= tela else (k % N_T) * GAJOS // N_T % 2
    o.shape_key_add(name="base")
    for e in dict.fromkeys(e for _, e in momentos):
        k = o.shape_key_add(name=e)
        k.data.foreach_set("co", np.array([tuple(p) for p in forma(e)[0]], "f4").ravel())
        for t, x in momentos:
            clave(k, "value", t, float(x == e))
    return o


def visible_grupo(objs, desde, hasta):
    for o in objs:
        if o.type in ("MESH", "CURVE"):
            visible(o, desde, hasta)


def fantasma(objs, t):
    """Cambia la pieza maciza por una copia translúcida desde t."""
    m = mat("fantasma", (0.45, 0.55, 0.70), alfa=0.10)
    for o in list(objs):
        if o.type == "MESH":
            f = o.copy()
            f.data = o.data.copy()
            f.data.materials.clear()
            f.data.materials.append(m)
            f.data.polygons.foreach_set("material_index", [0] * len(f.data.polygons))
            o.users_collection[0].objects.link(f)
            visible(o, 0, t)
            visible(f, t)



# ---------------------------------------------------------------- tomas
ABIERTAS = ("puerta_giratoria", "palanca", "m2_eje")


def caida(sc, vel=900, n=26, zmin=-2600):
    """Cielo que pasa: nubes en bucle a distintas distancias y suelo lejano."""
    cielo(sc)
    terreno(sc, zmin - 2600)
    nubes(sc, n, 420, 2600, zmin, -zmin, 330, vel, semilla=3)


def t01():                                                                  # gancho: el dron suelta el CanSat
    sc, cam, foco = toma("t01", 4.0, CIELO, 30)
    cielo(sc)
    terreno(sc, -2600)
    arboles(sc, 150, 100, 3800, -2600)
    nubes(sc, 16, 700, 4200, -900, 700, 420)
    d, (c, _) = dron(sc), cansat(sc)
    for k in range(-1, sc.frame_end + 1):
        s = k / FPS
        t = max(0, s - 1.15)
        z = -8.6 - 30 * t * t
        clave(c, "location", s, (0, 0, z))
        clave(c, "rotation_euler", s, (0.16 * t * t, 0.20 * t * t, 0.4 * t))
        clave(d, "location", s, (0.5 * math.sin(s * 2.1), 0.3 * math.sin(s * 3.2), 0.4 * math.sin(s * 2.7) + 2.5 * min(t, 1)))
        a = min(1, t / 1.0)
        clave(cam, "location", s, Vector((27, 50, -30)).lerp(Vector((13, 26, z * 0.62 + 6)), a * a * (3 - 2 * a)))
        clave(foco, "location", s, (0, 0, -5 if t == 0 else -5 + (z + 5) * min(1, 0.35 + t)))
    for o in sc.objects:
        if o.name.startswith("pinza"):
            s = -1 if "-" in o.name else 1
            clave(o, "location", 0.95, (0, 0, 0))
            clave(o, "location", 1.12, (2.4 * s, 0, 0))
    temblor(cam, 0, 1.15, 0.12)
    temblor(cam, 1.15, 4.0, 0.42, 1.6)


def lata(sc, x):
    al, tapa = mat("lata", (0.02, 0.22, 0.42), rugoso=0.22), mat("aluminio_brillo", (0.75, 0.77, 0.80), rugoso=0.22)
    al.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 0.75
    tapa.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 1.0
    perfil = [(0, 0.35), (1.9, 0.30), (2.35, 0.0), (2.55, 0.05), (3.0, 0.55), (3.25, 1.0), (3.3, 1.4), (3.3, 10.4), (3.2, 10.8), (2.75, 11.6), (2.62, 11.85), (2.70, 12.0), (2.72, 12.15), (2.62, 12.2), (2.52, 12.1), (2.45, 11.75), (2.3, 11.72), (0, 11.75)]
    n = 96
    v = [(x + r * math.cos(6.28319 * j / n), r * math.sin(6.28319 * j / n), z) for r, z in perfil for j in range(n)]
    c = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(len(perfil) - 1) for j in range(n)]
    o = malla(sc, "lata", v, c, tapa, None, "arista")
    o.data.materials.append(al)
    for k, p in enumerate(o.data.polygons):
        p.material_index = int(6 <= k // n <= 6)
    bl = mat("franja", (0.93, 0.94, 0.95), rugoso=0.3)
    for z0, z1, m in ((7.7, 8.0, bl), (4.0, 4.3, bl), (8.15, 8.25, mat("dron_acento", NARANJA)), (3.75, 3.85, mat("dron_acento", NARANJA))):
        tubo(sc, (x, 0, z0), (x, 0, z1), 3.312, m, n=96)
    lengua = anillo(sc, 0.52, 0.09, tapa, n=30)                             # anilla
    lengua.location, lengua.scale = (x + 0.45, 0.25, 11.92), (1.35, 0.95, 0.8)
    tubo(sc, (x, 0, 11.75), (x, 0, 11.98), 0.17, tapa)
    gota = mat("gota", (0.75, 0.86, 0.95), rugoso=0.03)
    gota.node_tree.nodes["Principled BSDF"].inputs["Transmission Weight"].default_value = 0.85
    me, g = junta(sc, [bola(sc, 1, gota, None, 10)], "gota"), random.Random(5)
    for _ in range(170):
        a, z, e = g.uniform(0, 6.28), g.uniform(1.5, 10.2), g.uniform(0.04, 0.12)
        q = copia(sc, me, (x + 3.31 * math.cos(a), 3.31 * math.sin(a), z), a, (e * 0.45, e, e * g.uniform(1.0, 1.7)))
        q.data.polygons.foreach_set("use_smooth", [True] * len(me.polygons))


def t02():                                                                  # qué es: junto a una lata, con cotas
    sc, cam, foco = toma("t02", 4.5, (0.035, 0.045, 0.065), 50)
    c, _ = cansat(sc)
    c.location = (-4.4, 0, CZ)
    piso = mat("piso", (0.05, 0.06, 0.08), rugoso=0.22)
    tubo(sc, (0, 0, -1.4), (0, 0, 0), 14, piso, n=128)
    anillo(sc, 14, 0.10, plano("filo_piso", NARANJA, 1, 1.6), n=128).location.z = -0.35
    tubo(sc, (0, 0, -3), (0, 0, -1.4), 60, mat("piso2", (0.02, 0.025, 0.035), rugoso=0.35), n=96)
    lata(sc, 4.8)
    clave(c, "rotation_euler", 0, (0, 0, -0.9))
    clave(c, "rotation_euler", 1.0, (0, 0, -0.1))
    clave(c, "rotation_euler", 4.5, (0, 0, 0.35))
    foco.location = (-2.2, 0, 6.0)
    clave(cam, "location", 0, (-22, 84, 30))
    clave(cam, "location", 0.7, (-7, 66, 16))
    clave(cam, "location", 4.5, (5, 62, 12))
    cota(sc, (-8.3, 0, 0), (-8.3, 0, 12.2), "122 mm", 1.5, cam, 1.25, (-2.1, 0, 0), r=0.07)
    cota(sc, (-7.7, 0, 13.0), (-1.1, 0, 13.0), "66 mm", 1.9, cam, 1.25, (0, 0, 0.65), r=0.07)
    temblor(cam, 0, 4.5, 0.05, 0.5)
    latigo(sc, cam, foco, 1, 1)


def t03():                                                                  # potencia: rayos X y corriente en dos caminos
    sc, cam, foco = toma("t03", 7.0, NOCHE, 50)
    c, G = cansat(sc, ABIERTAS)
    for g in ("tapa_frontal", "m3_frente"):
        e = G[g][0]
        clave(e, "location", 0.3, (0, 0, -CZ))
        clave(e, "location", 1.1, (12, 12, -CZ))
        visible_grupo(G[g][1], 0, 1.15)
    for g in ("cuerpo", "bahia", "cuna", "cubierta"):
        fantasma(G[g][1], 0.7)
    v33, v5, bat = plano("v33", (0.08, 0.50, 1.0), 1, 1.6), plano("v5", (1.0, 0.36, 0.03), 1, 1.6), plano("vbat", (1.0, 0.80, 0.12), 1, 1.6)
    z = lambda w: w - CZ
    rutas = [([(0.6, 1.9, z(0.8)), (1.5, 2.6, z(0.8)), (1.5, 2.6, z(1.9)), (0.9, 1.2, z(1.95))], bat, 0.9),
             ([(0.9, 1.2, z(1.95)), (-1.2, 2.6, z(1.95)), (-1.2, 2.6, z(2.75)), (0, 1.6, z(3.0))], v33, 2.3),
             ([(-1.2, 2.6, z(2.75)), (-1.2, 2.6, z(4.3)), (0, 1.4, z(4.35))], v33, 2.7),
             ([(0.9, 1.2, z(1.95)), (1.8, 2.6, z(1.95)), (1.8, 2.6, z(6.4)), (0.5, 2.0, z(6.7))], v5, 3.7)]
    for p, m, t in rutas:
        dibuja(linea(sc, p, 0.055, m, c), t, t + 0.6)
        largo = [0.0]
        for a, b in zip(p, p[1:]):
            largo.append(largo[-1] + (Vector(b) - Vector(a)).length)
        nq = max(4, round(largo[-1] / 0.7))
        for q in range(nq):
            b = bola(sc, 0.125, m, c, 10)
            for k in range(int((t + 0.6) * FPS), sc.frame_end + 1):
                s = (2.2 / largo[-1] * k / FPS + q / nq) % 1 * largo[-1]
                i = min(max(1, int(np.searchsorted(largo, s))), len(p) - 1)
                clave(b, "location", k / FPS, Vector(p[i - 1]).lerp(Vector(p[i]), (s - largo[i - 1]) / (largo[i] - largo[i - 1])))
            sin_salto(b)
            visible(b, t + 0.6)
    tarjeta(sc, cam, -0.47, 0.70, "3,3 V", "pensar", 2.4, color=(0.08, 0.50, 1.0), giro=0.9)
    tarjeta(sc, cam, 0.47, 0.70, "5 V", "mover", 3.8, color=NARANJA, giro=-0.9)
    tarjeta(sc, cam, 0.0, 0.525, "138 mA", "consumo calculado", 4.9, color=(1.0, 0.80, 0.12), ancho=0.56, giro=1.2)
    ina = centro(sc, G["pds"][1], "pds_U4")
    for i in range(3):
        r = anillo(sc, 0.32, 0.03, plano("pulso", (1.0, 0.80, 0.12), 1, 1.6))
        r.location = ina + Vector((0, 0, 0.12))
        clave(r, "scale", 4.8 + i * 0.7, (0.3,) * 3)
        clave(r, "scale", 5.5 + i * 0.7, (2.4,) * 3)
        visible(r, 4.8 + i * 0.7, 5.5 + i * 0.7)
    foco.location = (0, 0, 1.2)
    clave(cam, "location", 0, (14, 60, 14))
    clave(cam, "location", 0.75, (7, 28, 5.5))
    clave(cam, "location", 7, (-7, 26, 4.5))
    temblor(cam, 0.75, 1.3, 0.25, 2, cae=True)
    latigo(sc, cam, foco, 1, -1)


def t04():                                                                  # el dron sube; la antena lo sigue
    sc, cam, foco = toma("t04", 4.0, CIELO, 26)
    cielo(sc)
    terreno(sc)
    arboles(sc, 170, 620, 3600)
    nubes(sc, 14, 1800, 6000, 900, 2600, 620)
    d, (c, _) = dron(sc), cansat(sc)
    tablero(sc, estacion(sc, (0, 0, 0), math.radians(180), d)[1], 0.2)
    hierba(sc, 260, 150, (20, 90), 0)
    c.parent, c.location = d, (0, 0, -8.6)
    d.scale = (1.5,) * 3
    for k in range(-1, sc.frame_end + 1):
        t = k / FPS
        clave(d, "location", t, (-62 + 5 * math.sin(1.3 * t), -46 - 14 * t, 34 + 9 * t + 15 * t * t))
        clave(d, "rotation_euler", t, (0.06 * math.sin(2.2 * t) - 0.05, 0.05 * math.sin(1.7 * t), 0.3 + 0.1 * t))
    clave(cam, "location", 0, (96, 200, 22))
    clave(cam, "location", 4, (30, 214, 15))
    clave(foco, "location", 0, (-26, -10, 72))
    clave(foco, "location", 1.4, (-28, -20, 96))
    clave(foco, "location", 4, (-44, -60, 200))
    temblor(cam, 0, 4, 0.35, 0.6)
    latigo(sc, cam, foco, -1, 0)


def giro(t):
    """Inclinación del CanSat en la caída (rad): cabeceo, alabeo y guiñada."""
    return Euler((0.55 * math.sin(1.9 * t), 0.42 * math.sin(1.35 * t + 0.8), 0.9 * t))


def t05():                                                                  # se suelta: velocidad, y zoom de golpe hacia adentro
    sc, cam, foco = toma("t05", 1.75, CIELO, 32)
    caida(sc, 1500)
    c, _ = cansat(sc)
    for k in range(-1, sc.frame_end + 1):
        clave(c, "rotation_euler", k / FPS, giro(k / FPS))
    viento(sc, 0, 1.75, 11, 80, 34, 260)
    clave(cam, "location", 0, (26, 58, 34))
    clave(cam, "location", 1.45, (17, 42, 14))
    clave(cam, "location", 1.75, (3, 9, 2))
    temblor(cam, 0, 1.75, 0.45, 1.7)


def centro(sc, objs, nombre):
    sc.view_layers[0].update()
    p = np.array([o.matrix_world @ Vector(v) for o in objs if o.type == "MESH" and o.name.split(".")[0] == nombre for v in o.bound_box])
    return Vector(((p.min(0) + p.max(0)) / 2).tolist())


def t06():                                                                  # macro: el chip de 3 mm
    sc, cam, foco = toma("t06", 3.0, NOCHE, 60)
    objs = grupo(sc, FUENTES, "sensores")[1]
    s = centro(sc, objs, "sensores_U2")
    foco.location = s
    clave(cam, "location", 0, s + Vector((-5, -11, -14)))
    clave(cam, "location", 0.45, s + Vector((-0.75, -1.9, -2.3)))
    clave(cam, "location", 3.0, s + Vector((0.45, -1.45, -1.75)))
    m = plano("borde_chip", (0.25, 1.0, 0.5), 1, 1.6)
    e = 0.19
    q = linea(sc, [s + Vector((x * e, y * e, -0.06)) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))], 0.010, m)
    dibuja(q, 0.55, 1.0)
    cota(sc, s + Vector((-0.15, -0.23, -0.06)), s + Vector((0.15, -0.23, -0.06)), "3 mm", 0.9, cam, 0.13, (0, -0.055, 0), color=(0.25, 1.0, 0.5), r=0.007)
    temblor(cam, 0.42, 0.95, 0.05, 2.2, cae=True)
    enfoca(cam, foco, 1.2)


def t07():                                                                  # inclinación: ejes y horizonte copian el mismo giro
    sc, cam, foco = toma("t07", 4.0, CIELO, 40)
    caida(sc, 1100)
    c, _ = cansat(sc)
    ancla = anclado(cam, pon(sc, bpy.data.objects.new("ancla", None)), 0, 0.60, 1)
    disco = pon(sc, bpy.data.objects.new("bisel_hud", None), ancla)
    tubo(sc, (0, 0.045, -0.17), (0, 0.045, -0.165), 0.225, plano("tarjeta_panel", (0.012, 0.022, 0.045), 0.90), disco, n=64)
    anillo(sc, 0.225, 0.007, plano(f"filo{NARANJA}", NARANJA), disco).location = (0, 0.045, -0.165)
    h = bola(sc, 1, plano("h_cielo", (0.10, 0.42, 0.95)), None, 36, plano("h_tierra", (0.42, 0.20, 0.06)))
    tubo(sc, (0, 0, -0.03), (0, 0, 0.03), 1.012, plano("texto_blanco", BLANCO), h, n=64)
    for a in (-30, 30):                                                     # paralelos de inclinación
        anillo(sc, 1.005 * math.cos(math.radians(a)), 0.012, plano("texto_blanco", BLANCO), h).location.z = 1.005 * math.sin(math.radians(a))
    for i, col in enumerate((ROJO, VERDE, AZUL)):
        e, l = Vector([float(i == j) for j in range(3)]), (6.0, 6.0, 9.8)[i]
        m = plano(f"eje{i}", col, 1, 1.2)
        for o in (tubo(sc, e * 0, e * l, 0.13, m, c), tubo(sc, e * l, e * l * 1.18, 0.38, m, c, r2=0.01)):
            visible(o, 0.45)
    q = h.constraints.new("COPY_LOCATION")
    q.target = ancla
    h.constraints.new("COPY_ROTATION").target = c
    h.scale = (0.165 * 18 / 40,) * 3
    for k in range(-1, sc.frame_end + 1):
        clave(c, "rotation_euler", k / FPS, giro(k / FPS + 2))
    clave(cam, "location", 0, (4, 16, 5))
    clave(cam, "location", 0.4, (13, 50, 12))
    clave(cam, "location", 4, (-12, 47, 7))
    foco.location = (0, 0, 4.0)
    viento(sc, 0, 4, 12, 80, 26, 170)
    temblor(cam, 0, 4, 0.22, 1.2)


def t08():                                                                  # temperatura y presión: aire sobre el BME280
    sc, cam, foco = toma("t08", 5.25, NOCHE, 60)
    objs = grupo(sc, FUENTES, "sensores")[1]
    s = centro(sc, objs, "sensores_U1")
    foco.location = s + Vector((0, 0.35, 0.0))
    clave(cam, "location", 0, s + Vector((-3.5, 9, -11)))
    clave(cam, "location", 0.4, s + Vector((-1.0, 2.7, -3.0)))
    clave(cam, "location", 5.25, s + Vector((0.8, 2.2, -2.6)))
    aire = plano("aire", (0.55, 0.85, 1.0), 0.75)
    for n in range(70):
        y, z, f, v, l = random.uniform(-0.8, 0.8), random.uniform(0.10, 0.75), random.random(), random.uniform(0.7, 1.1), random.uniform(0.10, 0.34)
        o = tubo(sc, (-l / 2, 0, 0), (l / 2, 0, 0), 0.006, aire, n=6)
        for k in range(-1, sc.frame_end + 2):
            x = (f + v * k / FPS) % 1 * 5 - 2.5
            clave(o, "location", k / FPS, s + Vector((x, y + 0.05 * math.sin(3 * x + n), -(z + 0.14 * math.exp(-(x * 2.5) ** 2)))))
        sin_salto(o)
    for i in range(6):
        r = anillo(sc, 0.22, 0.010, plano("pulso_aire", (1.0, 0.45, 0.10), 1, 1.6))
        r.location = s + Vector((0, 0, -0.07))
        clave(r, "scale", 0.5 + i * 0.8, (0.9,) * 3)
        clave(r, "scale", 1.2 + i * 0.8, (2.1,) * 3)
        visible(r, 0.5 + i * 0.8, min(5.25, 1.2 + i * 0.8))
    for tit, x, t, col, fn, g in (("Temperatura", -0.47, 0.9, (1.0, 0.36, 0.06), lambda u: 0.075 * u + 0.010 * math.sin(14 * u), 0.9), ("Presión", 0.47, 1.6, (0.08, 0.50, 1.0), lambda u: 0.085 * u * u + 0.006 * math.sin(18 * u), -0.9)):
        k = tarjeta(sc, cam, x, 0.66, tit, "datos de ejemplo", t, color=col, ancho=0.52, alto=0.30, tam=0.052, giro=g)
        o = linea(sc, [(-0.20 + 0.42 * j / 60, -0.115 + fn(j / 60), 0.012) for j in range(61)], 0.0055, plano(f"filo{col}", col), k)
        dibuja(o, t + 0.4, 4.6)
        visible(o, t)
    tarjeta(sc, cam, 0.0, 0.415, "Presión = altura", "", 3.1, color=(0.25, 1.0, 0.5), ancho=0.62, alto=0.105, tam=0.050, giro=1.2)
    temblor(cam, 0.38, 0.9, 0.06, 2, cae=True)
    latigo(sc, cam, foco, 0, 1)


def t09():                                                                  # la onda calculada: rojo y azul, transparencia = amplitud
    sc, cam, foco = toma("t09", 5.0, NOCHE, 35)
    c, G = cansat(sc, ("tapa_frontal", "m3_frente"))
    c.location.z = CZ - 2.76                                                # el centro del cálculo es la placa OBCC, W = 27,6 mm
    for g in ("cuerpo", "bahia", "cuna", "cubierta", "puerta_giratoria"):
        fantasma(G[g][1], 0)
    for signo, col in (("pos", ROJO), ("neg", AZUL)):
        v = bpy.data.volumes.new(signo)
        v.filepath = os.path.join(BUILD, "vdb", f"{signo}_001.vdb")
        v.is_sequence, v.frame_duration, v.frame_start, v.sequence_mode = True, 24, 1, "REPEAT"
        m = bpy.data.materials.new("onda_" + signo)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        p, s, a = nt.nodes.new("ShaderNodeVolumePrincipled"), nt.nodes.new("ShaderNodeOutputMaterial"), nt.nodes.new("ShaderNodeAttribute")
        a.attribute_name = "density"
        w, e, d = (nt.nodes.new("ShaderNodeMath") for _ in range(3))
        w.operation, e.operation, d.operation = "POWER", "MULTIPLY", "MULTIPLY"
        w.inputs[1].default_value, e.inputs[1].default_value, d.inputs[1].default_value = 2.3, 0.085, 0.055
        nt.links.new(a.outputs["Fac"], w.inputs[0])
        nt.links.new(w.outputs[0], e.inputs[0])
        nt.links.new(w.outputs[0], d.inputs[0])
        p.inputs["Color"].default_value = (0, 0, 0, 1)
        p.inputs["Density Attribute"].default_value = ""
        nt.links.new(d.outputs[0], p.inputs["Density"])
        p.inputs["Emission Color"].default_value = (*col, 1)
        nt.links.new(e.outputs[0], p.inputs["Emission Strength"])
        nt.links.new(p.outputs[0], s.inputs["Volume"])
        v.materials.append(m)
        o = pon(sc, bpy.data.objects.new("onda_" + signo, v))
        for t, x in ((0.9, 0.02), (1.5, 1.0)):                              # nace en la antena
            clave(o, "scale", t, (x,) * 3)
        visible(o, 0.9)
    antena = [o for o in G["obcc"][1] if "antena" in o.name.lower() or "resorte" in o.name.lower()]
    print("antena:", [o.name for o in antena][:4])
    clave(cam, "location", 0, (9, 30, 9))
    clave(cam, "location", 0.8, (6, 22, 5))
    clave(cam, "location", 1.6, (52, 150, 44))
    clave(cam, "location", 5.0, (-40, 158, 52))
    foco.location = (0, 0, 0)
    tarjeta(sc, cam, 0, 0.70, "LoRa · 915 MHz", "campo calculado, no medido", 1.7, color=ROJO, ancho=0.66, giro=1.0)
    temblor(cam, 1.5, 2.1, 1.0, 2, cae=True)
    latigo(sc, cam, foco, 1, 0)


def cascaron(nombre, color):
    """Esfera de la que solo se ve el contorno."""
    m = plano(nombre, color, 0.5, 2.2)
    nt = m.node_tree
    if not nt.nodes.get("Layer Weight"):
        l, p = nt.nodes.new("ShaderNodeLayerWeight"), nt.nodes.new("ShaderNodeMath")
        p.operation, p.inputs[1].default_value = "POWER", 9
        nt.links.new(l.outputs["Facing"], p.inputs[0])
        nt.links.new(p.outputs[0], next(n for n in nt.nodes if n.type == "MIX_SHADER").inputs[0])
    return m


def t10():                                                                  # la señal llega a tierra
    sc, cam, foco = toma("t10", 4.0, CIELO, 27)
    cielo(sc)
    terreno(sc)
    arboles(sc, 170, 620, 3600)
    nubes(sc, 14, 1800, 6000, 900, 2600, 620)
    hierba(sc, 260, 130, (20, 90), 0)
    c, _ = cansat(sc)
    c.scale = (2.4,) * 3                                                    # agrandado para que se lea
    e, pan = estacion(sc, (0, 0, 0), math.radians(180), c)
    pos = lambda t: Vector((-150, -230, 400 - 16 * t))
    for k in range(-1, sc.frame_end + 1):
        clave(c, "location", k / FPS, pos(k / FPS))
        clave(c, "rotation_euler", k / FPS, giro(k / FPS + 6))
    for i in range(9):
        o = bola(sc, 1, cascaron(f"onda{i % 2}", ROJO if i % 2 else AZUL), None, 72)
        t = i * 0.36
        o.location = pos(t)
        clave(o, "scale", t, (6,) * 3)
        clave(o, "scale", t + 1.5, (560,) * 3)
        visible(o, t, t + 1.5)
    tablero(sc, pan, 1.3)
    clave(cam, "location", 0, (90, 330, 60))
    clave(cam, "location", 1.5, (40, 250, 62))
    clave(cam, "location", 2.2, (-28, 92, 62))
    clave(cam, "location", 4.0, (-36, 78, 60))
    clave(foco, "location", 0, (-80, -90, 215))
    clave(foco, "location", 1.5, (-62, -60, 160))
    clave(foco, "location", 2.2, (-43, 8, 56))
    clave(foco, "location", 4.0, (-43, 8, 54))
    temblor(cam, 0, 4.0, 0.25, 0.7)


def t11():                                                                  # paracaídas: puerta, tela, tirón, inflado
    sc, cam, foco = toma("t11", 7.5, CIELO, 40)
    caida(sc, 700)
    c, G = cansat(sc)
    for g in ABIERTAS:
        clave(G[g][0], "rotation_euler", 0.65, (0, 0, 0))
        clave(G[g][0], "rotation_euler", 1.75, (0, 0, math.radians(178)))
    paracaidas(sc, c, [(0, "plegado"), (1.85, "plegado"), (2.45, "fuera"), (3.15, "estirado"), (3.6, "medio"), (4.05, "rebote"), (4.6, "abierto"), (5.3, "pulso"), (6.1, "abierto"), (6.8, "pulso"), (7.5, "abierto")])
    for t0 in ((0, 9.35),):                                                 # eslabón giratorio en la argolla
        tubo(sc, (0, -1.0, 9.1 - CZ), (0, -1.0, 9.6 - CZ), 0.16, mat("aluminio", (0.6, 0.63, 0.67), rugoso=0.3), c)
    for k in range(-1, sc.frame_end + 1):
        t = k / FPS
        u = max(0, t - 3.6)
        a = 0.13 if t < 3.6 else 0.20 * math.exp(-0.35 * u)
        clave(c, "rotation_euler", t, (a * math.sin(1.9 * t), a * math.cos(1.5 * t), 0.25 - 0.10 * u))
        clave(c, "location", t, (0, 0, 7 * math.exp(-((t - 3.95) / 0.28) ** 2)))
    clave(cam, "location", 0, (15, 50, 24))
    clave(cam, "location", 0.4, (7, 25, 16))
    clave(cam, "location", 2.0, (5, 22, 15))
    clave(cam, "location", 3.4, (24, 98, 30))
    clave(cam, "location", 4.3, (22, 108, 22))
    clave(cam, "location", 7.5, (-34, 196, 14))
    clave(cam.data, "lens", 4.3, 40.0)                                      # efecto vértigo: se aleja y cierra el lente
    clave(cam.data, "lens", 7.5, 70.0)
    clave(foco, "location", 0, (0, 0, 4))
    clave(foco, "location", 2.0, (0, 0, 5))
    clave(foco, "location", 3.4, (0, 0, 17))
    clave(foco, "location", 7.5, (0, 0, 15))
    viento(sc, 0, 3.7, 9, 90, 34, 200)
    temblor(cam, 0, 3.75, 0.20, 1.5)
    temblor(cam, 3.8, 4.7, 1.6, 2.2, cae=True)


def t12():                                                                  # aterriza en el blanco, junto a la estación
    sc, cam, foco = toma("t12", 4.0, CIELO, 30)
    cielo(sc)
    terreno(sc)
    arboles(sc, 170, 620, 3600)
    nubes(sc, 14, 1800, 6000, 900, 2600, 620)
    c, G = cansat(sc)
    P = Vector((-26, 60, 0))
    e, pan = estacion(sc, (56, -70, 0), math.radians(168), c)
    tablero(sc, pan, 0)
    hierba(sc, 230, 170, (P.x, P.y + 20), 58)
    for r, m in ((30, mat("lona", (0.85, 0.30, 0.05), rugoso=0.8)), (21, mat("lona2", (0.88, 0.88, 0.85), rugoso=0.8)), (12, mat("lona", (0.85, 0.30, 0.05)))):
        tubo(sc, P + Vector((0, 0, 0)), P + Vector((0, 0, 0.5 + (30 - r) * 0.02)), r, m, n=72)
    for g in ABIERTAS:
        G[g][0].rotation_euler.z = math.radians(178)
    paracaidas(sc, c, [(0, "abierto"), (0.7, "pulso"), (1.4, "abierto"), (1.75, "abierto"), (2.25, "medio_caido"), (2.9, "caido")])
    for k in range(-1, sc.frame_end + 1):
        t = k / FPS
        q, u = max(0, 1.7 - t), max(0, t - 1.7)
        salto = 3.2 * abs(math.sin(6.5 * u)) * math.exp(-4.0 * u)
        clave(c, "location", t, P + Vector((3 * q, -4 * q, CZ + 0.9 + 120 * q + salto)))
        clave(c, "rotation_euler", t, (0.12 * math.sin(2.6 * t) * min(1, q * 2), 0.10 * math.cos(2.1 * t) * min(1, q * 2), 2.75))
        clave(foco, "location", t, P + Vector((4, -6, max(14, 16 + 122 * q))))
    clave(cam, "location", 0, P + Vector((26, 150, 20)))
    clave(cam, "location", 1.7, P + Vector((16, 92, 26)))
    clave(cam, "location", 4.0, P + Vector((-4, 66, 27)))
    polvo, g = nube_malla(sc, 9).copy(), random.Random(4)
    polvo.materials[0] = mat("polvo", (0.62, 0.55, 0.42), 0.05, 0.45, 1)
    for i in range(22):
        a, v, s = 6.2832 * i / 22, g.uniform(9, 20), g.uniform(1.6, 3.4)
        o = copia(sc, polvo, P, a)
        for t, d, x in ((1.68, 3, 0.05), (1.95, 3 + v * 0.5, 1.0), (2.9, 3 + v, 0.02)):
            clave(o, "location", t, P + Vector((d * math.cos(a), d * math.sin(a), 1.2 + 2.2 * x)))
            clave(o, "scale", t, (s * x,) * 3)
        visible(o, 1.68, 2.9)
    temblor(cam, 0, 1.65, 0.2, 0.8)
    temblor(cam, 1.7, 2.4, 1.1, 2.2, cae=True)


def t13():                                                                  # cierre: por partes, se arma de golpe; el logo va encima
    sc, cam, foco = toma("t13", 5.25, (0.035, 0.045, 0.065), 50)
    c, G = cansat(sc)
    sube = dict(cuna=10, puerta_giratoria=10, palanca=6, m2_eje=8, m3_cuna=8, cubierta=6, m2_orejas=4.2, servo=3, bahia=-0.5, m3_radiales=-0.5,
                m3_bahia_cuerpo=-2.2, cuerpo=-6, m3_trasera=-6, trasera=-6, tapa_frontal=-6, m3_frente=-6, sensores=7, obcc=2, pds=-3, bateria=-5.2)
    lado = dict(pds=-7.5, obcc=-7.5, sensores=-7.5, bateria=-7.5, tapa_frontal=7.4, m3_frente=8.4, puerta_giratoria=7)
    for g, (e, _) in G.items():
        p = (lado.get(g, 0), -4 if g in ("trasera", "m3_trasera") else 0, sube[g] - CZ)
        clave(e, "location", 0, tuple(x * 1.25 if i < 2 else x for i, x in enumerate(p)))
        clave(e, "location", 0.4, p)
        clave(e, "location", 2.75, p)
        clave(e, "location", 3.05, (0, 0, -CZ))
    clave(c, "rotation_euler", 0, (0, 0, -0.35))
    clave(c, "rotation_euler", 2.75, (0, 0, 0.10))
    clave(c, "rotation_euler", 3.15, (0, 0, 0.45))
    clave(c, "rotation_euler", 5.25, (0, 0, 0.75))
    for i, (txt, x, y, col) in enumerate((("Paracaídas", -0.45, 0.70, NARANJA), ("Sensores", 0.60, 0.13, (0.25, 1.0, 0.5)), ("Cerebro y radio", 0.48, -0.12, (0.08, 0.50, 1.0)), ("Energía", 0.60, -0.47, (1.0, 0.80, 0.12)))):
        tarjeta(sc, cam, x, y, txt, "", 0.45 + 0.28 * i, 2.75, color=col, ancho=0.38 if len(txt) < 12 else 0.50, alto=0.085, tam=0.038, giro=0.9 if x < 0 else -0.9)
    foco.location = (0, 0, -1.0)
    clave(cam, "location", 0, (0, 96, 22))
    clave(cam, "location", 0.4, (0, 74, 15))
    clave(cam, "location", 2.75, (0, 70, 13))
    clave(cam, "location", 3.05, (0, 50, 8))
    clave(cam, "location", 5.25, (0, 45, 7))
    anillo(sc, 40, 0.12, plano("filo_fondo", NARANJA, 1, 1.0), n=128).location.z = -22
    temblor(cam, 3.0, 3.6, 0.5, 2.2, cae=True)
    latigo(sc, cam, foco, 1, 0)


TOMAS = [t01, t02, t03, t04, t05, t06, t07, t08, t09, t10, t11, t12, t13]

def main():
    arg = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    val = lambda k, d: arg[arg.index(k) + 1] if k in arg else d
    ped = val("--render", "todas")
    ped = [f.__name__ for f in TOMAS] if ped == "todas" else ped.split(",")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    FUENTES.update(cargar())
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "BEZIER"
    for f in TOMAS:
        if f.__name__ in ped:
            f()
    color_vista()
    if "--guardar" in arg:
        bpy.data.orphans_purge(do_recursive=True)
        for x in [i for i in bpy.data.images if i.source == "FILE" and not i.packed_file] + [f for f in bpy.data.fonts if f.filepath != "<builtin>" and not f.packed_file]:
            x.pack()                                                       # los .vdb van aparte
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(BUILD, "reel.blend"), compress=True)
        for v in bpy.data.volumes:
            v.filepath = f"//vdb/{v.name}_001.vdb"
        bpy.ops.wm.save_mainfile(compress=True)
    cuadros = [int(x) for x in val("--cuadros", "").split(",") if x]
    for n in ped:
        sc = bpy.context.window.scene = bpy.data.scenes[n]                  # solo la escena activa se anima
        sc.render.resolution_percentage = round(int(val("--alto", 960)) / 19.2)
        for k in cuadros or range(1, sc.frame_end + 1, int(val("--paso", 2))):
            if k > sc.frame_end:
                continue
            sc.frame_set(k)
            sc.render.filepath = os.path.join(BUILD, "reel", f"{n}_{k:04d}.png")
            bpy.ops.render.render(write_still=True, scene=n)
        print("listo", n, flush=True)


if __name__ == "__main__":
    main()
