"""escena_base.py — la escena de referencia de escena_seccion.py, misma cámara, luces,
materiales y cotas, pero expuesta como funciones para reutilizarla en varias
visualizaciones. Ejecutado directamente reproduce 01_seccion_cotas_logos.png.

Uso directo:  python escena_base.py 256 salida.png
Uso como base: import escena_base as B;  B.iniciar(); ...; B.escena(); B.render(out, samples)
"""
import bpy, math, sys, json, os
from mathutils import Vector, Matrix, Euler

HERE = os.path.dirname(os.path.abspath(__file__))
ASSET_DIR = os.path.join(HERE, "kit_tobera", "escena")
D = json.load(open(os.path.join(ASSET_DIR, "dims.json")))
L, zt, rt, rch, re, rboe, w = D["L"], D["zt"], D["rt"], D["rch"], D["re"], D["rbo_e"], D["w"]
top = rch + w
ROT_Z = math.radians(16)

# tamaños de texto estandarizados (jerarquía legible)
TXT_TITULO = 2.6
TXT_LABEL = 2.2
TXT_TICK = 2.0

# plano de las cotas y estilo de línea (idénticos a la referencia)
Y = -0.25
TXT, LW, AR, AL = 2.0, 0.085, 0.42, 1.5
GAP, OVR = 1.0, 1.2
# planos de las capas nuevas, entre la cara de corte (y = 0) y las cotas (y = -0.25)
Y_CAMPO, Y_LINEAS, Y_SONICA = -0.10, -0.14, -0.16

sc = rig = off = ob = white = None


# ------------------------------------------------------------------ escena
def principled(name, col, metal, rough, aniso=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*col, 1); b.inputs["Metallic"].default_value = metal
    b.inputs["Roughness"].default_value = rough; b.inputs["Anisotropic"].default_value = aniso; return m


def iniciar():
    """Escena vacía, rig, media tobera y materiales de cobre."""
    global sc, rig, off, ob, white
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene

    def new_empty(name, parent=None):
        e = bpy.data.objects.new(name, None); sc.collection.objects.link(e); e.parent = parent; return e
    rig = new_empty("Rig"); rig.scale = (0.01,) * 3; rig.rotation_euler = (0, 0, ROT_Z)
    off = new_empty("Off", rig); off.location = (-(L / 2 + 2), 0, -9)

    bpy.ops.wm.ply_import(filepath=os.path.join(ASSET_DIR, "media_tobera.ply"))
    ob = bpy.context.selected_objects[0]; ob.parent = off
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(35))
    cobre = principled("Cobre", (0.93, 0.55, 0.36), 1.0, 0.24, 0.4)
    corte = principled("Corte", (0.98, 0.62, 0.42), 1.0, 0.42)
    ob.data.materials.append(cobre); ob.data.materials.append(corte)
    for p in ob.data.polygons:
        if p.normal.y < -0.99 and abs(p.center.y) < 1e-3:
            p.material_index = 1

    white = emisivo("Cota", (1, 1, 1), 3.5)
    return ob


def emisivo(nombre, col, fuerza=3.5):
    m = bpy.data.materials.new(nombre); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs[0].default_value = (*col, 1); em.inputs[1].default_value = fuerza
    out = nt.nodes.new("ShaderNodeOutputMaterial"); nt.links.new(em.outputs[0], out.inputs[0])
    return m


# ------------------------------------------------------------------ dibujo en el plano de corte
def P(u, v, y=None):
    return Vector((u, Y if y is None else y, v))


def finish(o, mat=None):
    o.parent = off; o.data.materials.append(mat or white); o.visible_shadow = False


def polyline(pts, name="l", y=None, mat=None, lw=None, cerrada=False):
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
    cu.bevel_depth = LW if lw is None else lw; cu.bevel_resolution = 2
    s = cu.splines.new('POLY'); s.points.add(len(pts) - 1)
    for i, (u, v) in enumerate(pts):
        s.points[i].co = (*P(u, v, y), 1)
    s.use_cyclic_u = cerrada
    o = bpy.data.objects.new(name, cu); sc.collection.objects.link(o); finish(o, mat); return o


def punteada(pts, y=None, mat=None, lw=None, paso=1.2):
    """Línea discontinua entre dos puntos."""
    (u0, v0), (u1, v1) = pts[0], pts[-1]
    d = math.hypot(u1 - u0, v1 - v0); n = max(2, int(d / paso))
    for i in range(0, n, 2):
        f0, f1 = i / n, min((i + 1) / n, 1.0)
        polyline([(u0 + (u1 - u0) * f0, v0 + (v1 - v0) * f0),
                  (u0 + (u1 - u0) * f1, v0 + (v1 - v0) * f1)], y=y, mat=mat, lw=lw)


def curva_estilizada(pts, y=None, mat=None, lw=None, trazo=1.5, hueco=0.9):
    """Dibuja una polilínea discontinua o punteada a lo largo de una curva arbitraria."""
    if len(pts) < 2:
        return
    # remuestrear por longitud de arco para que los guiones/puntos sean uniformes
    dists = [0.0]
    for i in range(1, len(pts)):
        dists.append(dists[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    total = dists[-1]
    if total <= 1e-6:
        return
    periodo = trazo + hueco

    def interp(s):
        if s <= 0.0:
            return pts[0]
        if s >= total:
            return pts[-1]
        for k in range(1, len(dists)):
            if dists[k] >= s:
                f = (s - dists[k - 1]) / max(dists[k] - dists[k - 1], 1e-9)
                return (pts[k - 1][0] + f * (pts[k][0] - pts[k - 1][0]),
                        pts[k - 1][1] + f * (pts[k][1] - pts[k - 1][1]))
        return pts[-1]

    s = 0.0
    while s < total:
        s_end = min(s + trazo, total)
        seg = [interp(s)]
        for k in range(1, len(dists) - 1):
            if s < dists[k] < s_end:
                seg.append(pts[k])
        seg.append(interp(s_end))
        if len(seg) >= 2:
            polyline(seg, y=y, mat=mat, lw=lw)
        s += periodo


def arrow(tip, d, y=None, mat=None):
    d = Vector((d[0], 0, d[1])).normalized()
    me = bpy.data.meshes.new("a"); n = 16
    base = P(*tip, y) - d * AL
    ax1 = Vector((0, 1, 0)); ax2 = d.cross(ax1).normalized()
    ring = [base + AR * (math.cos(t) * ax1 + math.sin(t) * ax2) for t in [2 * math.pi * i / n for i in range(n)]]
    verts = [P(*tip, y), base] + ring
    faces = [(0, 2 + i, 2 + (i + 1) % n) for i in range(n)] + [(1, 2 + (i + 1) % n, 2 + i) for i in range(n)]
    me.from_pydata([tuple(v) for v in verts], [], faces)
    o = bpy.data.objects.new("a", me); sc.collection.objects.link(o); finish(o, mat)


def text(s, u, v, rot=0.0, size=TXT, align='CENTER', valign='CENTER', y=None, mat=None):
    cu = bpy.data.curves.new("t", 'FONT'); cu.body = s; cu.size = size
    cu.align_x = align; cu.align_y = valign; cu.extrude = 0.0
    o = bpy.data.objects.new("t", cu); sc.collection.objects.link(o); finish(o, mat)
    o.matrix_basis = (Matrix.Translation(P(u, v, y)) @ Euler((math.pi / 2, 0, 0)).to_matrix().to_4x4()
                      @ Matrix.Rotation(rot, 4, 'Z'))
    return o


def dimline(a, b):
    polyline([a, b]); d = Vector((b[0] - a[0], b[1] - a[1])).normalized()
    arrow(b, d); arrow(a, -d)


def hdim(u1, u2, v, s, v1=None, v2=None):
    dimline((u1, v), (u2, v))
    for u, v0 in ((u1, v1), (u2, v2)):
        if v0 is not None:
            sg = 1 if v > v0 else -1; polyline([(u, v0 + sg * GAP), (u, v + sg * OVR)])
    text(s, (u1 + u2) / 2, v + 1.5)


def vdim(u, v1, v2, s, u1=None, u2=None, side=-1):
    dimline((u, v1), (u, v2))
    for v, u0 in ((v1, u1), (v2, u2)):
        if u0 is not None:
            sg = 1 if u > u0 else -1; polyline([(u0 + sg * GAP, v), (u + sg * OVR, v)])
    text(s, u + side * 1.5, (v1 + v2) / 2, rot=math.pi / 2)


def arcdim(cu, cv, r, a1, a2, s, tu, tv, leader=None):
    n = 40
    pts = [(cu + r * math.cos(math.radians(a1 + (a2 - a1) * i / n)),
            cv + r * math.sin(math.radians(a1 + (a2 - a1) * i / n))) for i in range(n + 1)]
    polyline(pts)
    for ang, sgn, p in ((a1, -1, pts[0]), (a2, 1, pts[-1])):
        t = math.radians(ang); arrow(p, (-math.sin(t) * sgn, math.cos(t) * sgn))
    for ang in (a1, a2):
        t = math.radians(ang); polyline([(cu, cv), (cu + (r + 1.2) * math.cos(t), cv + (r + 1.2) * math.sin(t))])
    text(s, tu, tv)
    if leader:
        polyline(leader)


def lead(p_from, p_to, s, align='CENTER'):
    polyline([p_from, p_to]); d = Vector((p_to[0] - p_from[0], p_to[1] - p_from[1])).normalized(); arrow(p_to, d)
    text(s, p_from[0], p_from[1] - 1.6 if p_from[1] < p_to[1] else p_from[1] + 1.6, align=align)


# ------------------------------------------------------------------ juegos de cotas
def cotas_longitudes():
    hdim(0, L, top + 13, f"{L:.2f}", top, rboe)
    hdim(0, D["Lch"], top + 6, f"{D['Lch']:.2f}", top, top)
    hdim(D["Lch"], zt, top + 6, f"{zt - D['Lch']:.2f}", None, rt + w + 0.3)
    hdim(zt, L, top + 6, f"{L - zt:.2f}", None, None)


def cotas_diametros(completas=True):
    if completas:
        vdim(-5, -rch, rch, f"Ø{2 * rch:.2f}", 0, 0)
        vdim(-11, -top, top, f"Ø{2 * top:.2f}", 0, 0)
    vdim(zt, -rt, rt, f"Ø{2 * rt:.2f}", None, None, side=1)
    vdim(L + 5, -re, re, f"Ø{2 * re:.2f}", L, L, side=1)
    if completas:
        vdim(L + 11, -rboe, rboe, f"Ø{2 * rboe:.2f}", L, L, side=1)


def cotas_angulos(con_45=True):
    if con_45:
        polyline([(D["Lch"], -rch), (D["Lch"] + 12, -rch)])
        arcdim(D["Lch"], -rch, 9.5, 0, D["conv"], f"{D['conv']:.0f}°", D["Lch"] + 7.2, -rch + 2.0)
    R2 = 0.382 * rt; tn = math.radians(D["tn"])
    uN, vN = zt + R2 * math.sin(tn), rt + R2 * (1 - math.cos(tn))
    polyline([(uN, vN), (uN + 13, vN)])
    arcdim(uN, vN, 11, 0, D["tn"], "", 0, 0)
    text(f"θn {D['tn']:.0f}°", uN + 8.5, vN - 1.8)
    te = math.radians(D["te"])
    polyline([(L - 13, -re), (L + 1.5, -re)])
    arcdim(L, -re, 11, 180, 180 + D["te"], "", 0, 0)
    mid = math.radians(180 + D["te"] / 2)
    lead((L + 3, -top - 9), (L + 11 * math.cos(mid), -re + 11 * math.sin(mid)), f"θe {D['te']:.0f}°")


def cotas_radios():
    R1 = 1.5 * rt; a = math.radians(D["conv"]); R2 = 0.382 * rt; tn = math.radians(D["tn"])
    lead((11, -top - 9), (zt - R1 * math.sin(a / 2), -(rt + R1 * (1 - math.cos(a / 2))) - 0.1), f"R{R1:.2f}")
    lead((zt + 2, -top - 9), (zt + R2 * math.sin(tn / 2), -(rt + R2 * (1 - math.cos(tn / 2))) - 0.1), f"R{R2:.2f}")
    lead((-1, -top - 9), (2, -top - 0.2), f"e = {w:.1f}")


def cotas_completas():
    cotas_longitudes(); cotas_diametros(True); cotas_angulos(True); cotas_radios()


def cotas_simples():
    """Juego reducido (Ø garganta, Ø salida, θn, θe) para dejar aire al flujo."""
    cotas_diametros(False); cotas_angulos(False)


# ------------------------------------------------------------------ logos
def image_plane(path, u0, v0, h):
    img = bpy.data.images.load(path); iw, ih = img.size; wdt = h * iw / ih
    me = bpy.data.meshes.new("logo")
    vs = [P(u0, v0), P(u0 + wdt, v0), P(u0 + wdt, v0 + h), P(u0, v0 + h)]
    me.from_pydata([tuple(v) for v in vs], [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new()
    for i, c in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)]):
        uv.data[i].uv = c
    m = bpy.data.materials.new("logo"); m.use_nodes = True; n = m.node_tree; n.nodes.clear()
    tx = n.nodes.new("ShaderNodeTexImage"); tx.image = img; tx.interpolation = 'Cubic'
    e = n.nodes.new("ShaderNodeEmission"); e.inputs[0].default_value = (1, 1, 1, 1); e.inputs[1].default_value = 3.5
    tr = n.nodes.new("ShaderNodeBsdfTransparent"); mx = n.nodes.new("ShaderNodeMixShader")
    o_ = n.nodes.new("ShaderNodeOutputMaterial")
    n.links.new(tx.outputs["Alpha"], mx.inputs[0]); n.links.new(tr.outputs[0], mx.inputs[1])
    n.links.new(e.outputs[0], mx.inputs[2]); n.links.new(mx.outputs[0], o_.inputs[0])
    o = bpy.data.objects.new("logo", me); sc.collection.objects.link(o); o.parent = off
    o.data.materials.append(m); o.visible_shadow = False
    return wdt


def _png_size(path):
    import struct
    with open(path, "rb") as f:
        f.read(16)
        return struct.unpack(">II", f.read(8))


def logos(vb=None, cx=None):
    LOGO_H_T, LOGO_H_A, GAPL = 5.0, 14.0, 3.4
    vb = top + 18.5 if vb is None else vb
    pa = os.path.join(ASSET_DIR, "logo_aess.png"); pt = os.path.join(ASSET_DIR, "logo_tecspace.png")
    wa_i, ha_i = _png_size(pa)
    wt_i, ht_i = _png_size(pt)
    wa = LOGO_H_A * wa_i / ha_i
    wt = LOGO_H_T * wt_i / ht_i
    total = wt + 2 * GAPL + wa; u_start = (L / 2 if cx is None else cx) - total / 2
    image_plane(pt, u_start, vb + (LOGO_H_A - LOGO_H_T) / 2, LOGO_H_T)
    polyline([(u_start + wt + GAPL, vb), (u_start + wt + GAPL, vb + LOGO_H_A)])
    image_plane(pa, u_start + wt + 2 * GAPL, vb, LOGO_H_A)


# ------------------------------------------------------------------ campo de color
def malla_color(uv, caras, cols, y, fuerza=2.2, nombre="Campo", glow=False):
    """Malla con color por vértice, emisiva, en el plano de corte.
    glow=False mantiene el cobre exactamente como en la referencia (el campo no aporta luz)."""
    me = bpy.data.meshes.new(nombre)
    me.from_pydata([tuple(P(u, v, y)) for (u, v) in uv], [], [tuple(c) for c in caras])
    me.update()
    at = me.color_attributes.new(name="Col", type='FLOAT_COLOR', domain='POINT')
    for i, c in enumerate(cols):
        at.data[i].color = (c[0], c[1], c[2], 1.0)
    m = bpy.data.materials.new(nombre); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    a = nt.nodes.new("ShaderNodeAttribute"); a.attribute_name = "Col"
    em = nt.nodes.new("ShaderNodeEmission"); em.inputs[1].default_value = fuerza
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(a.outputs["Color"], em.inputs[0]); nt.links.new(em.outputs[0], out.inputs[0])
    o = bpy.data.objects.new(nombre, me); sc.collection.objects.link(o)
    o.parent = off; o.data.materials.append(m)
    o.visible_shadow = False
    if not glow:
        o.visible_diffuse = False; o.visible_glossy = False; o.visible_transmission = False
    return o


def nota(txt, u=None, v=None, size=2.5):
    """Nota del modelo usado, abajo a la izquierda."""
    text(txt, -6 if u is None else u, -top - 13 if v is None else v, size=size, align='LEFT')


# ------------------------------------------------------------------ cierre
def escena():
    bpy.context.view_layer.update()
    zmin = min((ob.matrix_world @ v.co).z for v in ob.data.vertices)
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, zmin - 0.16))
    fl = bpy.context.object
    fm = principled("Piso", (0.0035, 0.0038, 0.0045), 0.0, 0.4)
    fm.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.08
    fl.data.materials.append(fm)
    wd = bpy.data.worlds.new("W"); sc.world = wd; wd.use_nodes = True
    wd.node_tree.nodes["Background"].inputs[0].default_value = (0.006, 0.007, 0.009, 1)

    def area(name, loc, size, energy, color, target=(0, 0, 0)):
        Ld = bpy.data.lights.new(name, 'AREA'); Ld.energy = energy; Ld.size = size; Ld.color = color
        o = bpy.data.objects.new(name, Ld); sc.collection.objects.link(o); o.location = loc
        o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    area("Key",  (-1.6, -1.5, 1.5), 1.2, 170, (1, 0.93, 0.86))
    area("Rim",  (0.8, 1.8, 1.0), 0.5, 240, (0.5, 0.7, 1.0))
    area("Fill", (1.9, -1.0, 0.4), 1.5, 50, (1, 1, 1))
    area("Top",  (0, 0.4, 2.2), 0.8, 70, (1, 1, 1))
    cam = bpy.data.cameras.new("Cam"); cam.lens = 85
    co = bpy.data.objects.new("Cam", cam); sc.collection.objects.link(co); sc.camera = co
    el = math.radians(13); dist = 2.75; az = math.radians(-6)
    co.location = (dist * math.cos(el) * math.sin(az), -dist * math.cos(el) * math.cos(az), dist * math.sin(el))
    co.rotation_euler = (Vector((0, 0, 0)) - co.location).to_track_quat('-Z', 'Y').to_euler()


def render(out, samples=256, ancho=1080, alto=1350):
    r = sc.render; r.engine = 'CYCLES'; r.resolution_x, r.resolution_y = ancho, alto
    sc.cycles.samples = samples; sc.cycles.use_denoising = True
    sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'
    r.filepath = out; r.image_settings.file_format = 'PNG'
    bpy.ops.render.render(write_still=True); print("ok", out)


def args(defecto="sec_prueba.png"):
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    s = int(argv[0]) if len(argv) > 0 else 32
    o = argv[1] if len(argv) > 1 else os.path.join(HERE, defecto)
    return s, o


if __name__ == "__main__":
    S, OUT = args()
    iniciar(); cotas_completas(); logos(); escena(); render(OUT, S)
