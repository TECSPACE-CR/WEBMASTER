"""vis_cfd_seccion.py — Vista lateral pura en ambiente negro completo,
con la tobera en la parte superior y la pluma CFD (magma) bajando.

Uso: blender --background --python vis_cfd_seccion.py -- <samples> <out.png> <modo>
Modos: v_4x5 | v_9x16
"""
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import escena_base as B
import tobera_flujo as F

MAPA = "magma"
MMAX = 3.6
GLOW = False
EMIT = 2.2

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ = os.path.join(HERE, "openfoam_nozzle", "campo_t5.npz")

MODOS = {
    # Vista lateral pura (rot_z=0, el=0, az=0), rot_y=90° (tobera al ras del borde superior), espacio para 3 diamantes
    "v_4x5": dict(ancho=540, alto=675, dist=8.20, off_x=-173.5, x_max=154.0),
    "v_9x16": dict(ancho=450, alto=800, dist=9.50, off_x=-201.0, x_max=154.0),
}


def alinear_y_limpiar(x_mm, r_mm, mach_2d, z_prof, r_prof):
    """Alinea x_mm exactamente con la salida/garganta del CSV y limpia artefactos de borde."""
    r_asc = r_mm[::-1]
    m_asc = mach_2d[::-1, :].copy()

    outside = np.nanmean(~np.isnan(m_asc[np.abs(r_asc) > 20.0, :]), axis=0)
    idx_out = np.where(outside > 0.2)[0]
    if len(idx_out) > 0:
        x_exit_mp4 = float(x_mm[idx_out[0]])
        x_mm = x_mm - (x_exit_mp4 - float(z_prof[-1]))

    r_lim = np.interp(x_mm, z_prof, r_prof)
    for j, x in enumerate(x_mm):
        if x <= z_prof[-1] + 0.4:
            lim = max(r_lim[j] - 1.8, 1.0)
            m_asc[np.abs(r_asc) > lim, j] = np.nan

    m_asc[np.abs(r_asc) > 32.5, :] = np.nan
    x_exit = float(z_prof[-1])
    m_asc[:, (x_mm >= x_exit - 0.8) & (x_mm <= x_exit + 1.0)] = np.nan

    m_fill = m_asc.copy()
    for j in range(m_fill.shape[1]):
        col = m_fill[:, j]
        valid = np.where(~np.isnan(col))[0]
        if len(valid) > 0:
            col[:valid[0]] = col[valid[0]]
            col[valid[-1] + 1:] = col[valid[-1]]
            nans = np.isnan(col)
            if np.any(nans):
                col[nans] = np.interp(np.where(nans)[0], valid, col[valid])

    col_ok = np.array([not np.all(np.isnan(m_fill[:, j])) for j in range(m_fill.shape[1])])
    idx_ok = np.where(col_ok)[0]
    if len(idx_ok) > 0:
        for i in range(m_fill.shape[0]):
            row = m_fill[i, :]
            m_fill[i, :] = np.interp(np.arange(len(x_mm)), idx_ok, row[idx_ok])

    for _ in range(2):
        k = m_fill.copy()
        m_fill[1:-1, 1:-1] = (
            0.4 * k[1:-1, 1:-1]
            + 0.15 * (k[:-2, 1:-1] + k[2:, 1:-1] + k[1:-1, :-2] + k[1:-1, 2:])
        )
    return x_mm, r_asc, m_fill


def muestrear_campo_2d(u_arr, v_arr, x_mm, r_asc, m_fill):
    nx, nr = len(x_mm), len(r_asc)
    x0, x1 = float(x_mm[0]), float(x_mm[-1])
    r0, r1 = float(r_asc[0]), float(r_asc[-1])

    fx = np.clip((u_arr - x0) / (x1 - x0) * (nx - 1), 0.0, nx - 1.0001)
    fr = np.clip((v_arr - r0) / (r1 - r0) * (nr - 1), 0.0, nr - 1.0001)

    ix = fx.astype(np.int32)
    ir = fr.astype(np.int32)
    dx = fx - ix
    dy = fr - ir

    return (m_fill[ir, ix] * (1 - dx) * (1 - dy)
            + m_fill[ir, ix + 1] * dx * (1 - dy)
            + m_fill[ir + 1, ix] * (1 - dx) * dy
            + m_fill[ir + 1, ix + 1] * dx * dy)


def malla_color_alpha(uv, caras, cols, alphas, y, fuerza=2.2, nombre="Pluma"):
    import bpy
    me = bpy.data.meshes.new(nombre)
    me.from_pydata([tuple(B.P(u, v, y)) for (u, v) in uv], [], [tuple(c) for c in caras])
    me.update()
    at_c = me.color_attributes.new(name="Col", type='FLOAT_COLOR', domain='POINT')
    at_a = me.color_attributes.new(name="Alp", type='FLOAT', domain='POINT')
    for i, (c, a) in enumerate(zip(cols, alphas)):
        at_c.data[i].color = (c[0], c[1], c[2], 1.0)
        at_a.data[i].value = float(a)

    m = bpy.data.materials.new(nombre); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    ac = nt.nodes.new("ShaderNodeAttribute"); ac.attribute_name = "Col"
    aa = nt.nodes.new("ShaderNodeAttribute"); aa.attribute_name = "Alp"
    em = nt.nodes.new("ShaderNodeEmission"); em.inputs[1].default_value = fuerza
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mx = nt.nodes.new("ShaderNodeMixShader")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(ac.outputs["Color"], em.inputs[0])
    nt.links.new(aa.outputs["Fac"], mx.inputs[0])
    nt.links.new(tr.outputs[0], mx.inputs[1])
    nt.links.new(em.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs[0])

    o = bpy.data.objects.new(nombre, me); B.sc.collection.objects.link(o)
    o.parent = B.off; o.data.materials.append(m)
    o.visible_shadow = False
    o.visible_diffuse = False; o.visible_glossy = False; o.visible_transmission = False
    return o


def malla_rectangular(x_vals, r_vals):
    uv = []
    nx, nr = len(x_vals), len(r_vals)
    for x in x_vals:
        for rr in r_vals:
            uv.append((float(x), float(rr)))
    caras = []
    for i in range(nx - 1):
        for j in range(nr - 1):
            a = i * nr + j
            caras.append((a, a + 1, a + nr + 1, a + nr))
    return uv, caras


def escena_negra(dist):
    """Ambiente negro completamente (sin piso), con luces de estudio para el cobre y cámara lateral."""
    import bpy
    from mathutils import Vector

    wd = bpy.data.worlds.new("W"); B.sc.world = wd; wd.use_nodes = True
    wd.node_tree.nodes["Background"].inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)

    def area(name, loc, size, energy, color, target=(0, 0, 0)):
        Ld = bpy.data.lights.new(name, 'AREA'); Ld.energy = energy; Ld.size = size; Ld.color = color
        o = bpy.data.objects.new(name, Ld); B.sc.collection.objects.link(o); o.location = loc
        o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()

    area("Key",  (-1.6, -1.5, 1.5), 1.2, 170, (1, 0.93, 0.86))
    area("Rim",  (0.8, 1.8, 1.0), 0.5, 240, (0.5, 0.7, 1.0))
    area("Fill", (1.9, -1.0, 0.4), 1.5, 55, (1, 1, 1))
    area("Top",  (0, 0.4, 2.2), 0.8, 70, (1, 1, 1))

    cam = bpy.data.cameras.new("Cam"); cam.lens = 85
    co = bpy.data.objects.new("Cam", cam); B.sc.collection.objects.link(co); B.sc.camera = co
    co.location = (0.0, -dist, 0.0)
    co.rotation_euler = (Vector((0, 0, 0)) - co.location).to_track_quat('-Z', 'Y').to_euler()


def main():
    import bpy

    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    samples = int(argv[0]) if len(argv) > 0 else 24
    out = argv[1] if len(argv) > 1 else os.path.join(HERE, "vis_cfd_t5_preview.png")
    modo = argv[2] if len(argv) > 2 else "v_4x5"
    cfg = MODOS[modo]

    d = np.load(NPZ)
    x_mm, r_mm, mach_2d = d["x_mm"], d["r_mm"], d["mach"]

    z, r = F.perfil()
    z, r = F.remuestrear(z, r, n=320)
    x_mm, r_asc, m_fill = alinear_y_limpiar(x_mm, r_mm, mach_2d, z, r)

    B.iniciar()
    # Vista lateral pura (rot_z = 0°), tobera apuntando hacia abajo (rot_y = 90°)
    B.rig.rotation_euler = (0.0, math.radians(90.0), 0.0)
    B.off.location = (cfg["off_x"], 0.0, 0.0)

    # 1. Fluido interior recortado exactamente por el perfil
    uv_in, caras_in, _ = F.malla(z, r, np.zeros_like(z), nr=65, inset=0.04, lado=0)
    u_in = np.array([p[0] for p in uv_in], dtype=np.float32)
    v_in = np.array([p[1] for p in uv_in], dtype=np.float32)
    vals_in = muestrear_campo_2d(u_in, v_in, x_mm, r_asc, m_fill)
    cols_in = [F.color(MAPA, float(v) / MMAX) for v in vals_in]
    B.malla_color(uv_in, caras_in, cols_in, y=B.Y_CAMPO, fuerza=EMIT, nombre="CFD_Interior", glow=GLOW)

    # 2. Fluido exterior bajando desde z[-1]
    x_out = np.linspace(float(z[-1]), cfg["x_max"], 240)
    r_out = np.linspace(-32.0, 32.0, 129)
    uv_out, caras_out = malla_rectangular(x_out, r_out)
    u_o = np.array([p[0] for p in uv_out], dtype=np.float32)
    v_o = np.array([p[1] for p in uv_out], dtype=np.float32)
    vals_out = muestrear_campo_2d(u_o, v_o, x_mm, r_asc, m_fill)
    cols_out = [F.color(MAPA, float(v) / MMAX) for v in vals_out]

    alpha_mach = np.clip((vals_out - 0.25) / 0.55, 0.0, 1.0)
    alpha_rad = np.clip((32.0 - np.abs(v_o)) / 5.0, 0.0, 1.0)
    alpha_x = np.clip((cfg["x_max"] - u_o) / 10.0, 0.0, 1.0)
    fuera_boca = np.clip((np.abs(v_o) - float(r[-1])) / 3.0, 0.0, 1.0)
    fade_salida = 1.0 - fuera_boca * np.clip(1.0 - (u_o - float(z[-1])) / 6.0, 0.0, 1.0)
    alphas_out = alpha_mach * alpha_rad * alpha_x * fade_salida
    malla_color_alpha(uv_out, caras_out, cols_out, alphas_out, y=B.Y_CAMPO, fuerza=EMIT, nombre="CFD_Pluma")

    escena_negra(cfg["dist"])
    B.render(out, samples=samples, ancho=cfg["ancho"], alto=cfg["alto"])


if __name__ == "__main__":
    main()
