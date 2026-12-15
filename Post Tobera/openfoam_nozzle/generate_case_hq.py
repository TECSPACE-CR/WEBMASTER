"""generate_case_hq.py — Caso OpenFOAM 13 de alta resolución con grosor real de pared,
dominio exterior ampliado (320 mm x 120 mm) y aire rodeando el perfil exterior.
"""
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "kit_tobera" / "escena"
PROFILE = ASSETS / "perfil_campana_Rao_mm.csv"
DIMS_FILE = ASSETS / "dims.json"

GAMMA = 1.4
R_AIR = 287.05
CP_AIR = 1004.5
T0 = 300.0
P_AMBIENT = 101325.0

# Parámetros optimizados: grosor real, dominio 320x120 mm, sin micro-celdas en garganta/salida
DX_MM = 0.40
PLENUM_MM = 10.0
PLUME_LENGTH_MM = 320.0
FARFIELD_RADIUS_MM = 120.0
INNER_CELLS = 36
WALL_CELLS = 4
OUTER_CELLS = 24
HALF_WEDGE_DEG = 2.5
END_TIME_S = 0.0012
WRITE_INTERVAL_S = 3.333333e-6  # ~360 frames (15.0 s a 24 fps)


def area_ratio(mach):
    return (
        (1.0 / mach)
        * (2.0 / (GAMMA + 1.0) * (1.0 + (GAMMA - 1.0) * 0.5 * mach**2))
        ** ((GAMMA + 1.0) / (2.0 * (GAMMA - 1.0)))
    )


def mach_for_area(area, supersonic):
    lo, hi = (1.0, 20.0) if supersonic else (1e-7, 1.0)
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if (area_ratio(mid) < area) == supersonic:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def float_interp(x, xs, ys):
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    fraction = (x - xs[lo]) / (xs[hi] - xs[lo])
    return ys[lo] + fraction * (ys[hi] - ys[lo])


def read_geometry():
    with PROFILE.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    z = [float(row["z_mm"]) for row in rows]
    r = [float(row["radio_mm"]) for row in rows]
    dims = json.loads(DIMS_FILE.read_text(encoding="utf-8"))

    throat_radius = min(r)
    exit_radius = r[-1]
    chamber_radius = float(dims["rch"])
    wall_w = float(dims["w"])

    throat_area_ratio = (chamber_radius / throat_radius) ** 2
    exit_area_ratio = (exit_radius / throat_radius) ** 2
    inlet_mach = mach_for_area(throat_area_ratio, supersonic=False)
    exit_mach = mach_for_area(exit_area_ratio, supersonic=True)
    exit_pressure_ratio = (1.0 + (GAMMA - 1.0) * 0.5 * exit_mach**2) ** (-GAMMA / (GAMMA - 1.0))
    p0 = P_AMBIENT / exit_pressure_ratio
    inlet_temperature = T0 / (1.0 + (GAMMA - 1.0) * 0.5 * inlet_mach**2)
    inlet_pressure = p0 * (1.0 + (GAMMA - 1.0) * 0.5 * inlet_mach**2) ** (-GAMMA / (GAMMA - 1.0))
    inlet_velocity = inlet_mach * math.sqrt(GAMMA * R_AIR * inlet_temperature)

    nozzle_length = z[-1]
    zt = z[r.index(throat_radius)]
    raw_x = [round(i * DX_MM, 8) for i in range(math.floor(nozzle_length / DX_MM) + 1)]
    # Eliminar nodos regulares demasiado cerca de garganta o salida para no crear micro-celdas
    nozzle_x = [
        x for x in raw_x
        if abs(x - zt) > 0.45 * DX_MM and abs(x - nozzle_length) > 0.45 * DX_MM
    ]
    nozzle_x.extend((0.0, zt, nozzle_length))
    nozzle_x = sorted(set(x for x in nozzle_x if 0.0 <= x <= nozzle_length))
    nozzle_r = [float_interp(x, z, r) for x in nozzle_x]

    plenum_steps = round(PLENUM_MM / DX_MM)
    plenum_x = [-PLENUM_MM + i * DX_MM for i in range(plenum_steps + 1)]
    upstream_x = plenum_x + nozzle_x[1:]
    upstream_r = [chamber_radius] * (plenum_steps + 1) + nozzle_r[1:]

    plume_steps = round(PLUME_LENGTH_MM / DX_MM)
    downstream_x = [nozzle_length + i * DX_MM for i in range(plume_steps + 1)]

    return {
        "chamber_radius": chamber_radius,
        "throat_radius": throat_radius,
        "exit_radius": exit_radius,
        "wall_w": wall_w,
        "nozzle_length": nozzle_length,
        "plenum_steps": plenum_steps,
        "nozzle_x": nozzle_x,
        "nozzle_r": nozzle_r,
        "upstream_x": upstream_x,
        "upstream_r": upstream_r,
        "downstream_x": downstream_x,
        "inlet_mach": inlet_mach,
        "exit_mach": exit_mach,
        "p0": p0,
        "inlet_pressure": inlet_pressure,
        "inlet_temperature": inlet_temperature,
        "inlet_velocity": inlet_velocity,
    }


def make_block_mesh(data):
    points = []
    point_ids = {}
    blocks = []
    patches = {
        "inlet": [],
        "outlet": [],
        "nozzleWall": [],
        "ambientInlet": [],
        "farfield": [],
        "wedge1": [],
        "wedge2": [],
    }
    half_angle = math.radians(HALF_WEDGE_DEG)

    def point(x_mm, r_mm, side):
        x, r = x_mm * 0.001, r_mm * 0.001
        key = (round(x, 12), round(r, 12), side)
        if key not in point_ids:
            point_ids[key] = len(points)
            points.append((x, r, side * r * math.tan(half_angle)))
        return point_ids[key]

    def block(x0, x1, r0_left, r1_left, r0_right, r1_right, nr, grading_y=1.0):
        a = point(x0, r0_left, -1)
        b = point(x1, r0_right, -1)
        c = point(x1, r1_right, -1)
        d = point(x0, r1_left, -1)
        ap = point(x0, r0_left, 1)
        bp = point(x1, r0_right, 1)
        cp = point(x1, r1_right, 1)
        dp = point(x0, r1_left, 1)
        vertices = (a, b, c, d, ap, bp, cp, dp)
        blocks.append(
            f"hex ({' '.join(map(str, vertices))}) (1 {nr} 1) simpleGrading (1 {grading_y} 1)"
        )
        patches["wedge1"].append((a, d, c, b))
        patches["wedge2"].append((ap, bp, cp, dp))
        return vertices

    w = data["wall_w"]
    farfield = FARFIELD_RADIUS_MM

    # 1. Canal interior (plenum + tobera)
    xs, rs = data["upstream_x"], data["upstream_r"]
    for i in range(len(xs) - 1):
        v = block(xs[i], xs[i + 1], 0.0, rs[i], 0.0, rs[i + 1], INNER_CELLS)
        a, b, c, d, ap, bp, cp, dp = v
        patches["nozzleWall"].append((d, c, cp, dp))
        if i == 0:
            patches["inlet"].append((a, d, dp, ap))

    # 2. Aire exterior rodeando la pared externa de la tobera (0 <= x <= nozzle_length, r_in + w .. farfield)
    nx_noz, nr_noz = data["nozzle_x"], data["nozzle_r"]
    for i in range(len(nx_noz) - 1):
        r0_out = nr_noz[i] + w
        r1_out = nr_noz[i + 1] + w
        v = block(nx_noz[i], nx_noz[i + 1], r0_out, farfield, r1_out, farfield, OUTER_CELLS, grading_y=4.0)
        a, b, c, d, ap, bp, cp, dp = v
        patches["nozzleWall"].append((a, b, bp, ap))  # pared exterior de la tobera
        patches["farfield"].append((d, c, cp, dp))
        if i == 0:
            patches["ambientInlet"].append((a, d, dp, ap))

    # 3. Pluma aguas abajo: bloque central + banda de estela del labio (grosor w) + bloque exterior
    dx_list = data["downstream_x"]
    re = data["exit_radius"]
    for i in range(len(dx_list) - 1):
        x0, x1 = dx_list[i], dx_list[i + 1]
        # Malla alineada con la salida: inner (0..re), lip (re..re+w), outer (re+w..farfield)
        b_in = block(x0, x1, 0.0, re, 0.0, re, INNER_CELLS)
        b_lip = block(x0, x1, re, re + w, re, re + w, WALL_CELLS)
        b_out = block(x0, x1, re + w, farfield, re + w, farfield, OUTER_CELLS, grading_y=4.0)

        if i == 0:
            # Cara del labio sólido de espesor w en x = nozzle_length
            a, b, c, d, ap, bp, cp, dp = b_lip
            patches["nozzleWall"].append((a, d, dp, ap))
        a, b, c, d, ap, bp, cp, dp = b_out
        patches["farfield"].append((d, c, cp, dp))

        if i == len(dx_list) - 2:
            for v in (b_in, b_lip, b_out):
                a, b, c, d, ap, bp, cp, dp = v
                patches["outlet"].append((b, c, cp, bp))

    def faces(name):
        return "\n".join(f"            ({' '.join(map(str, f))})" for f in patches[name])

    boundary = []
    for name in ("inlet", "outlet", "nozzleWall", "ambientInlet", "farfield"):
        ptype = "wall" if name == "nozzleWall" else "patch"
        boundary.append(f"    {name}\n    {{\n        type {ptype};\n        faces\n        (\n{faces(name)}\n        );\n    }}")
    for name in ("wedge1", "wedge2"):
        boundary.append(f"    {name}\n    {{\n        type wedge;\n        faces\n        (\n{faces(name)}\n        );\n    }}")

    verts = "\n".join(f"    ({x:.10g} {y:.10g} {z:.10g})" for x, y, z in points)
    blks = "\n".join(f"    {b}" for b in blocks)
    return "\n".join([
        "FoamFile\n{\n    version 2.0;\n    format ascii;\n    class dictionary;\n    object blockMeshDict;\n}\n",
        "convertToMeters 1;\n",
        f"vertices\n(\n{verts}\n);\n",
        f"blocks\n(\n{blks}\n);\n",
        "edges\n(\n);\n",
        "boundary\n(\n" + "\n".join(boundary) + "\n);\n",
    ]), len(points), len(blocks)


def write_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def main():
    out_case = HERE / "case_hq"
    data = read_geometry()
    bmd, npts, nblk = make_block_mesh(data)
    write_text(out_case / "system" / "blockMeshDict", bmd)

    # Copiar diccionarios base actualizando controlDict y decomposeParDict
    for rel in ("0/T", "0/U", "0/p", "constant/momentumTransport", "constant/physicalProperties", "system/fvSchemes", "system/fvSolution"):
        write_text(out_case / rel, (HERE / rel).read_text(encoding="utf-8"))

    ctrl = (HERE / "system" / "controlDict").read_text(encoding="utf-8")
    ctrl = ctrl.replace("endTime         0.0006;", f"endTime         {END_TIME_S};")
    ctrl = ctrl.replace("writeInterval   2.5e-06;", f"writeInterval   {WRITE_INTERVAL_S};")
    ctrl = ctrl.replace("maxCo           0.25;", "maxCo           0.65;")
    ctrl = ctrl.replace("maxDeltaT       2e-7;", "maxDeltaT       1e-6;")
    write_text(out_case / "system" / "controlDict", ctrl)

    decomp = (
        "FoamFile\n{\n    version 2.0;\n    format ascii;\n    class dictionary;\n    object decomposeParDict;\n}\n"
        "numberOfSubdomains 4;\nmethod scotch;\n"
    )
    write_text(out_case / "system" / "decomposeParDict", decomp)
    print(f"ok case_hq: {npts} vertices, {nblk} bloques, espesor w={data['wall_w']} mm, pluma={PLUME_LENGTH_MM} mm")


if __name__ == "__main__":
    main()
