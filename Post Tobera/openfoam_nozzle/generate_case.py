import csv
import json
import math
from pathlib import Path


CASE = Path(__file__).resolve().parent
ASSETS = CASE.parent / "kit_tobera" / "escena"
PROFILE = ASSETS / "perfil_campana_Rao_mm.csv"
DIMS_FILE = ASSETS / "dims.json"

GAMMA = 1.4
R_AIR = 287.05
CP_AIR = 1004.5
T0 = 300.0
P_AMBIENT = 101325.0
DX_MM = 0.5
PLENUM_MM = 10.0
PLUME_LENGTH_MM = 120.0
FARFIELD_RADIUS_MM = 80.0
INNER_CELLS = 32
OUTER_CELLS = 24
HALF_WEDGE_DEG = 2.5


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


def read_geometry():
    with PROFILE.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    z = [float(row["z_mm"]) for row in rows]
    r = [float(row["radio_mm"]) for row in rows]
    if len(z) < 3 or any(b <= a for a, b in zip(z, z[1:])):
        raise ValueError("The nozzle profile must have increasing axial coordinates.")

    dims = json.loads(DIMS_FILE.read_text(encoding="utf-8"))
    throat_radius = min(r)
    exit_radius = r[-1]
    chamber_radius = float(dims["rch"])
    throat_area_ratio = (chamber_radius / throat_radius) ** 2
    exit_area_ratio = (exit_radius / throat_radius) ** 2
    inlet_mach = mach_for_area(throat_area_ratio, supersonic=False)
    exit_mach = mach_for_area(exit_area_ratio, supersonic=True)
    exit_pressure_ratio = (
        1.0 + (GAMMA - 1.0) * 0.5 * exit_mach**2
    ) ** (-GAMMA / (GAMMA - 1.0))
    p0 = P_AMBIENT / exit_pressure_ratio
    inlet_temperature = T0 / (
        1.0 + (GAMMA - 1.0) * 0.5 * inlet_mach**2
    )
    inlet_pressure = p0 * (
        1.0 + (GAMMA - 1.0) * 0.5 * inlet_mach**2
    ) ** (-GAMMA / (GAMMA - 1.0))
    inlet_velocity = inlet_mach * math.sqrt(
        GAMMA * R_AIR * inlet_temperature
    )

    nozzle_length = z[-1]
    nozzle_x = [round(i * DX_MM, 8) for i in range(math.floor(nozzle_length / DX_MM) + 1)]
    nozzle_x.extend((nozzle_length, z[r.index(throat_radius)]))
    nozzle_x = sorted(set(x for x in nozzle_x if 0.0 <= x <= nozzle_length))
    nozzle_r = [float_interp(x, z, r) for x in nozzle_x]

    plenum_steps = round(PLENUM_MM / DX_MM)
    upstream_x = [
        -PLENUM_MM + i * DX_MM for i in range(plenum_steps + 1)
    ] + nozzle_x[1:]
    upstream_r = [chamber_radius] * (plenum_steps + 1) + nozzle_r[1:]

    plume_steps = round(PLUME_LENGTH_MM / DX_MM)
    downstream_x = [
        nozzle_length + i * DX_MM for i in range(plume_steps + 1)
    ]

    return {
        "profile_z": z,
        "profile_r": r,
        "chamber_radius": chamber_radius,
        "throat_radius": throat_radius,
        "exit_radius": exit_radius,
        "nozzle_length": nozzle_length,
        "upstream_x": upstream_x,
        "upstream_r": upstream_r,
        "downstream_x": downstream_x,
        "inlet_mach": inlet_mach,
        "exit_mach": exit_mach,
        "exit_pressure_ratio": exit_pressure_ratio,
        "p0": p0,
        "inlet_pressure": inlet_pressure,
        "inlet_temperature": inlet_temperature,
        "inlet_velocity": inlet_velocity,
    }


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

    def block(x0, x1, r0_left, r1_left, r0_right, r1_right, nr):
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
            "hex ({}) (1 {} 1) simpleGrading (1 1 1)".format(
                " ".join(map(str, vertices)), nr
            )
        )
        patches["wedge1"].append((a, d, c, b))
        patches["wedge2"].append((ap, bp, cp, dp))
        return vertices

    xs = data["upstream_x"]
    rs = data["upstream_r"]
    for i in range(len(xs) - 1):
        vertices = block(xs[i], xs[i + 1], 0.0, rs[i], 0.0, rs[i + 1], INNER_CELLS)
        a, b, c, d, ap, bp, cp, dp = vertices
        patches["nozzleWall"].append((d, c, cp, dp))
        if i == 0:
            patches["inlet"].append((a, d, dp, ap))

    nozzle_length = data["nozzle_length"]
    exit_radius = data["exit_radius"]
    farfield_radius = FARFIELD_RADIUS_MM
    downstream_x = data["downstream_x"]
    plume_radii = [
        min(
            exit_radius + max(0.0, x - nozzle_length) * math.tan(math.radians(7.0)),
            farfield_radius * 0.65,
        )
        for x in downstream_x
    ]

    for i in range(len(downstream_x) - 1):
        x0, x1 = downstream_x[i], downstream_x[i + 1]
        inner = block(
            x0, x1, 0.0, plume_radii[i], 0.0, plume_radii[i + 1], INNER_CELLS
        )
        outer = block(
            x0,
            x1,
            plume_radii[i],
            farfield_radius,
            plume_radii[i + 1],
            farfield_radius,
            OUTER_CELLS,
        )
        if i == 0:
            a, b, c, d, ap, bp, cp, dp = outer
            patches["ambientInlet"].append((a, d, dp, ap))
        a, b, c, d, ap, bp, cp, dp = outer
        patches["farfield"].append((d, c, cp, dp))
        if i == len(downstream_x) - 2:
            for vertices in (inner, outer):
                a, b, c, d, ap, bp, cp, dp = vertices
                patches["outlet"].append((b, c, cp, bp))

    def faces(name):
        return "\n".join(
            "            ({})".format(" ".join(map(str, face)))
            for face in patches[name]
        )

    boundary = []
    for name in ("inlet", "outlet", "nozzleWall", "ambientInlet", "farfield"):
        patch_type = "wall" if name == "nozzleWall" else "patch"
        boundary.append(
            "    {}\n    {{\n        type {};\n        faces\n        (\n{}\n        );\n    }}".format(
                name, patch_type, faces(name)
            )
        )
    for name in ("wedge1", "wedge2"):
        boundary.append(
            "    {}\n    {{\n        type wedge;\n        faces\n        (\n{}\n        );\n    }}".format(
                name, faces(name)
            )
        )

    vertices_text = "\n".join(
        "    ({:.12g} {:.12g} {:.12g})".format(*xyz) for xyz in points
    )
    return """FoamFile
{{
    version 2.0;
    format ascii;
    class dictionary;
    object blockMeshDict;
}}

convertToMeters 1;

vertices
(
{vertices}
);

blocks
(
    {blocks}
);

defaultPatch
{{
    name defaultFaces;
    type empty;
}}

boundary
(
{boundary}
);
""".format(
        vertices=vertices_text,
        blocks="\n    ".join(blocks),
        boundary="\n\n".join(boundary),
    )


def field(object_name, dimensions, internal, patch_entries):
    patches = "\n".join(
        "    {}\n    {{\n{}\n    }}".format(name, body)
        for name, body in patch_entries.items()
    )
    return """FoamFile
{{
    version 2.0;
    format ascii;
    class vol{field_class}Field;
    object {object_name};
}}

dimensions      {dimensions};
internalField   uniform {internal};
boundaryField
{{
{patches}
}}
""".format(
        field_class="Vector" if object_name == "U" else "Scalar",
        object_name=object_name,
        dimensions=dimensions,
        internal=internal,
        patches=patches,
    )


def write_case(data):
    for folder in ("0", "constant", "system"):
        (CASE / folder).mkdir(parents=True, exist_ok=True)

    (CASE / "system" / "blockMeshDict").write_text(
        make_block_mesh(data), encoding="ascii"
    )
    (CASE / "system" / "controlDict").write_text(
        """FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object controlDict;
}

solver          shockFluid;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         5.975e-4;
deltaT          1e-8;
writeControl    adjustableRunTime;
writeInterval   2.5e-6;
purgeWrite      0;
writeFormat     binary;
writeCompression off;
timeFormat      general;
timePrecision   8;
adjustTimeStep  yes;
maxCo           0.25;
maxDeltaT       2e-7;
runTimeModifiable true;
""",
        encoding="ascii",
    )
    (CASE / "system" / "fvSchemes").write_text(
        """FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object fvSchemes;
}

fluxScheme      Kurganov;
ddtSchemes      { default Euler; }
gradSchemes     { default Gauss linear; }
divSchemes      { default none; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes
{
    default linear;
    reconstruct(rho) vanLeer;
    reconstruct(U)  vanLeerV;
    reconstruct(T)  vanLeer;
}
snGradSchemes   { default corrected; }
""",
        encoding="ascii",
    )
    (CASE / "system" / "fvSolution").write_text(
        """FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object fvSolution;
}

solvers
{
    \"(rho|rhoU|rhoE).*\" { solver diagonal; }
    \"U.*\"
    {
        solver smoothSolver;
        smoother GaussSeidel;
        nSweeps 2;
        tolerance 1e-10;
        relTol 0;
    }
    \"e.*\" { $U; tolerance 1e-10; relTol 0; }
}
PIMPLE {}
""",
        encoding="ascii",
    )
    (CASE / "constant" / "physicalProperties").write_text(
        """FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object physicalProperties;
}

thermoType
{
    type hePsiThermo;
    mixture pureMixture;
    transport sutherland;
    thermo hConst;
    equationOfState perfectGas;
    specie specie;
    energy sensibleInternalEnergy;
}
mixture
{
    specie { molWeight 28.96; }
    thermodynamics { Cp 1004.5; hf 0; }
    transport { As 1.458e-06; Ts 110.4; Pr 1; }
}
""",
        encoding="ascii",
    )
    (CASE / "constant" / "momentumTransport").write_text(
        """FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object momentumTransport;
}

simulationType laminar;
""",
        encoding="ascii",
    )

    p_patches = {
        "inlet": (
            "type uniformTotalPressure;\n"
            "        rho none;\n"
            "        psi psi;\n"
            "        gamma 1.4;\n"
            "        p0 table ((0 101325) (1e-5 {:.9g}));\n"
            "        value uniform 101325;"
        ).format(
            data["p0"]
        ),
        "outlet": (
            "type waveTransmissive;\n        field p;\n        psi psi;\n"
            "        gamma 1.4;\n        fieldInf 101325;\n"
            "        lInf 0.12;\n        value uniform 101325;"
        ),
        "nozzleWall": "type zeroGradient;",
        "ambientInlet": "type fixedValue;\n        value uniform 101325;",
        "farfield": (
            "type totalPressure;\n        rho none;\n        psi psi;\n"
            "        gamma 1.4;\n        p0 uniform 101325;\n"
            "        value uniform 101325;"
        ),
        "wedge1": "type wedge;",
        "wedge2": "type wedge;",
    }
    u_patches = {
        "inlet": (
            "type pressureInletOutletVelocity;\n"
            "        value uniform (0 0 0);"
        ),
        "outlet": (
            "type inletOutlet;\n        inletValue uniform (0 0 0);\n"
            "        value uniform (0 0 0);"
        ),
        "nozzleWall": "type noSlip;",
        "ambientInlet": (
            "type pressureInletOutletVelocity;\n"
            "        value uniform (0 0 0);"
        ),
        "farfield": (
            "type pressureInletOutletVelocity;\n"
            "        value uniform (0 0 0);"
        ),
        "wedge1": "type wedge;",
        "wedge2": "type wedge;",
    }
    t_patches = {
        "inlet": (
            "type totalTemperature;\n"
            "        gamma 1.4;\n"
            "        T0 uniform {:.9g};\n"
            "        value uniform {:.9g};"
        ).format(T0, T0),
        "outlet": "type zeroGradient;",
        "nozzleWall": "type zeroGradient;",
        "ambientInlet": "type fixedValue;\n        value uniform 300;",
        "farfield": (
            "type inletOutlet;\n        inletValue uniform 300;\n"
            "        value uniform 300;"
        ),
        "wedge1": "type wedge;",
        "wedge2": "type wedge;",
    }
    (CASE / "0" / "p").write_text(
        field("p", "[1 -1 -2 0 0 0 0]", "101325", p_patches),
        encoding="ascii",
    )
    (CASE / "0" / "U").write_text(
        field("U", "[0 1 -1 0 0 0 0]", "(0 0 0)", u_patches),
        encoding="ascii",
    )
    (CASE / "0" / "T").write_text(
        field("T", "[0 0 0 1 0 0 0]", "300", t_patches),
        encoding="ascii",
    )

    summary = {
        "solver": "OpenFOAM 13 shockFluid, transient compressible",
        "model": "Axisymmetric 5-degree wedge; laminar, ideal air, perfect gas",
        "gamma": GAMMA,
        "R_air_J_kg_K": R_AIR,
        "T0_K": T0,
        "ambient_pressure_Pa": P_AMBIENT,
        "chamber_stagnation_pressure_Pa": data["p0"],
        "chamber_stagnation_pressure_MPa": data["p0"] / 1e6,
        "quasi_1d_inlet_static_pressure_estimate_Pa": data["inlet_pressure"],
        "inlet_pressure_boundary": "uniformTotalPressure, 10 us ramp",
        "inlet_total_temperature_boundary_K": T0,
        "inlet_velocity_boundary": "pressureInletOutletVelocity",
        "quasi_1d_inlet_mach_estimate": data["inlet_mach"],
        "quasi_1d_inlet_static_temperature_estimate_K": data["inlet_temperature"],
        "quasi_1d_inlet_velocity_estimate_m_s": data["inlet_velocity"],
        "exit_area_ratio": (data["exit_radius"] / data["throat_radius"]) ** 2,
        "isentropic_exit_mach": data["exit_mach"],
        "isentropic_exit_pressure_Pa": data["p0"] * data["exit_pressure_ratio"],
        "mesh_spacing_mm": DX_MM,
        "mesh_radial_cells_inner": INNER_CELLS,
        "mesh_radial_cells_outer": OUTER_CELLS,
        "mesh_outer_radius_mm": FARFIELD_RADIUS_MM,
        "mesh_downstream_length_mm": PLUME_LENGTH_MM,
    }
    (CASE / "design_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    result = write_case(read_geometry())
    print(json.dumps(result, indent=2))
