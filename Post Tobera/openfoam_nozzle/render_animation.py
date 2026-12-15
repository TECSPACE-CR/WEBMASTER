"""Render OpenFOAM VTK snapshots as a square 2D nozzle-flow video."""

import argparse
from pathlib import Path

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import meshio
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import PolyCollection

GAMMA = 1.4
R_AIR = 287.05

FIELD_SETTINGS = {
    "mach": ("Mach number", "Mach", 0.0, 4.0),
    "pressure": ("Static pressure", "Pressure (MPa absolute)", 0.1, 3.0),
    "temperature": ("Static temperature", "Temperature (K)", 100.0, 800.0),
}


def frame_time(path):
    try:
        token = path.stem.rsplit("_", 1)[1]
        time = float(token)
    except (IndexError, ValueError):
        return None
    if time != 0 and not any(character in token for character in ".eE"):
        return None
    return time


def read_frames(vtk_dir, max_frames):
    frames = []
    for path in vtk_dir.glob("*.vtk"):
        time = frame_time(path)
        if time is not None:
            frames.append((time, path))
    frames.sort()
    if max_frames:
        frames = frames[:max_frames]
    if not frames:
        raise FileNotFoundError(
            "No time-named .vtk files found. Export with foamToVTK -useTimeName."
        )
    return frames


def projected_cells(mesh):
    points = mesh.points
    polygons = []
    for block in mesh.cells:
        for cell in block.data:
            coordinates = points[cell]
            projected = np.column_stack(
                (
                    coordinates[:, 0] * 1000.0,
                    np.hypot(coordinates[:, 1], coordinates[:, 2]) * 1000.0,
                )
            )
            projected = np.unique(np.round(projected, decimals=9), axis=0)
            center = projected.mean(axis=0)
            angles = np.arctan2(
                projected[:, 1] - center[1], projected[:, 0] - center[0]
            )
            polygon = projected[np.argsort(angles)]
            polygons.append(polygon)
            polygons.append(polygon[::-1] * (1, -1))
    return polygons


def cell_values(mesh, field):
    values = mesh.cell_data.get(field)
    if values is None:
        raise ValueError(f"VTK data does not contain the '{field}' cell field.")
    return np.concatenate(values)


def values_for_field(mesh, field):
    if field == "mach":
        velocity = cell_values(mesh, "U")
        temperature = cell_values(mesh, "T")
        speed = np.linalg.norm(velocity, axis=1)
        return speed / np.sqrt(GAMMA * R_AIR * temperature)
    if field == "pressure":
        return cell_values(mesh, "p") / 1e6
    return cell_values(mesh, "T")


def render(vtk_dir, output, field, fps, max_frames, cmap="magma"):
    frames = read_frames(vtk_dir, max_frames)
    first_mesh = meshio.read(frames[0][1])
    polygons = projected_cells(first_mesh)
    title, colorbar_label, vmin, vmax = FIELD_SETTINGS[field]

    fig, ax = plt.subplots(figsize=(10.8, 10.8), dpi=100)
    fig.patch.set_facecolor("#101820")
    ax.set_facecolor("#101820")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(first_mesh.points[:, 0].min() * 1000, first_mesh.points[:, 0].max() * 1000)
    ax.set_ylim(-35, 35)
    ax.set_xlabel("Axial distance (mm)", color="white")
    ax.set_ylabel("Radius (mm)", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("#718096")
    ax.set_title(
        "NOZZLE STARTUP  |  AIR",
        color="white",
        fontsize=20,
        fontweight="bold",
        pad=22,
    )
    fig.text(
        0.5,
        0.925,
        f"{title}  |  Illustrative 2D compressible-flow model",
        color="#cbd5e0",
        ha="center",
        fontsize=11,
    )
    fig.text(
        0.5,
        0.045,
        "Ideal gas  |  laminar  |  300 K  |  1.481 MPa chamber design point",
        color="#a0aec0",
        ha="center",
        fontsize=10,
    )

    collection = PolyCollection(
        polygons,
        array=np.repeat(values_for_field(first_mesh, field), 2),
        cmap=cmap,
        edgecolors="none",
        linewidths=0,
        clim=(vmin, vmax),
        antialiased=False,
        rasterized=True,
    )
    ax.add_collection(collection)
    colorbar = fig.colorbar(collection, ax=ax, pad=0.025, shrink=0.8)
    colorbar.set_label(colorbar_label, color="white")
    colorbar.ax.tick_params(colors="white")
    time_label = ax.text(
        0.02,
        0.97,
        "",
        transform=ax.transAxes,
        color="white",
        ha="left",
        va="top",
        fontsize=12,
        bbox={"facecolor": "#101820", "alpha": 0.75, "edgecolor": "none"},
    )
    fig.subplots_adjust(left=0.1, right=0.88, top=0.88, bottom=0.1)
    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    writer = FFMpegWriter(
        fps=fps,
        codec="libx264",
        bitrate=5000,
        extra_args=["-pix_fmt", "yuv420p"],
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    with writer.saving(fig, str(output), dpi=100):
        for index, (time, path) in enumerate(frames):
            mesh = first_mesh if index == 0 else meshio.read(path)
            collection.set_array(np.repeat(values_for_field(mesh, field), 2))
            time_label.set_text(f"t = {time * 1e6:.2f} us")
            writer.grab_frame()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vtk_dir", type=Path, help="foamToVTK output directory")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("nozzle_startup.mp4"),
    )
    parser.add_argument(
        "--field", choices=FIELD_SETTINGS, default="mach", help="field to animate"
    )
    parser.add_argument("--cmap", default="magma", help="matplotlib colormap")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument(
        "--max-frames", type=int, default=0, help="limit frames (0 renders all)"
    )
    args = parser.parse_args()
    if args.fps < 1 or args.max_frames < 0:
        parser.error("--fps must be positive and --max-frames cannot be negative")
    render(args.vtk_dir, args.output, args.field, args.fps, args.max_frames, cmap=args.cmap)
    print(f"Rendered {args.field} animation to {args.output}")


if __name__ == "__main__":
    main()
