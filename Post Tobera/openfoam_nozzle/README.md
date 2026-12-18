# OpenFOAM nozzle startup case

This case uses the Rao nozzle profile in `kit_tobera/escena/perfil_campana_Rao_mm.csv`.
`generate_case.py` creates the OpenFOAM dictionaries and a 5-degree axisymmetric wedge
mesh definition. The simulation uses OpenFOAM 13 `shockFluid`, ideal air (`gamma = 1.4`),
laminar transport, and a 300 K stagnation temperature.

## Design point

The chamber stagnation pressure is selected so that the quasi-1D isentropic exit pressure
equals standard atmospheric pressure:

- Ambient static pressure: 101325 Pa
- Chamber stagnation pressure: about 1.481 MPa absolute
- Chamber stagnation temperature: 300 K
- Isentropic exit Mach: 2.40
- Ideal exit static pressure: 101325 Pa

The chamber total pressure is ramped over 10 microseconds; the inlet velocity is
pressure-driven, and the total-temperature boundary holds 300 K. The nozzle interior
starts at ambient conditions, so the calculation represents startup, not a fully
developed steady flow.

## Run on this Windows workstation

The Ubuntu distribution must be running under WSL 2 and OpenFOAM 13 must be installed.
From PowerShell in this directory:

```powershell
py -3.13 -m venv ..\..\.venv313
..\..\.venv313\Scripts\python.exe -m pip install matplotlib meshio imageio-ffmpeg
..\..\.venv313\Scripts\python.exe .\generate_case.py
.\run_case.ps1
```

The runner copies the case to the Linux filesystem to avoid OpenFOAM path issues with
spaces and slower Windows-mounted I/O. Logs and time directories are stored in
`~/OpenFOAM/nozzle_case` inside Ubuntu.

## Render a 2D animation

After the simulation completes, export the saved fields from Ubuntu:

```bash
export HWLOC_COMPONENTS=-gl
. /opt/openfoam13/etc/bashrc
foamToVTK -case "$HOME/OpenFOAM/nozzle_case" -useTimeName -fields '(p T U)'
```

In PowerShell, resolve the VTK folder and render the Mach-number video:

```powershell
$linuxCase = ((wsl.exe -d Ubuntu -- bash -lc 'printf %s "$HOME"').Trim()) + '/OpenFOAM/nozzle_case'
$vtkDir = (wsl.exe -d Ubuntu -- wslpath -w "$linuxCase/VTK").Trim()
..\..\.venv313\Scripts\python.exe .\render_animation.py `
  "$vtkDir" `
  --output .\nozzle_startup.mp4
```

Use `--field pressure` or `--field temperature` for those fields instead. The MP4 is
an illustrative visualization of a coarse axisymmetric wedge, not validated CFD. With
the default 24 fps and 2.5-microsecond output interval, the default 597.5-microsecond
run produces a 10-second video.

## Limits

This model neglects combustion, species, humidity, turbulence, and detailed viscous nozzle
losses. Matching the ideal exit pressure to ambient minimizes persistent shock cells at the 
design point, but startup waves and small numerical/viscous pressure mismatches can still occur.


## 3D JAX animation (`sim_jax_3d_video.py`)

Runs the same axisymmetric Euler solver as `sim_jax_nativa_video.py` (MUSCL + HLLC,
2 mm wall, P0 = 2 MPa) and renders each frame in 3D with a ray marcher written in JAX:
the (x, r) field is revolved around the axis, the copper nozzle is drawn with a 90° cut-away,
the Mach field is painted on the two cut faces, and the jet glows as an emissive volume.
Solver and renderer both run on the GPU; frames are piped to ffmpeg.

JAX has no CUDA build for Windows, so run it in WSL. Without pip/venv in WSL, the Linux
wheels can be installed from Windows:

```powershell
..\..\.venv313\Scripts\python.exe -m pip install --target \\wsl.localhost\Ubuntu\home\<user>\jaxlibs `
  --platform manylinux_2_28_x86_64 --platform manylinux2014_x86_64 --python-version 3.14 `
  --only-binary=:all: "jax[cuda12]" matplotlib imageio-ffmpeg tqdm pillow
# plus the nvidia-*-cu12 wheels listed in jax_cuda12_plugin's METADATA (installed with --no-deps)
```

```bash
PYTHONPATH=~/jaxlibs python3 sim_jax_3d_video.py                       # 1080x1920, 30 fps, 15 s
PYTHONPATH=~/jaxlibs python3 sim_jax_3d_video.py --nx 1280 --frames 1 --scale 0.5 \
    --no-video --png prueba.png --test-cams 0,0.5,1                     # framing test
```

On an RTX 3060: about 3.8 ms per solver step on the 1280-cell mesh, and about 1 s per
1080x1920 frame for the render.
