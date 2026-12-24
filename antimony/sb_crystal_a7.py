import marimo

__generated_with = "0.23.13"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    cube_slider = mo.ui.slider(
        start=8,
        stop=20,
        step=1,
        value=14,
        label="Size of sample, Å",
        show_value=True,
        debounce=True,
    )

    layer_slider = mo.ui.slider(
        start=1,
        stop=3,
        step=1,
        value=3,
        label="Number of layers",
        show_value=True,
        debounce=True,
    )

    show_cell = mo.ui.checkbox(
        value=True,
        label="Unit cell",
    )

    distortion_slider = mo.ui.slider(
        start=0,
        stop=100,
        step=1,
        value=100,
        label="A7 distortion, %",
        show_value=True,
        debounce=True,
    )

    mo.vstack([
        mo.hstack([cube_slider, layer_slider, show_cell]),
        distortion_slider,
    ])

    return cube_slider, layer_slider, show_cell, distortion_slider


@app.cell(hide_code=True)
def _():
    import pyvista as pv

    plotter = pv.Plotter()
    plotter.set_background("#20253b")
    plotter.add_axes()

    plotter.camera_position = [
        (25, 25, 25),
        (0, 0, 0),
        (0, 0, 1),
    ]

    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = 16.0
    scene = plotter.trame.show(mode="client")

    scene # noqa
    return plotter, pv, scene


@app.cell(hide_code=True)
def _(cube_slider, layer_slider, show_cell, distortion_slider,
      plotter, pv, scene):
    import numpy as np

    t = distortion_slider.value / 100.0

    a = 4.50661
    alpha_deg = 60.0 + t * (57.0 + 6.5 / 60.0 - 60.0)
    u = 0.25 + t * (0.233 - 0.25)

    alpha = np.deg2rad(alpha_deg)

    a1 = a * np.array([1.0, 0.0, 0.0])

    a2 = a * np.array([
        np.cos(alpha),
        np.sin(alpha),
        0.0
    ])

    x3 = np.cos(alpha)
    y3 = (np.cos(alpha) - np.cos(alpha)**2) / np.sin(alpha)
    z3 = np.sqrt(1.0 - x3**2 - y3**2)

    a3 = a * np.array([x3, y3, z3])

    lattice = np.array([a1, a2, a3])

    fractional_positions = np.array([
        [u, u, u],
        [1.0 - u, 1.0 - u, 1.0 - u],
    ])

    atom_positions = fractional_positions @ lattice

    bits = [
        (i, j, k)
        for i in (0, 1)
        for j in (0, 1)
        for k in (0, 1)
    ]

    vertices = np.array([
        i * a1 + j * a2 + k * a3
        for i, j, k in bits
    ])

    lines = []

    for i in range(len(bits)):
        for j in range(i + 1, len(bits)):
            differences = sum(
                x != y for x, y in zip(bits[i], bits[j])
            )

            if differences == 1:
                lines.extend([2, i, j])

    ez = (a1 + a2 + a3) / np.linalg.norm(a1 + a2 + a3)
    ex = (a2 - a1) / np.linalg.norm(a2 - a1)
    ey = np.cross(ez, ex)

    basis = np.column_stack([ex, ey, ez])

    candidate_positions = np.array([
        position + i * a1 + j * a2 + k * a3
        for i in range(-6, 7)
        for j in range(-6, 7)
        for k in range(-6, 7)
        for position in atom_positions
    ])

    center = atom_positions.mean(axis=0)

    candidate_positions = (candidate_positions - center) @ basis

    sample_width = cube_slider.value
    layer_period = np.dot(a1, ez)

    mask_xy = np.all(
        np.abs(candidate_positions[:, :2]) <= sample_width / 2,
        axis=1,
    )

    layer_count = int(layer_slider.value)
    first_layer = - (layer_count // 2)

    layer_index = np.rint(
        candidate_positions[:, 2] / layer_period
    ).astype(int)

    mask_z = (
        (layer_index >= first_layer)
        * (layer_index < first_layer + layer_count)
    )

    crystal_positions = candidate_positions[mask_xy & mask_z]

    for name in ("cell", "atoms", "short_bonds", "long_bonds"):
        plotter.remove_actor(
            name,
            reset_camera=False,
            render=False,
        )

    if show_cell.value:
        cell = pv.PolyData((vertices - center) @ basis)
        cell.lines = np.array(lines)

        plotter.add_mesh(
            cell,
            name="cell",
            color="#8abbd8",
            line_width=3,
            reset_camera=False,
            render=False,
        )


    atom_geometry = pv.Sphere(
        radius=0.85,
        theta_resolution=24,
        phi_resolution=24,
    )

    atoms = pv.PolyData(crystal_positions).glyph(
        geom=atom_geometry,
        orient=False,
        scale=False,
    )

    plotter.add_mesh(
        atoms,
        name="atoms",
        color="#d5d9df",
        smooth_shading=True,
        reset_camera=False,
        render=False,
    )

    delta = (1 - 2 * u) * (a1 + a2 + a3)

    d_short = np.linalg.norm(delta - a1 - a2)
    d_long = np.linalg.norm(delta - a1)

    pair_i, pair_j = np.triu_indices(
        len(crystal_positions),
        k=1,
    )

    distances = np.linalg.norm(
        crystal_positions[pair_i] - crystal_positions[pair_j],
        axis=1,
    )

    short_bonds = distances <= d_short + 1e-6

    long_bonds = (
        (distances > d_short + 1e-6)
        & (distances <= d_long + 1e-6)
    )

    for name, mask, radius in [
        ("short_bonds", short_bonds, 0.12),
        ("long_bonds", long_bonds, 0.12 * (1 - t)),
    ]:
        if radius <= 0 or not np.any(mask):
            continue

        connectivity = np.column_stack([
            np.full(np.count_nonzero(mask), 2),
            pair_i[mask],
            pair_j[mask],
        ]).ravel()

        bonds = pv.PolyData(
            crystal_positions,
            lines=connectivity,
        ).tube(
            radius=radius,
            n_sides=12,
            capping=False,
        )

        plotter.add_mesh(
            bonds,
            name=name,
            color="a8b8c8",
            smooth_shading=True,
            reset_camera=False,
            render=False,
        )

    scene.viewer.update()
    return  # noqa


if __name__ == "__main__":
    app.run()
