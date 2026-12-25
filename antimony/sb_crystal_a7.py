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
        value=20,
        label="Size of the sample, Å",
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
        value=False,
        label="Unit cell",
    )

    strain_slider = mo.ui.slider(
        start=0,
        stop=600,
        step=1,
        value=100,
        label="Rhombohedral strain, %",
        show_value=True,
        debounce=True,
    )

    displacement_slider = mo.ui.slider(
        start=0,
        stop=480,
        step=1,
        value=100,
        label="Internal displacement, %",
        show_value=True,
        debounce=True,
    )

    mo.vstack(
        [
            mo.hstack([cube_slider, layer_slider, show_cell]),
            mo.hstack([strain_slider, displacement_slider]),
        ]
    )

    return (
        cube_slider,
        layer_slider,
        show_cell,
        strain_slider,
        displacement_slider,
        mo,
    )


@app.cell(hide_code=True)
def _(mo, set_camera):
    view_3d = mo.ui.button(
        label="3D",
        on_click=lambda _: set_camera("3D"),
    )

    view_top = mo.ui.button(
        label="Top",
        on_click=lambda _: set_camera("Top"),
    )

    view_x = mo.ui.button(
        label="Side X",
        on_click=lambda _: set_camera("Side X"),
    )

    view_y = mo.ui.button(
        label="Side Y",
        on_click=lambda _: set_camera("Side Y"),
    )

    view_cubic = mo.ui.button(
        label="Cubic [001]",
        on_click=lambda _: set_camera("Cubic [001]"),
    )

    mo.hstack(
        [view_3d, view_top, view_x, view_y, view_cubic],
        justify="start",
    )
    return  # noqa


@app.cell(hide_code=True)
def _():
    import pyvista as pv

    plotter = pv.Plotter()
    plotter.set_background("#20253b")
    plotter.add_axes()

    camera_views = {
        "3D": [
            (41, -7, 3),
            (0, 0, 0),
            (0, 0, 1),
        ],
        "Top": [
            (0, 0, 45),
            (0, 0, 0),
            (0, 1, 0),
        ],
        "Side X": [
            (45, 0, 0),
            (0, 0, 0),
            (0, 0, 1),
        ],
        "Side Y": [
            (0, -45, 0),
            (0, 0, 0),
            (0, 0, 1),
        ],
        "Cubic [001]": [
            (0, -45 * (2 / 3) ** 0.5, 45 / 3**0.5),
            (0, 0, 0),
            (1 / 2**0.5, 1 / 6**0.5, 1 / 3**0.5),
        ],
    }

    plotter.camera_position = camera_views["3D"]

    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = 16.0

    def set_mesh(name, mesh, **kwargs):
        actor = plotter.actors.get(name)

        if mesh is None:
            if actor is not None:
                actor.visibility = False
            return

        if actor is None:
            plotter.add_mesh(
                mesh,
                name=name,
                reset_camera=False,
                render=False,
                **kwargs,
            )
        else:
            assert isinstance(actor, pv.Actor)
            actor.mapper.dataset = mesh
            actor.mapper.Update()
            actor.visibility = True

    scene = plotter.trame.show(mode="client")

    camera_state = {"initialized": False}

    def sync_camera(*args, **kwargs):
        if not camera_state["initialized"]:
            scene.viewer.push_camera()
            camera_state["initialized"] = True

    for view in scene.viewer.views:
        view.on_ready = sync_camera

    scene.viewer.layout.flush_content()

    def set_camera(name):
        plotter.camera_position = camera_views[name]
        plotter.enable_parallel_projection()
        plotter.camera.parallel_scale = 16.0
        scene.viewer.push_camera()

    scene  # noqa
    return plotter, pv, scene, set_mesh, set_camera


@app.cell(hide_code=True)
def _(
    cube_slider,
    layer_slider,
    show_cell,
    strain_slider,
    displacement_slider,
    plotter,
    pv,
    scene,
    set_mesh,
):
    import numpy as np

    t_strain = strain_slider.value / 100.0
    t_displacement = displacement_slider.value / 100.0

    a_sb = 4.50661
    alpha_sb_deg = 57.0 + 6.5 / 60.0

    alpha_deg = 60.0 + t_strain * (alpha_sb_deg - 60.0)
    u = 0.25 + t_displacement * (0.233 - 0.25)

    alpha = np.deg2rad(alpha_deg)


    def volume_factor(angle):
        c = np.cos(angle)
        return (1 - c) * np.sqrt(1 + 2 * c)


    volume_sb = a_sb**3 * volume_factor(
        np.deg2rad(alpha_sb_deg),
    )

    a = (volume_sb / volume_factor(alpha)) ** (1 / 3)

    a1 = a * np.array([1.0, 0.0, 0.0])

    a2 = a * np.array([np.cos(alpha), np.sin(alpha), 0.0])

    x3 = np.cos(alpha)
    y3 = (np.cos(alpha) - np.cos(alpha) ** 2) / np.sin(alpha)
    z3 = np.sqrt(1.0 - x3**2 - y3**2)

    a3 = a * np.array([x3, y3, z3])

    lattice = np.array([a1, a2, a3])

    fractional_positions = np.array(
        [
            [u, u, u],
            [1.0 - u, 1.0 - u, 1.0 - u],
        ]
    )

    atom_positions = fractional_positions @ lattice

    bits = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]

    vertices = np.array([i * a1 + j * a2 + k * a3 for i, j, k in bits])

    lines = []

    for i in range(len(bits)):
        for j in range(i + 1, len(bits)):
            differences = sum(x != y for x, y in zip(bits[i], bits[j]))

            if differences == 1:
                lines.extend([2, i, j])

    ez = (a1 + a2 + a3) / np.linalg.norm(a1 + a2 + a3)
    ex = (a2 - a1) / np.linalg.norm(a2 - a1)
    ey = np.cross(ez, ex)

    basis = np.column_stack([ex, ey, ez])

    candidate_positions = np.array(
        [
            position + i * a1 + j * a2 + k * a3
            for i in range(-6, 7)
            for j in range(-6, 7)
            for k in range(-6, 7)
            for position in atom_positions
        ]
    )

    center = atom_positions.mean(axis=0)

    candidate_positions = (candidate_positions - center) @ basis

    sample_width = cube_slider.value
    layer_period = np.dot(a1, ez)

    reference_scale = (
        a_sb * np.sin(np.deg2rad(alpha_sb_deg) / 2)
        / (a * np.sin(alpha / 2))
    )

    mask_xy = np.all(
        np.abs(candidate_positions[:, :2] * reference_scale)
        <= sample_width / 2 + 1e-8,
        axis=1,
    )

    layer_count = int(layer_slider.value)
    first_layer = -(layer_count // 2)

    layer_index = np.rint(candidate_positions[:, 2] / layer_period).astype(int)

    mask_z = (layer_index >= first_layer) * (layer_index < first_layer + layer_count)

    crystal_positions = candidate_positions[mask_xy & mask_z]

    if show_cell.value:
        cell = pv.PolyData((vertices - center) @ basis)
        cell.lines = np.array(lines)

        set_mesh(
            "cell",
            cell,
            color="#8abbd8",
            line_width=3,
        )
    else:
        set_mesh("cell", None)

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

    set_mesh(
        "atoms",
        atoms,
        color="#d5d9df",
        smooth_shading=True,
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

    long_bonds = (distances > d_short + 1e-6) & (distances <= d_long + 1e-6)

    for name, mask, radius in [
        ("short_bonds", short_bonds, 0.12),
        ("long_bonds", long_bonds, 0.12 * max(0.0, 1 - t_displacement)),
    ]:
        if radius <= 0 or not np.any(mask):
            set_mesh(name, None)
            continue

        connectivity = np.column_stack(
            [
                np.full(np.count_nonzero(mask), 2),
                pair_i[mask],
                pair_j[mask],
            ]
        ).ravel()

        bonds = pv.PolyData(
            crystal_positions,
            lines=connectivity,
        ).tube(
            radius=radius,
            n_sides=12,
            capping=False,
        )

        set_mesh(
            name,
            bonds,
            color="#a8b8c8",
            smooth_shading=True,
        )

    scene.viewer.update()
    return  # noqa


if __name__ == "__main__":
    app.run()
