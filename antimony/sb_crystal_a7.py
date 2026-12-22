import marimo

__generated_with = "0.23.13"
app = marimo.App(width="medium")


@app.cell
def _():
    import numpy as np
    import pyvista as pv

    a = 4.50661
    alpha_deg = 57.0 + 6.5 / 60.0
    u = 0.233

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

    cell = pv.PolyData(vertices)
    cell.lines = np.array(lines)

    plotter = pv.Plotter()
    plotter.set_background("#20252b")

    plotter.add_mesh(
        cell,
        color="#8abbd8",
        line_width=3,
    )

    ez = (a1 + a2 + a3) / np.linalg.norm(a1 + a2 + a3)
    ex = (a2 - a1) / np.linalg.norm(a2 - a1)
    ey = np.cross(ez, ex)

    basis = np.column_stack([ex, ey, ez])

    candidate_positions = np.array([
        position + i * a1 + j * a2 + k * a3
        for i in range(-4, 5)
        for j in range(-4, 5)
        for k in range(-4, 5)
        for position in atom_positions
    ])

    center = atom_positions.mean(axis=0)

    cell.points = (vertices - center) @ basis

    candidate_positions = (candidate_positions - center) @ basis

    cube_size = 14.0

    mask = np.all(
        np.abs(candidate_positions) <= cube_size / 2,
        axis=1,
    )

    crystal_positions = candidate_positions[mask]

    z = crystal_positions[:, 2]

    mask = (
        ~np.isclose(z, z.min())
        & ~np.isclose(z, z.max())
    )

    crystal_positions = crystal_positions[mask]

    reference_atom = atom_positions[0]

    distances = np.linalg.norm(
        crystal_positions - reference_atom,
        axis=1,
    )

    print(np.sort(distances)[:10])

    for position in crystal_positions:
        atom = pv.Sphere(
            radius=0.85,
            center=position,
            theta_resolution=48,
            phi_resolution=48,
        )

        plotter.add_mesh(
            atom,
            color="#d5d9df",
            smooth_shading=True,
        )
    for i, p1 in enumerate(crystal_positions):
        for p2 in crystal_positions[i + 1:]:
            distance = np.linalg.norm(p2 - p1)

            if distance < 3.1:
                bond = pv.Line(p1, p2).tube(radius=0.12)

                plotter.add_mesh(
                    bond,
                    color="#a8b8c8",
                    smooth_shading=True,
                )

    plotter.add_axes()
    plotter.camera_position = "iso"

    plotter.trame.show(mode="html")
    return


if __name__ == "__main__":
    app.run()
