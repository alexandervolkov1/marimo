import marimo

__generated_with = "0.23.13"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import numpy as np
    import pyvista as pv

    return mo, np, pv


@app.cell(hide_code=True)
def _(mo, np, pv):
    def set_mesh(plotter, name, mesh, **kwargs):
        actor = plotter.actors.get(name)
        if actor is None:
            plotter.add_mesh(
                mesh, name=name, reset_camera=False, render=False, **kwargs
            )
        else:
            actor.mapper.dataset = mesh
            actor.mapper.Update()

            if "color" in kwargs:
                actor.prop.color = kwargs["color"]

    def draw_object(plotter, vertices, selected):
        lines = np.array(
            [
                [2, i, j]
                for i in range(len(vertices))
                for j in range(i + 1, len(vertices))
            ]
        ).ravel()
        edges = pv.PolyData(vertices, lines=lines).tube(radius=0.025)
        set_mesh(plotter, "edges", edges, color="#a8b8c8", smooth_shading=True)
        for index, point in enumerate(vertices):
            set_mesh(
                plotter,
                f"vertex_{index}",
                pv.Sphere(radius=0.1, center=point),
                color="#ef6461" if index == selected else "#d5d9df",
                smooth_shading=True,
            )

    def configure_camera(plotter):
        plotter.camera_position = [(6, -7, 5), (0, 0, 0), (0, 0, 1)]
        plotter.enable_parallel_projection()
        plotter.camera.parallel_scale = 2.8

    def show_scene(plotter):
        scene = plotter.trame.show(mode="client")
        initialized = False

        def sync_camera(*args, **kwargs):
            nonlocal initialized
            if not initialized:
                scene.viewer.push_camera()
                initialized = True

        for view in scene.viewer.views:
            view.on_ready = sync_camera
        scene.viewer.layout.flush_content()
        return scene

    def create_scene(vertices):
        plotter = pv.Plotter(window_size=(600, 350))
        plotter.set_background("#20253b")
        plotter.add_axes()
        draw_object(plotter, vertices, 0)
        configure_camera(plotter)
        return plotter, show_scene(plotter)

    def update_scene(plotter, scene, vertices, matrix, selected):
        draw_object(plotter, vertices @ matrix.T, selected)
        scene.viewer.update()

    def matrix_latex(matrix):
        rows = [" & ".join(f"{value:g}" for value in row) for row in matrix]
        return r"\begin{pmatrix}" + r" \\ ".join(rows) + r"\end{pmatrix}"

    def computed_table(headers, rows):
        return mo.md(
            "\n".join(
                [
                    "| " + " | ".join(headers) + " |",
                    "| " + " | ".join("---" for _ in headers) + " |",
                    *["| " + " | ".join(map(str, row)) + " |" for row in rows],
                ]
            )
        )

    def operation_controls(operations, names):
        operation = mo.ui.dropdown(
            options=list(operations), value="E", label="Operation"
        )
        vertex = mo.ui.dropdown(options=names, value=names[0], label="Vertex")
        return operation, vertex

    def operation_details(vertices, names, matrix, operation, selected):
        point = vertices[selected]
        transformed = matrix @ point
        target = np.argmin(np.linalg.norm(vertices - transformed, axis=1))

        def coordinates(vector):
            return "(" + ", ".join(f"{value:g}" for value in vector) + ")"

        return mo.vstack(
            [
                mo.md(
                    rf"$$D({operation})={matrix_latex(matrix)},\qquad"
                    rf"\chi({operation})=\mathrm{{tr}}\,D({operation})={np.trace(matrix):g}.$$"
                ),
                computed_table(
                    ["Vertex", "Coordinates"],
                    [
                        [names[selected], coordinates(point)],
                        [names[target], coordinates(transformed)],
                    ],
                ),
            ]
        )

    def character_table(operations, irreducibles):
        return computed_table(
            ["Representation", *operations],
            [
                *irreducibles,
                [
                    "Cartesian (3D)",
                    *[f"{np.trace(matrix):g}" for matrix in operations.values()],
                ],
            ],
        )

    return (
        character_table,
        create_scene,
        operation_controls,
        operation_details,
        update_scene,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Point groups

    A point group consists of orthogonal transformations that preserve an object
    and fix a common point. The Cartesian representation acts as
    $\mathbf r'=D(g)\mathbf r$, with character $\chi(g)=\mathrm{tr}\,D(g)$.

    ## $C_1$

    Order: $1$. Operations: $E$.

    A tetrahedron with six distinct edge lengths.
    """)
    return  # noqa: PLR1711


@app.cell(hide_code=True)
def _(np):
    c1_vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]
    )
    c1_vertices -= c1_vertices.mean(axis=0)
    vertex_names = ["A", "B", "C", "D"]
    c1_operations = {"E": np.eye(3)}
    c2_operations = {"E": np.eye(3), "C_2": np.diag([-1.0, -1.0, 1.0])}
    c2_vertices = np.array(
        [[1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [0.6, 1.0, -1.0], [-0.6, -1.0, -1.0]]
    )
    return c1_vertices, c2_vertices, vertex_names, c1_operations, c2_operations


@app.cell(hide_code=True)
def _(create_scene, c1_vertices):
    c1_plotter, c1_scene = create_scene(c1_vertices)
    c1_scene  # noqa: B018
    return c1_plotter, c1_scene


@app.cell(hide_code=True)
def _(mo, operation_controls, c1_operations, vertex_names):
    c1_operation, c1_vertex = operation_controls(c1_operations, vertex_names)
    mo.hstack([c1_operation, c1_vertex], justify="start")
    return c1_operation, c1_vertex


@app.cell(hide_code=True)
def _(
    c1_operations,
    c1_operation,
    c1_vertex,
    vertex_names,
    c1_vertices,
    c1_plotter,
    c1_scene,
    update_scene,
    operation_details,
):
    _matrix = c1_operations[c1_operation.value]
    _selected = vertex_names.index(c1_vertex.value)
    update_scene(c1_plotter, c1_scene, c1_vertices, _matrix, _selected)
    operation_details(c1_vertices, vertex_names, _matrix, c1_operation.value, _selected)
    return  # noqa: PLR1711


@app.cell(hide_code=True)
def _(character_table, c1_operations):
    character_table(c1_operations, [["A", 1]])
    return  # noqa: PLR1711


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## $C_2$

    Order: $2$. Operations: $E$, $C_2$ (rotation by $180^\circ$ about $z$).

    A tetrahedron with two vertex pairs exchanged by the rotation.
    """)
    return  # noqa: PLR1711


@app.cell(hide_code=True)
def _(create_scene, c2_vertices):
    c2_plotter, c2_scene = create_scene(c2_vertices)
    c2_scene  # noqa: B018
    return c2_plotter, c2_scene


@app.cell(hide_code=True)
def _(mo, operation_controls, c2_operations, vertex_names):
    c2_operation, c2_vertex = operation_controls(c2_operations, vertex_names)
    mo.hstack([c2_operation, c2_vertex], justify="start")
    return c2_operation, c2_vertex


@app.cell(hide_code=True)
def _(
    c2_operations,
    c2_operation,
    c2_vertex,
    vertex_names,
    c2_vertices,
    c2_plotter,
    c2_scene,
    update_scene,
    operation_details,
):
    _matrix = c2_operations[c2_operation.value]
    _selected = vertex_names.index(c2_vertex.value)
    update_scene(c2_plotter, c2_scene, c2_vertices, _matrix, _selected)
    operation_details(c2_vertices, vertex_names, _matrix, c2_operation.value, _selected)
    return  # noqa: PLR1711


@app.cell(hide_code=True)
def _(character_table, c2_operations):
    character_table(c2_operations, [["A", 1, 1], ["B", 1, -1]])
    return  # noqa: PLR1711


if __name__ == "__main__":
    app.run()
