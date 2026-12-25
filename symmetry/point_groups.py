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
def _(mo):
    mo.md(r"""
    # Точечные группы симметрии

    ## $C_1$

    - Операции: $E$.
    - Порядок группы: $1$.
    """)
    return # noqa


@app.cell(hide_code=True)
def _(np):
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 3.0],
        ]
    )

    vertices -= vertices.mean(axis=0)

    vertex_names = ["A", "B", "C", "D"]
    vertex_colors = [
        "#d5d9df",
        "#ef6461",
        "#72c98b",
        "#68a9e8",
    ]
    return vertex_colors, vertex_names, vertices


@app.cell(hide_code=True)
def _(np, pv, vertex_colors, vertices):
    plotter = pv.Plotter()
    plotter.set_background("#20253b")
    plotter.add_axes()

    _lines = np.array(
        [
            2, 0, 1,
            2, 0, 2,
            2, 0, 3,
            2, 1, 2,
            2, 1, 3,
            2, 2, 3,
        ]
    )

    _edges = pv.PolyData(
        vertices,
        lines=_lines,
    ).tube(radius=0.025)

    plotter.add_mesh(
        _edges,
        color="a8b8c8",
        smooth_shading=True,
    )

    for _point, _color in zip(vertices, vertex_colors):
        plotter.add_mesh(
            pv.Sphere(radius=0.1, center=_point),
            color=_color,
            smooth_shading=True,
        )

    plotter.camera_position = [
        (6, -7, 5),
        (0, 0, 0),
        (0, 0, 1),
    ]

    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = 2.8

    scene = plotter.trame.show(mode="client")

    _camera_state = {"initialized": False}

    def _sync_camera(*args, **kwargs):
        if not _camera_state["initialized"]:
            scene.viewer.push_camera()
            _camera_state["initialized"] = True

    for _view in scene.viewer.views:
        _view.on_ready = _sync_camera

    scene.viewer.layout.flush_content()

    scene # noqa
    return # noqa


@app.cell(hide_code=True)
def _(mo, vertex_names):
    vertex_select = mo.ui.dropdown(
        options=vertex_names,
        value="A",
        label="Вершина",
    )

    vertex_select # noqa
    return (vertex_select,)


@app.cell(hide_code=True)
def _(mo, np):
    identity = np.eye(3)

    mo.md(
        r"""
        ### Матричное представление

        $$E=
        \begin{pmatrix}
        1&0&0\\
        0&1&0\\
        0&0&1
        \end{pmatrix}.$$

        $$\mathbf r'=E\mathbf r=\mathbf r.$$
        """
    )
    return (identity,)


@app.cell(hide_code=True)
def _(identity, mo, np, vertex_names, vertex_select, vertices):
    _index = vertex_names.index(vertex_select.value)
    _point = vertices[_index]
    _transformed = identity @ _point
    _unchanged = np.array_equal(_point, _transformed)

    mo.md(
        f"""
        | | Координаты |
        | --- | --- |
        | Исходная точка | `{_point}` |
        | Преобразованная точка | `{_transformed}` |
        | Совпадение | `{_unchanged}` |
        """
    )
    return # noqa


if __name__ == "__main__":
    app.run()
