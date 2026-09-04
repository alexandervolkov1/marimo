# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.19.7",
#     "matplotlib>=3.10",
#     "numpy>=2.2",
# ]
# ///

import marimo

__generated_with = "0.23.13"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from pathlib import Path

    return Path, mo, np, plt


@app.cell
def _(Path, np, plt):
    T_MELTING_C = 630.6
    OUTPUT_DIR = Path(__file__).resolve().parent
    PRESSURE_SVG = OUTPUT_DIR / "sb_vapor_pressure_minimal.svg"

    plt.rcParams["svg.fonttype"] = "none"

    def vapor_pressure_solid_sb(t_celsius):
        t_kelvin = np.asarray(t_celsius, dtype=float) + 273.15
        return 10.0 ** (10.571 - 10300.0 / t_kelvin)

    def vapor_pressure_liquid_sb(t_celsius):
        t_celsius = np.asarray(t_celsius, dtype=float)
        return 10.0 ** (
            5.13551
            - 4475.449 / (t_celsius + 120.798)
        )

    return (
        PRESSURE_SVG,
        T_MELTING_C,
        vapor_pressure_liquid_sb,
        vapor_pressure_solid_sb,
    )


@app.cell
def _(T_MELTING_C, np, vapor_pressure_liquid_sb, vapor_pressure_solid_sb):
    t_solid = np.linspace(350.0, T_MELTING_C, 500)
    t_liquid = np.linspace(T_MELTING_C, 1100.0, 700)

    p_solid = vapor_pressure_solid_sb(t_solid)
    p_liquid = vapor_pressure_liquid_sb(t_liquid)
    return p_liquid, p_solid, t_liquid, t_solid


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    \[
    P_{\mathrm{solid}}(t)=
    10^{\,10.571-\frac{10300}{t+273.15}}
    \quad \text{мм рт. ст.}
    \]

    \[
    P_{\mathrm{liquid}}(t)=
    10^{\,5.13551-\frac{4475.449}{t+120.798}}
    \quad \text{мм рт. ст.}
    \]
    """)
    return


@app.cell
def _(PRESSURE_SVG, p_liquid, p_solid, plt, t_liquid, t_solid):
    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    ax.plot(t_solid, p_solid, color="black", linewidth=1.4)
    ax.plot(t_liquid, p_liquid, color="black", linewidth=1.4)

    ax.set_yscale("log")
    ax.set_xlim(350, 1100)

    ax.set_xlabel("Temperature, °C")
    ax.set_ylabel("Vapor pressure, mmHg")

    ax.minorticks_on()
    ax.grid(True, which="major", axis="both", linestyle=":", linewidth=0.6)
    ax.grid(True, which="minor", axis="both", linestyle=":", linewidth=0.4)

    x_solid = 500.0
    y_solid = 10.0 ** (10.571 - 10300.0 / (x_solid + 273.15))
    ax.text(x_solid - 35, y_solid * 1.25, "solid", fontsize=10)

    x_liquid = 820.0
    y_liquid = 10.0 ** (5.13551 - 4475.449 / (x_liquid + 120.798))
    ax.text(x_liquid + 10, y_liquid * 0.6, "liquid", fontsize=10)

    fig.tight_layout()
    fig.savefig(PRESSURE_SVG, format="svg", bbox_inches="tight")
    return (fig,)


@app.cell(hide_code=True)
def _(fig, mo):
    mo.vstack(
        [
            mo.md(f"SVG сохранён: `sb_vapor_pressure_minimal.svg`"),
            mo.as_html(fig),
        ],
        gap=2,
    )
    return


if __name__ == "__main__":
    app.run()
