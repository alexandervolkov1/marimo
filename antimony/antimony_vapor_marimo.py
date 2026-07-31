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
    # Физические константы
    R = 8.314462618          # Дж/(моль·К)
    MMHG_TO_PA = 133.322368  # 1 мм рт. ст. в Па

    # Молярная масса пара Sb4
    M_SB = 121.760e-3        # кг/моль
    M_SB4 = 4.0 * M_SB       # кг/моль

    # Температура плавления сурьмы
    T_MELTING_C = 630.6

    # Заявленные диапазоны применимости исходных уравнений
    SOLID_VALID_MIN_C = 420.0
    SOLID_VALID_MAX_C = 550.0
    LIQUID_VALID_MIN_C = 785.0
    LIQUID_VALID_MAX_C = 1100.0

    # SVG-файлы сохраняются в текущую рабочую папку
    OUTPUT_DIR = Path.cwd()
    PRESSURE_SVG = OUTPUT_DIR / "sb_vapor_pressure.svg"
    FLUX_SVG = OUTPUT_DIR / "sb_evaporation_flux.svg"

    # Оставляем текст в SVG как текст, а не переводим его в контуры
    plt.rcParams["svg.fonttype"] = "none"

    def vapor_pressure_solid_sb(t_celsius):
        """Давление пара над твёрдой Sb, мм рт. ст."""
        t_kelvin = np.asarray(t_celsius, dtype=float) + 273.15
        return 10.0 ** (10.571 - 10300.0 / t_kelvin)

    def vapor_pressure_liquid_sb(t_celsius):
        """Давление пара над жидкой Sb, мм рт. ст."""
        t_celsius = np.asarray(t_celsius, dtype=float)
        return 10.0 ** (
            5.13551
            - 4475.449 / (t_celsius + 120.798)
        )

    def hertz_knudsen_flux_sb4(pressure_mmhg, t_celsius):
        """
        Поток по Герцу-Кнудсену, г/(см²·ч).

        Принято:
        - весь пар состоит из Sb4;
        - коэффициент испарения alpha = 1;
        - обратное парциальное давление Sb равно нулю.
        """
        pressure_pa = np.asarray(pressure_mmhg, dtype=float) * MMHG_TO_PA
        t_kelvin = np.asarray(t_celsius, dtype=float) + 273.15

        flux_kg_m2_s = pressure_pa * np.sqrt(
            M_SB4 / (2.0 * np.pi * R * t_kelvin)
        )

        # 1 кг/(м²·с) = 360 г/(см²·ч)
        return flux_kg_m2_s * 360.0

    return (
        FLUX_SVG,
        LIQUID_VALID_MAX_C,
        LIQUID_VALID_MIN_C,
        PRESSURE_SVG,
        SOLID_VALID_MAX_C,
        SOLID_VALID_MIN_C,
        T_MELTING_C,
        hertz_knudsen_flux_sb4,
        vapor_pressure_liquid_sb,
        vapor_pressure_solid_sb,
    )


@app.cell
def _(
    T_MELTING_C,
    hertz_knudsen_flux_sb4,
    np,
    vapor_pressure_liquid_sb,
    vapor_pressure_solid_sb,
):
    t_solid = np.linspace(350.0, T_MELTING_C, 500)
    t_liquid = np.linspace(T_MELTING_C, 1100.0, 700)

    p_solid = vapor_pressure_solid_sb(t_solid)
    p_liquid = vapor_pressure_liquid_sb(t_liquid)

    j_solid = hertz_knudsen_flux_sb4(p_solid, t_solid)
    j_liquid = hertz_knudsen_flux_sb4(p_liquid, t_liquid)
    return j_liquid, j_solid, p_liquid, p_solid, t_liquid, t_solid


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Давление пара и интенсивность испарения сурьмы

    Использованы зависимости:

    \[
    P_{\mathrm{тв}}(t)=
    10^{\,10.571-\frac{10300}{t+273.15}}
    \quad \text{мм рт. ст.},
    \]

    \[
    P_{\mathrm{ж}}(t)=
    10^{\,5.13551-\frac{4475.449}{t+120.798}}
    \quad \text{мм рт. ст.}
    \]

    и уравнение Герца–Кнудсена:

    \[
    j=P_{\mathrm{нас}}
    \sqrt{\frac{M_{\mathrm{Sb_4}}}{2\pi RT}},
    \]

    при \(\alpha=1\) и нулевом обратном парциальном давлении.
    """)
    return


@app.cell
def _(
    LIQUID_VALID_MAX_C,
    LIQUID_VALID_MIN_C,
    PRESSURE_SVG,
    SOLID_VALID_MAX_C,
    SOLID_VALID_MIN_C,
    T_MELTING_C,
    p_liquid,
    p_solid,
    plt,
    t_liquid,
    t_solid,
    vapor_pressure_liquid_sb,
    vapor_pressure_solid_sb,
):
    fig_pressure, ax_pressure = plt.subplots(figsize=(11, 7))

    ax_pressure.plot(
        t_solid,
        p_solid,
        linewidth=2.5,
        label="Твёрдая Sb",
    )
    ax_pressure.plot(
        t_liquid,
        p_liquid,
        linewidth=2.5,
        label="Жидкая Sb",
    )

    ax_pressure.axvline(
        T_MELTING_C,
        linestyle=":",
        linewidth=2,
        label=f"Плавление Sb: {T_MELTING_C:.1f} °C",
    )

    ax_pressure.axvspan(
        SOLID_VALID_MIN_C,
        SOLID_VALID_MAX_C,
        alpha=0.08,
        label="Диапазон уравнения для твёрдой Sb",
    )
    ax_pressure.axvspan(
        LIQUID_VALID_MIN_C,
        LIQUID_VALID_MAX_C,
        alpha=0.08,
        label="Диапазон уравнения для жидкой Sb",
    )

    for _temperature in [450.0, 550.0, 700.0]:
        if _temperature < T_MELTING_C:
            _pressure = vapor_pressure_solid_sb(_temperature)
        else:
            _pressure = vapor_pressure_liquid_sb(_temperature)

        ax_pressure.scatter(_temperature, _pressure, zorder=5)
        ax_pressure.annotate(
            f"{_temperature:.0f} °C\n{_pressure:.3g} мм рт. ст.",
            xy=(_temperature, _pressure),
            xytext=(7, 7),
            textcoords="offset points",
            fontsize=9,
        )

    ax_pressure.set_yscale("log")
    ax_pressure.set_xlim(350, 1100)
    ax_pressure.set_xlabel("Температура, °C")
    ax_pressure.set_ylabel("Давление насыщенного пара Sb, мм рт. ст.")
    ax_pressure.set_title(
        "Давление насыщенного пара сурьмы\n"
        "над твёрдой и жидкой фазами"
    )
    ax_pressure.grid(True, which="both", linestyle=":", linewidth=0.7)
    ax_pressure.legend(fontsize=9)

    fig_pressure.tight_layout()
    fig_pressure.savefig(PRESSURE_SVG, format="svg", bbox_inches="tight")
    return (fig_pressure,)


@app.cell
def _(
    FLUX_SVG,
    LIQUID_VALID_MAX_C,
    LIQUID_VALID_MIN_C,
    SOLID_VALID_MAX_C,
    SOLID_VALID_MIN_C,
    T_MELTING_C,
    hertz_knudsen_flux_sb4,
    j_liquid,
    j_solid,
    plt,
    t_liquid,
    t_solid,
    vapor_pressure_liquid_sb,
    vapor_pressure_solid_sb,
):
    fig_flux, ax_flux = plt.subplots(figsize=(11, 7))

    ax_flux.plot(
        t_solid,
        j_solid,
        linewidth=2.5,
        label=r"Твёрдая Sb, пар $Sb_4$",
    )
    ax_flux.plot(
        t_liquid,
        j_liquid,
        linewidth=2.5,
        label=r"Жидкая Sb, пар $Sb_4$",
    )

    ax_flux.axvline(
        T_MELTING_C,
        linestyle=":",
        linewidth=2,
        label=f"Плавление Sb: {T_MELTING_C:.1f} °C",
    )

    ax_flux.axvspan(
        SOLID_VALID_MIN_C,
        SOLID_VALID_MAX_C,
        alpha=0.08,
        label="Диапазон уравнения для твёрдой Sb",
    )
    ax_flux.axvspan(
        LIQUID_VALID_MIN_C,
        LIQUID_VALID_MAX_C,
        alpha=0.08,
        label="Диапазон уравнения для жидкой Sb",
    )

    for _temperature in [450.0, 550.0, 700.0]:
        if _temperature < T_MELTING_C:
            _pressure = vapor_pressure_solid_sb(_temperature)
        else:
            _pressure = vapor_pressure_liquid_sb(_temperature)

        _flux = hertz_knudsen_flux_sb4(_pressure, _temperature)

        ax_flux.scatter(_temperature, _flux, zorder=5)
        ax_flux.annotate(
            f"{_temperature:.0f} °C\n{_flux:.3g} г/(см²·ч)",
            xy=(_temperature, _flux),
            xytext=(7, 7),
            textcoords="offset points",
            fontsize=9,
        )

    ax_flux.set_yscale("log")
    ax_flux.set_xlim(350, 1100)
    ax_flux.set_xlabel("Температура, °C")
    ax_flux.set_ylabel(r"Интенсивность испарения, г/(см$^2\cdot$ч)")
    ax_flux.set_title(
        "Теоретическая интенсивность испарения сурьмы\n"
        r"по уравнению Герца–Кнудсена, $\alpha=1$, пар $Sb_4$"
    )
    ax_flux.grid(True, which="both", linestyle=":", linewidth=0.7)
    ax_flux.legend(fontsize=9)

    fig_flux.tight_layout()
    fig_flux.savefig(FLUX_SVG, format="svg", bbox_inches="tight")
    return (fig_flux,)


@app.cell(hide_code=True)
def _(FLUX_SVG, PRESSURE_SVG, fig_flux, fig_pressure, mo):
    mo.vstack(
        [
            mo.md(
                f"""
                SVG-файлы сохранены:

                - `{PRESSURE_SVG}`
                - `{FLUX_SVG}`
                """
            ),
            mo.as_html(fig_pressure),
            mo.as_html(fig_flux),
        ],
        gap=2,
    )
    return


if __name__ == "__main__":
    app.run()
