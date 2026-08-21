import marimo

__generated_with = "0.23.13"
app = marimo.App(width="medium")


@app.cell
def _():
    return


@app.cell
def _():
    import numpy as np
    import matplotlib.pyplot as plt

    return np, plt


@app.cell
def _(np):
    # Constants
    R = 8.314462618       # J/(mol K)
    R_cal = 1.987204258   # cal/(mol K)
    ATM = 101325.0        # Pa
    MMHG = 133.322368     # Pa / mmHg

    # Antimony melting data
    Tm_Sb = 903.78        # K
    dHfus_Sb = 19_700.0   # J/mol

    # Redlich-Kister parameters for liquid In-Sb
    # J/mol
    def L_params(T):
        L0 = -25631.2 + 102.9324 * T - 13.45816 * T * np.log(T)
        L1 = -2115.4 - 1.31907 * T
        L2 = 2908.9

        return L0, L1, L2

    return ATM, L_params, MMHG, R, R_cal, Tm_Sb, dHfus_Sb


@app.cell
def _(L_params, R, np):
    def activities(T, x_sb):
        """
        Activities of Sb and In in liquid In-Sb.
        """

        L0, L1, L2 = L_params(T)

        ln_gamma_sb = (
            (1 - x_sb) ** 2
            * (
                L0
                + L1 * (1 - 4 * x_sb)
                + L2 * (1 - 2 * x_sb) * (1 - 6 * x_sb)
            )
            / (R * T)
        )

        ln_gamma_in = (
            x_sb**2
            * (
                L0
                + L1 * (3 - 4 * x_sb)
                + L2 * (1 - 2 * x_sb) * (5 - 6 * x_sb)
            )
            / (R * T)
        )

        gamma_sb = np.exp(ln_gamma_sb)
        gamma_in = np.exp(ln_gamma_in)

        a_sb = x_sb * gamma_sb
        a_in = (1 - x_sb) * gamma_in

        return a_sb, a_in

    return (activities,)


@app.cell
def _(ATM, R_cal):
    def standard_vapor_pressures(T):
        """
        Standard vapor pressures over pure liquid components.

        Returns:
            p_in, p_sb2, p_sb4
        in Pa.
        """

        # In(l) -> In(g)
        log10_p_in_atm = 5.374 - 12276.0 / T
        p_in = ATM * 10**log10_p_in_atm

        # Sb(l) -> 1/2 Sb2(g)
        # ΔG°, cal/mol Sb
        dG_sb2 = 20750.0 - 11.20 * T

        # Sb(l) -> 1/4 Sb4(g)
        # ΔG°, cal/mol Sb
        dG_sb4 = 5900.0 - 2.35 * T

        # Equivalent reactions:
        # 2 Sb(l) -> Sb2(g)
        # 4 Sb(l) -> Sb4(g)

        log10_p_sb2_atm = (
            -2 * dG_sb2 / (2.303 * R_cal * T)
        )

        log10_p_sb4_atm = (
            -4 * dG_sb4 / (2.303 * R_cal * T)
        )

        p_sb2 = ATM * 10**log10_p_sb2_atm
        p_sb4 = ATM * 10**log10_p_sb4_atm

        return p_in, p_sb2, p_sb4

    return (standard_vapor_pressures,)


@app.cell
def _(R, Tm_Sb, dHfus_Sb, np, standard_vapor_pressures):
    def pure_sb_vapor_pressure(T):
        """
        Total equilibrium vapor pressure of pure Sb.

        Above Tm: liquid Sb.
        Below Tm: correction for solid Sb.

        Returns pressure in Pa.
        """

        _, p_sb2_liq, p_sb4_liq = standard_vapor_pressures(T)

        if T >= Tm_Sb:
            return p_sb2_liq + p_sb4_liq

        # Activity of solid Sb relative to
        # hypothetical supercooled liquid Sb.
        a_solid = np.exp(
            -(dHfus_Sb / R) * (1 / T - 1 / Tm_Sb)
        )

        p_sb2 = a_solid**2 * p_sb2_liq
        p_sb4 = a_solid**4 * p_sb4_liq

        return p_sb2 + p_sb4

    return (pure_sb_vapor_pressure,)


@app.cell
def _(MMHG, activities, standard_vapor_pressures):
    def vapor_state(T, x_sb):
        """
        Equilibrium vapor over liquid In-Sb.

        Gas species:
            In
            Sb2
            Sb4

        Returns:
            total pressure, mmHg
            atomic Sb, %
            atomic In, %
        """

        a_sb, a_in = activities(T, x_sb)

        p_in_0, p_sb2_0, p_sb4_0 = standard_vapor_pressures(T)

        # Partial pressures, Pa
        p_in = a_in * p_in_0
        p_sb2 = a_sb**2 * p_sb2_0
        p_sb4 = a_sb**4 * p_sb4_0

        # Total molecular vapor pressure
        p_total_pa = p_in + p_sb2 + p_sb4

        p_total_mmhg = p_total_pa / MMHG

        # Atomic composition of equilibrium vapor
        n_in = p_in
        n_sb = 2 * p_sb2 + 4 * p_sb4

        n_total = n_in + n_sb

        in_percent = 100 * n_in / n_total
        sb_percent = 100 * n_sb / n_total

        return p_total_mmhg, sb_percent, in_percent

    return (vapor_state,)


@app.cell
def _(MMHG, np, plt, pure_sb_vapor_pressure, vapor_state):
    def _():
        # Vapor pressure plot

        x_sb = np.linspace(0.01, 0.50, 400)

        temperatures_C = [
            550,
            650,
            700,
            750,
            800,
            850,
            900,
            950,
            1000
        ]

        fig_pressure, ax = plt.subplots(figsize=(12, 6))

        for temp_C in temperatures_C:
            T = temp_C + 273.15

            p_total = np.array(
                [
                    vapor_state(T, x)[0]
                    for x in x_sb
                ]
            )

            # In-Sb melt
            line, = ax.plot(
                x_sb,
                p_total,
                label=f"In-Sb, {temp_C} °C",
            )

            # Pure antimony at the same temperature
            p_pure_sb = (
                pure_sb_vapor_pressure(T) / MMHG
            )

            ax.axhline(
                p_pure_sb,
                linestyle="--",
                color=line.get_color(),
                label=f"Sb, {temp_C} °C",
            )

        ax.set_yscale("log")

        ax.set_xlabel("x(Sb)")
        ax.set_ylabel("P, mmHg")

        ax.set_title(
            "Общее равновесное давление пара"
        )

        ax.grid(
            True,
            which="both",
            alpha=0.3,
        )

        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
        )

        fig_pressure.tight_layout()
    
        fig_pressure.savefig(
            "vapor_pressure.svg",
            format="svg",
            bbox_inches="tight",
        )
    
        return fig_pressure


    _()
    return


@app.cell
def _(np, plt, vapor_state):
    def _():
        # Atomic composition of equilibrium vapor

        x_sb = np.linspace(0.01, 0.50, 400)

        temperatures_C = [
            550,
            650,
            700,
            750,
            800,
            850,
            900,
            950,
            1000
        ]

        fig_composition, ax = plt.subplots(figsize=(12, 6))

        for temp_C in temperatures_C:
            T = temp_C + 273.15

            sb_percent = np.array(
                [
                    vapor_state(T, x)[1]
                    for x in x_sb
                ]
            )

            in_percent = np.array(
                [
                    vapor_state(T, x)[2]
                    for x in x_sb
                ]
            )

            line, = ax.plot(
                x_sb,
                sb_percent,
                label=f"Sb, {temp_C} °C",
            )

            ax.plot(
                x_sb,
                in_percent,
                "--",
                color=line.get_color(),
                label=f"In, {temp_C} °C",
            )

        ax.set_xlabel("x(Sb)")
        ax.set_ylabel("Атомная доля в паре, %")

        ax.set_ylim(0, 100)

        ax.set_title(
            "Атомный состав равновесного пара"
        )

        ax.grid(True, alpha=0.3)
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
        )

        fig_composition.tight_layout()

        fig_composition.savefig(
            "vapor_composition.svg",
            format="svg",
            bbox_inches="tight",
        )
    
        return fig_composition


    _()
    return


if __name__ == "__main__":
    app.run()
