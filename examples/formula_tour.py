"""Run a concise, unit-aware tour of bioformulas.

Usage:  python examples/formula_tour.py
"""

from bioformulas import (
    Q_,
    cardiac_output,
    dna_concentration,
    expected_heterozygosity,
    gc_content,
    gibbs_free_energy,
    logistic_dose_response,
    michaelis_menten,
    nernst_equation,
    photosynthesis_light_response,
    q10_temperature_response,
    shannon_diversity,
    specific_growth_rate,
)


def main() -> None:
    print("bioformulas formula tour\n")

    print("1. Nernst potential of K+ at 37 C")
    print("  bare numbers (mol/L):  ", f"{nernst_equation(140, 5):.6f} V")
    print(
        "  unit-aware, in mV:     ",
        nernst_equation(Q_(140, "mmol/L"), Q_(5, "mmol/L"), return_unit="mV"),
    )

    print("\n2. Michaelis-Menten kinetics")
    print("  no inhibitor:          ", michaelis_menten(2, 10, 1))
    print(
        "  competitive, I=Ki=1:   ",
        michaelis_menten(
            2, 10, 1, inhibitor=1, inhibitor_type="competitive", ki=1
        ),
    )
    print(
        "  Vmax quantity:         ",
        michaelis_menten(Q_(2, "mmol/L"), Q_(10, "umol/min"), Q_(1, "mmol/L")),
        "umol/min",
    )

    print("\n3. Thermodynamics and Q10")
    print(
        "  Delta G at 26.85 C:    ",
        gibbs_free_energy(
            Q_(-100, "kJ/mol"), Q_(26.85, "degC"), Q_(-0.2, "kJ/(mol*K)")
        ),
        "kJ/mol",
    )
    print(
        "  Q10-scaled rate:       ",
        q10_temperature_response(
            Q_(10, "mg/(L*day)"), 2.0, 30, 20, return_unit="mg/(L*h)"
        ),
    )

    print("\n4. Molecular and growth calculations")
    print("  dsDNA from A260 = 1:   ", dna_concentration(1.0), "ng/uL")
    print("  GC% of GGCCAATT:       ", gc_content("GGCCAATT", return_unit="%"))
    print(
        "  growth rate (3 h):     ",
        specific_growth_rate(100, 800, Q_(3, "hour")),
        "h^-1",
    )

    print("\n5. Dose response, photosynthesis, diversity, population genetics")
    print(
        "  response at 2 uM:      ",
        logistic_dose_response(Q_(2, "uM"), Q_(1, "uM"), direction="decreasing"),
        "on the 0-100 scale",
    )
    print(
        "  net photosynthesis:    ",
        photosynthesis_light_response(
            Q_(1000, "umol/(m**2*s)"),
            Q_(20, "umol/(m**2*s)"),
            0.05,
            dark_respiration=Q_(2, "umol/(m**2*s)"),
        ),
        "umol CO2 m^-2 s^-1",
    )
    print(
        "  Shannon effective no.: ",
        shannon_diversity([10, 10], base="2", as_effective_number=True),
    )
    print(
        "  expected heterozyg.:   ", expected_heterozygosity([0.6, 0.4])
    )
    print(
        "  cardiac output:        ",
        cardiac_output(Q_(72, "1/min"), Q_(70, "mL")),
        "L/min",
    )


if __name__ == "__main__":
    main()
