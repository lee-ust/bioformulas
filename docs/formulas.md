# bioformulas formula reference

This reference lists all 45 scalar equations in `bioformulas` version 0.1.0. The README contains a compact signature table; the installed docstrings remain the authoritative description of every parameter and assumption.

## Unit contract

Every physical input accepts either:

1. a **plain number** in the canonical unit stated below, or
2. a **`pint.Quantity`**, for example `Q_(140, "mmol/L")`, which is converted and dimension-checked automatically.

Without `return_unit`, results are plain floats in the stated default unit. With `return_unit="..."`, results are Pint quantities. Functions whose output naturally inherits the unit of one input (for example `michaelis_menten` with a `vmax` quantity, Q10, and first-order decay) return a numeric value in that input's unit; bare inputs use the documented fallback unit. Use `return_unit` when you want an explicitly attached unit.

`K` in the tables below means kelvin, not an equilibrium constant. `Q_` is the package alias for the `pint.Quantity` constructor. Temperature quantities in `degC` are converted to kelvin wherever an absolute temperature is required.

---

## 1. Biochemistry, thermodynamics, and general cell physiology

### `nernst_equation`

`E = (R T / (z F)) ln([ion]_out / [ion]_in)`

- Inputs: positive outside and inside concentrations in mol/L; `charge` is valence (`+1`, `-1`, ...); `temperature` in K (default 310.15 K).
- Options: `orientation="outside_over_inside"` (default) or `"inside_over_outside"` (reverses sign); `return_unit` (default V; `"mV"` is common).
- Notes: equilibrium potential for one permeant ion; ideal activities and no other current-carrying pathways.

### `goldman_hodgkin_katz_potential`

`V = (R T / F) ln((P_Na[Na]_out + P_K[K]_out + P_Cl[Cl]_in) / (P_Na[Na]_in + P_K[K]_in + P_Cl[Cl]_out))`

- Inputs: three non-negative permeabilities; six non-negative concentrations in mol/L (Na+, K+, Cl− outside and inside, in that order); `temperature` in K.
- Options: permeabilities may all be bare relative numbers or all be quantities with the same dimension (for example cm/s); only their ratios matter. `return_unit` (default V).
- Notes: no net current at rest, constant electric field, only these three ions, ideal solutions.

### `henderson_hasselbalch`

`pH = pKa_eff + log10([conjugate base] / [weak acid])`

- Inputs: dimensionless `pka`; positive base and acid concentrations in mol/L.
- Options: `temperature` in K (default 298.15 K); `pka_temperature_coefficient` in 1/K (default 0, so pKa is treated as constant); with a non-zero coefficient, `pKa_eff = pKa + coefficient * (T - 298.15 K)`.
- Notes: single acid-base pair, dilute aqueous solution, activities approximated by concentrations. For polyprotic buffers, apply to the relevant step.

### `buffer_ratio`

`[conjugate base] / [weak acid] = 10^(pH - pKa)`

- Inputs and result: dimensionless.
- Options: `return_unit`.
- Notes: inverse relationship to Henderson-Hasselbalch; a pH one unit above pKa gives a ratio of 10.

### `michaelis_menten`

`v = Vmax_eff [S] / (Km_eff + [S])`

- Inputs: `substrate` and `km` in mol/L; `vmax` is a rate in mol L⁻¹ s⁻¹ or any compatible velocity quantity. If `vmax` is bare, its unit is µmol/min and the result is returned in those units. If `vmax` is a quantity, the plain result uses the quantity's current unit.
- Options: `inhibitor=None`; if a positive inhibitor concentration (mol/L) is supplied, set `inhibitor_type` to `"competitive"`, `"uncompetitive"`, `"noncompetitive"`, or `"mixed"` and provide `ki` (mol/L). Mixed inhibition also requires `ki_uncompetitive` (mol/L).
- Apparent constants with `alpha = 1 + [I]/Ki` and (for mixed) `alpha' = 1 + [I]/Ki'`:

  | Type | Km_eff | Vmax_eff |
  |---|---|---|
  | competitive | Km · alpha | Vmax |
  | uncompetitive | Km / alpha | Vmax / alpha |
  | noncompetitive | Km | Vmax / alpha |
  | mixed | Km · alpha / alpha' | Vmax / alpha' |

- `return_unit` is optional. Notes: rapid-equilibrium steady-state model, no cooperativity, substrate excess over enzyme.

### `hill_equation`

`y = minimum + (maximum - minimum) [L]^n / (Kd^n + [L]^n)`

- Inputs: non-negative `ligand` in mol/L; positive `half_saturation_constant` in mol/L; `hill_coefficient n > 0`.
- Options: `minimum` and `maximum` (both dimensionless/bare or both compatible quantities) set the response asymptotes; `return_unit` must be compatible with that response scale. At `[L] = Kd`, the result is exactly halfway between the asymptotes.
- Notes: empirical binding/response model. n = 1 gives a hyperbola; n > 1 is positively cooperative; n < 1 is negatively cooperative.

### `catalytic_efficiency`

`kcat / Km`, in L mol⁻¹ s⁻¹.

- Inputs: non-negative `kcat` in s⁻¹ (or compatible quantity), positive `km` in mol/L.
- Options: `return_unit`.

### `enzyme_turnover_number`

`kcat = Vmax / ([E] · binding_sites)`, in s⁻¹.

- Inputs: `vmax` in mol L⁻¹ s⁻¹ (compatible quantities accepted), `enzyme_concentration` in mol/L (> 0), optional whole-number `binding_sites` (default 1, > 0).
- Options: `return_unit`.

### `gibbs_free_energy`

`ΔG = ΔH - T ΔS + R T ln(Q)`

- Inputs: `delta_h` in J/mol, `temperature` in K (> 0), `delta_s` in J mol⁻¹ K⁻¹ (quantities may use kJ or other compatible units).
- Options: `reaction_quotient=None` (standard state when omitted; positive dimensionless Q otherwise); `return_unit` (default kJ/mol).
- Notes: negative ΔG means spontaneous in the forward direction under the stated conditions. Use biochemical standard states consistently.

### `delta_g_from_equilibrium_constant`

`ΔG° = -R T ln(K)`

- Inputs: positive dimensionless `equilibrium_constant`, `temperature` in K (default 298.15 K).
- Options: `return_unit` (default kJ/mol).

### `equilibrium_constant_from_delta_g`

`K = exp(-ΔG° / (R T))`

- Inputs: `delta_g` in kJ/mol (compatible quantity accepted), `temperature` in K (default 298.15 K).
- Options: `return_unit` (dimensionless). Values too large for a float raise `ValueError`.

### `arrhenius_equation`

`k2 = k1 exp(-Ea/R · (1/T2 - 1/T1))`

- Inputs: non-negative rate constant at the reference temperature (s⁻¹ if bare; any compatible rate-constant quantity); absolute `reference_temperature` and `target_temperature` in K (or temperature quantities); non-negative `activation_energy` in J/mol.
- Options: `return_unit` (default is the input rate constant's unit; s⁻¹ if bare).
- Notes: constant Ea and temperature-independent pre-exponential factor over the interval; extrapolation is uncertain.

### `osmotic_pressure`

`Π = i C R T`

- Inputs: non-negative solute molarity `solute_concentration` in mol/L before applying i; `temperature` in K (default 310.15 K); `van_t_hoff_factor i > 0` (default 1; 2 for an ideal fully dissociated NaCl).
- Options: `return_unit` (default Pa).
- Notes: ideal dilute-solution approximation. C is the formula-unit concentration; multiply by i to account for dissociation.

### `fick_first_law`

`J = -D (C_far - C_near) / distance`; with area, molar flow is `J · area`.

- Inputs: non-negative `diffusion_coefficient` in m²/s; signed `concentration_difference` in mol/m³ (positive means concentration increases along the direction from near to far); positive `distance` in m.
- Options: `area=None` or positive area in m²; `return_unit` (default mol m⁻² s⁻¹ for flux, mol/s when area is supplied).
- Notes: steady one-dimensional diffusion with constant D. Negative flux points in the negative coordinate direction.

### `poiseuille_flow`

`Q = π ΔP r⁴ / (8 η L)`

- Inputs: `pressure_difference` in Pa (signed), `radius` in m (> 0), dynamic `viscosity` in Pa s (> 0), `length` in m (> 0).
- Options: `return_unit` (default m³/s).
- Notes: laminar, steady, fully developed flow of a Newtonian fluid in a rigid circular tube. Flow depends on r⁴.

### `q10_temperature_response`

`R(T) = R(T_ref) · Q10^((T - T_ref) / 10 K)`

- Inputs: non-negative `rate_at_reference` (quantity or bare, day⁻¹ if bare); dimensionless `q10 > 0`; `temperature` and `reference_temperature` as absolute quantities or bare values in `temperature_unit`.
- Options: `temperature_unit="degC"` (default; `"kelvin"` also valid), `return_unit` (default keeps the input rate's unit; day⁻¹ if bare).
- Notes: Q10 is the factor by which a process changes over a 10 K rise, specific to the process and interval. It is not necessarily constant over wide temperature ranges.

---

## 2. Molecular biology, growth, and genetics

### `dna_concentration`

`c = (A260 - blank) * dilution_factor * extinction_coefficient / (path_length / 10 mm)`

- Inputs: `absorbance_260` (dimensionless), `extinction_coefficient` in ng/µL per A260 unit at a 10 mm path, `path_length` in mm, `dilution_factor`, `blank_absorbance`.
- Defaults: extinction coefficient 50 ng/µL (dsDNA approximation), path 10 mm, dilution 1, blank 0.
- Options: `return_unit` (default ng/µL). Use 33 for ssDNA and 40 for RNA only as common starting approximations; sequence-specific values are better. Negative blank-corrected absorbance raises `ValueError`.

### `gc_content`

Proportion of G and C bases among counted bases.

- Inputs: DNA/RNA sequence string with A, C, G, T, U, N; whitespace and case are ignored; other characters raise.
- Options: `include_ambiguous=False` excludes N from both numerator and denominator; `True` leaves N in the denominator. `return_unit` defaults to dimensionless fraction; `"percent"` or `"%"` returns a Pint quantity in percent.
- Notes: composition only; no weighting, methylation, or structural information.

### `dilution_volume`

`V_stock = C_working * V_final / C_stock`

- Inputs: stock and working concentrations in mol/L or compatible quantities (`0 < working <= stock`), `final_volume` in L or compatible volume.
- Options: `return_unit` (default mL).
- Notes: C1V1 = C2V2 assumes additive volumes. The remaining volume is diluent.

### `pcr_cycles_required`

Solve `N_target <= N_initial (1 + efficiency)^cycles`.

- Inputs: positive initial and target copy numbers (dimensionless counts/quantities); target must be at least initial.
- Options: `efficiency` in (0, 1] (default 1.0, exact doubling); `rounding="ceil"` (default; guarantees reaching target), `"floor"`, or `"nearest"`.
- Result: integer cycle number. Idealised geometric amplification; real reactions plateau and vary in efficiency.

### `specific_growth_rate`

`mu = ln(N_final/N_initial) / (elapsed_time - lag_time)`

- Inputs: positive `initial_count` and `final_count` (both quantities with compatible dimensions, or both bare in the same abundance unit); `elapsed_time` > `lag_time >= 0`.
- Options: `lag_time` (default 0); `time_unit` used for bare times and the default output (default `"hour"`); `return_unit` (default 1/time_unit).
- Notes: exponential growth after any lag; a negative result means net decline. Compatible with `cells/mL`, `CFU/mL`, or any abundance quantity.

### `doubling_time`

`t_d = (elapsed_time - lag_time) / log2(N_final/N_initial)`

- Inputs: `final_count > initial_count > 0` with the same rules as `specific_growth_rate`; `elapsed_time > lag_time >= 0`.
- Options: `lag_time`, `time_unit` (default `"hour"`), `return_unit` (default time_unit).

### `exponential_growth`

`N(t) = N0 exp(growth_rate * time)`

- Inputs: `initial_count >= 0` (quantity recommended to retain abundance units; bare treated as counts); `growth_rate` in 1/time_unit (compatible quantity accepted; may be negative); `time >= 0`.
- Options: `time_unit="hour"` for bare values/quantity conversion; `return_unit` (default is initial_count's unit; if bare, a plain number in the same abundance unit).
- Notes: unlimited growth only. With a nonzero quantity and `return_unit="1/L"`, units convert.

### `logistic_growth`

`N(t) = K / (1 + ((K - N0)/N0) exp(-r t))`

- Inputs: `initial_count N0 > 0`, positive `carrying_capacity K > N0` (compatible quantities or bare in the same abundance unit), `growth_rate` in 1/time_unit, `time >= 0`.
- Options: `time_unit="day"`, `return_unit` (default initial_count's unit).
- Notes: continuous logistic model, no lag or Allee effect. The implementation evaluates both tails in a numerically stable form; large positive time approaches K.

### `hardy_weinberg`

`AA = p²`, `Aa = 2pq`, `aa = q²`, with `q = 1 - p`.

- Input: `allele_frequency p` between 0 and 1 (dimensionless quantity accepted; `Q_(40, "%")` is p = 0.4).
- Options: `as_percent=False` returns proportions; `True` returns percentages summing to 100.
- Result: dict with keys `"AA"`, `"Aa"`, `"aa"`.
- Notes: expected equilibrium frequencies for a biallelic locus in a large, randomly mating diploid population with no selection, mutation, migration, drift, sex linkage, or assortative mating. This does not test observed genotype counts.

### `allele_frequency`

`p = (2 AA + Aa) / (2 N)`; `q = (2 aa + Aa) / (2 N)`.

- Inputs: non-negative whole-number genotype counts `homozygous_dominant`, `heterozygous`, `homozygous_recessive`; total N must be positive.
- Options: `allele="dominant"` (default, returns p) or `"recessive"` (returns q); `as_percent`.

### `expected_heterozygosity`

`H_e = 1 - Σ p_i²`

- Inputs: one-dimensional non-negative `allele_frequencies` summing to 1 (checked to numerical tolerance).
- Options: `unbiased=False` (plug-in estimate); with `unbiased=True`, `sample_size` (number of gene copies, usually 2N for diploid individuals) is required and the estimator is multiplied by n/(n−1); `as_percent`.
- Notes: expected heterozygosity/gene diversity; the unbiased estimator can slightly exceed 1 in small or highly diverse samples.

---

## 3. Ecology and evolution

### `mark_recapture_estimate`

- Chapman (default): `N = (M + 1)(C + 1)/(R + 1) - 1`.
- Lincoln-Petersen: `N = M * C / R`.

- Inputs: whole-number `marked_first` M (> 0), `total_second` C (> 0), `marked_recaptured` R (> 0), with R no greater than M or C.
- Options: `method="chapman"` or `"lincoln_petersen"`.
- Notes: closed population, no mark loss, random mixing, equal catchability. Zero recaptures are rejected because the simple estimator is undefined or infinite. Estimates are not rounded.

### `shannon_diversity`

`H = -Σ p_i log_b(p_i)`, with `p_i = counts_i / Σ counts`.

- Inputs: one-dimensional non-negative abundances with positive total (raw counts or normalized values both work).
- Options: `base="e"` (default), `"2"`, `"10"`, or a positive numeric base not equal to 1; `as_effective_number=True` returns `base^H` (Hill number of order 1; exp(H) in natural logs).
- Notes: sampling-effort dependent; compare samples only under comparable sampling.

### `simpson_diversity`

- `index="gini_simpson"` (default): `1 - Σ p_i²` (standard Gini-Simpson diversity; higher is more diverse).
- `index="dominance"` (alias `"simpson_d"`): `D = Σ p_i²` (Simpson's dominance; lower is more diverse).
- `index="inverse_simpson"`: `1 / D` (effective species number).

- Inputs: non-negative abundances with positive total.
- Options: `finite_sample=True` uses nearly unbiased dominance `Σ n_i(n_i−1) / (N(N−1))` for whole-number counts with N >= 2; valid for gini_simpson and dominance/simpson_d but not inverse_simpson. With finite_sample=True, `"dominance"` gives the unbiased probability that two draws are the same species and `"gini_simpson"` gives the probability that they differ.

### `pielou_evenness`

`J = H / log_b(S)`, where S is the number of positive-abundance species.

- Inputs: non-negative abundances with positive total.
- Options: `base` as for Shannon (result is independent of base).
- Result: 0–1; a one-species community returns 1.0 by convention.

### `species_richness`

Count of abundances strictly greater than `threshold` (default 0).

- Inputs: non-negative abundances and a non-negative `threshold`.
- Notes: unrarefied richness depends on sampling effort.

### `margalef_richness`

`d = (S - 1) / log_b(N)`

- Inputs: non-negative abundances with total N > 1.
- Options: `log_base="e"` (default natural log), `"2"`, `"10"`, or another positive base not equal to 1.
- Notes: increases with richness and depends on total abundance/effort.

### `bray_curtis_dissimilarity`

`BC = Σ|a_i - b_i| / Σ(a_i + b_i)`

- Inputs: equal-length non-negative abundance vectors for the same species; not both all zero.
- Options: `similarity=False` returns BC (0 identical, 1 no shared abundance); `True` returns 1 − BC.

### `jaccard_similarity`

- Presence/absence (`quantitative=False`, default): `shared / union` using counts > 0.
- Quantitative (`quantitative=True`): `Σ min(a_i, b_i) / Σ max(a_i, b_i)` (Ruzicka / quantitative Jaccard).

- Inputs: equal-length non-negative vectors for the same species; at least one species present across sites.
- Options: `distance=True` returns 1 − similarity.

### `photosynthesis_light_response`

- Hyperbolic (default): `Pg = Pmax * alpha I / (Pmax + alpha I)`.
- Exponential: `Pg = Pmax * (1 - exp(-alpha I / Pmax))`.
- Net rate: `Pn = Pg - dark_respiration`.

- Inputs: `irradiance I >= 0` and `maximum_rate Pmax > 0` in µmol m⁻² s⁻¹ (or compatible quantities); dimensionless initial slope `alpha >= 0`; non-negative `dark_respiration` in the same rate unit as Pmax (default 0).
- Options: `model="hyperbolic"` or `"exponential"`; `return_unit` (default µmol m⁻² s⁻¹).
- Notes: empirical curves without photoinhibition; dark respiration is often treated as a constant. Net rate can be negative near zero light.

### `holling_functional_response`

`f(N) = a N^n / (1 + a h N^n)`

- Inputs: non-negative `prey_density` in 1/m²; `handling_time` in day; `attack_rate a` with units m^(2n)/day. Quantities are converted, so an hourly attack coefficient is handled.
- Options: `hill_exponent n > 0` (default 1 = Holling Type II; n = 2 gives a Type III-like sigmoid); `return_unit` (default day⁻¹ per predator).
- Notes: homogeneous environment, constant parameters, no predator interference or prey depletion. At n = 1, maximum rate is 1/h and half-saturation density is 1/(a h).

### `species_area_relationship`

`S = c A^z`

- Inputs: positive `area` and `coefficient c`; positive `exponent z` (typically about 0.15–0.35).
- Options: `area_unit="m**2"` (default; any compatible area unit such as `"ha"`). Bare area is interpreted in this unit and quantities are converted to it. The coefficient's units are species per (area_unit)^z, so c and z must match the area unit used during fitting.
- Result: continuous predicted species richness, not rounded.

### `trophic_transfer_efficiency`

`efficiency = production_next_level / production_previous_level`

- Inputs: non-negative next-level production and positive previous-level production. Pass compatible quantities for both (for example both J m⁻² year⁻¹ or both g C m⁻² year⁻¹), or bare numbers for both.
- Options: `as_percent=False` returns a proportion; `True` multiplies by 100.
- Notes: values above 1 should prompt checking of units, time bases, and production accounting.

---

## 4. Human/mammalian physiology and pharmacology

### `cardiac_output`

`CO = heart_rate * stroke_volume`.

- Inputs: `heart_rate` in min⁻¹ (> 0), `stroke_volume` in mL (>= 0).
- Options: `return_unit` (default L/min).

### `mean_arterial_pressure`

`MAP = diastolic + systolic_weight * (systolic - diastolic)`.

- Inputs: systolic and diastolic pressures in mmHg (> 0, systolic >= diastolic).
- Options: `systolic_weight` in [0, 1], default 1/3; `return_unit` (default mmHg).
- Notes: pulse-pressure approximation, not a waveform integral.

### `alveolar_gas_equation`

`PAO2 = FiO2 * (P_atm - P_H2O) - PaCO2 / R`.

- Inputs and defaults: `fio2` in [0, 1] (dimensionless quantity, so `Q_(21, "%")` works); `atmospheric_pressure=760 mmHg`; `arterial_co2=40 mmHg`; `water_vapor_pressure=47 mmHg` (0 <= value < P_atm); `respiratory_quotient=0.8` (> 0; usually 0.7–1.0 at rest).
- Options: `return_unit` (default mmHg).
- Notes: simplified steady-state alveolar gas equation; not a prediction of arterial oxygenation and not a clinical decision tool. Input combinations that would yield a negative PAO2 raise `ValueError`.

### `logistic_dose_response`

Four-parameter log-logistic curve. With `f(C) = C^n/(EC50^n + C^n)`:

- `direction="increasing"` (default): `E(C) = bottom + (top - bottom) f(C)`.
- `direction="decreasing"`: `E(C) = bottom + (top - bottom) (1 - f(C))`.

- Inputs: `concentration C >= 0` and `ec50 > 0` in mol/L (compatible quantities); `hill_slope n > 0`; asymptotes `bottom < top` (both bare on a common response scale or both compatible quantities).
- Options: `bottom=0`, `top=100` defaults; `direction`; `return_unit` must match the asymptote scale. For bare asymptotes 0 and 1, `return_unit="%"` converts 0.5 to 50%. For 0–100 percentage asymptotes, pass `bottom=Q_(0, "%")`, `top=Q_(100, "%")`; plain 0 and 100 are dimensionless, so requesting `%` would convert 50 to 5000%. With `direction="decreasing"`, `ec50` is the IC50 and top is the zero-concentration asymptote.
- Notes: empirical monotone curve; no mechanistic receptor interpretation is implied.

### `first_order_decay`

`A(t) = A0 exp(-k t)`

- Inputs: non-negative `initial_amount` (quantity recommended; bare numbers keep an arbitrary abundance unit), `elimination_rate_constant k > 0` in 1/time_unit, `elapsed_time >= 0`.
- Options: `time_unit="hour"` for bare values and conversions; `return_unit` (default initial_amount's unit).
- Notes: one-compartment first-order kinetics; inappropriate for saturable/zero-order elimination.

### `half_life_from_rate_constant`

`t_half = ln(2) / k`

- Inputs: positive `elimination_rate_constant` in 1/time_unit (or compatible quantity).
- Options: `time_unit="hour"` (unit for bare k and default output); `return_unit` (default time_unit). Independent of initial amount for first-order kinetics.

---

## Statistical report: method notes

`stats_summary` is documented in detail in the README and its docstring. Key numerical choices:

- Standard deviation uses the sample denominator n − 1; SEM = SD/√n.
- Confidence interval for a mean uses the t distribution with n − 1 degrees of freedom at confidence level 1 − alpha.
- Quartiles use NumPy's linear interpolation (`numpy.percentile` defaults).
- CV = SD / |mean| × 100; undefined for n < 2 or mean 0.
- Total, estimable, and non-estimable comparisons are counted separately. Adjustment methods apply only to estimable p-values in the requested report family.
- Default auto test: Welch t for 2 unpaired groups, paired t for 2 paired groups when `paired=True`, one-way ANOVA for 3+ groups (paired flag rejected for omnibus).
- Student t: equal population variances assumed. Welch t: unequal variances allowed. Paired t: within-pair differences normal. Mann-Whitney: independent samples, rank-based. Wilcoxon signed-rank: paired differences symmetric, zeros ignored. One-way ANOVA: independent groups, normal residuals and equal variances. Welch ANOVA: independent groups, normal-ish data, no equal-variance assumption. Kruskal-Wallis: independent groups, rank-based omnibus.
- Effect sizes: Cohen's d = mean difference / pooled within-group SD; paired Cohen's d_z = mean difference / SD of differences; Mann-Whitney rank-biserial r = 2U/(n1 n2) − 1; Wilcoxon matched-pairs rank-biserial from positive vs negative rank sums; eta squared = between-group SS / total SS; Kruskal-Wallis epsilon squared = max(0, (H − k + 1)/(N − k)).
- The PDF visual profile contains density histograms, box plots with jittered raw points and Tukey-style whiskers, and a Pearson/Spearman/Kendall correlation heatmap from pairwise complete observations. These are exploratory; inspect them rather than treating p-values as a substitute for model diagnostics.
