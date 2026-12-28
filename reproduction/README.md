# Spectral limits on resonant relic-neutrino fluorescence

## Reproduction package

This directory contains the numerical implementation, verification programs, reference outputs and vector-figure generators for the paper. All required physical inputs are specified locally. There are no private data files, network calls, external model services or author-specific paths. The examples are theoretical. The code does not evaluate the properties of an identified material.

### Quick inspection

Open `baseline/summary.csv` for the comparison of bulk Born, finite-thickness Born, surface flux, total conversions and theorem limits. See `baseline/escaping.csv` for the retained positive integral and the conservative allowance for the unresolved energy band. `baseline/partition.csv` contains an independent integral of the work done by the weak source. The three vector PDFs are reproduced from `figures.py` and are included in the [paper directory](../paper/).

### Run

Use an isolated Python 3.12 environment. From the reproduction directory run the following commands.

```sh
python -m pip install -r requirements.txt
python reproduce.py
python verify.py
```

The first command is unnecessary if the five dependencies are available. The reference versions are recorded in `environment.txt`. The specified ranges allow other releases. Local numerical libraries and quadrature implementations can affect the last digits and very small residuals. Keep assertions enabled. Runs are CPU-only and may take several minutes or more. A quiet stage with no console output is normal during high-precision quadrature. Scripts print the current stage.

* `reproduce.py` sets thread counts to one, uses fixed seeds, and regenerates 27 CSV files under `tables/`, three PDFs under `figures/`, and `checks.txt`. The calculations have no dependence on `baseline/`. Run in a fresh extraction to preserve any earlier local run.
* `verify.py` compares the new tables to the read-only reference copies under `baseline/`. It also checks completion and the figure files. Residuals near zero have separate absolute tolerances. Small physical rates use relative comparisons. The CSV header is the schema. Text `NA` marks a quantity not evaluated in that case.
* For a focused reproduction, run `python paper_slab.py` followed by `python thermal_slab.py` and `python thermal_remainder.py` to generate the main slab tables. `python sideband.py` and `python dephasing.py` separately reproduce the two counterchecks. `python summary.py` and `python figures.py` use the full set of regenerated tables.
* The standalone manuscript compiles using `paper.tex` and the three PDF figures in the [paper directory](../paper/). No numerical processing or bibliography tool is required for typesetting. To use regenerated figures, copy `figures/*.pdf` beside that file and run pdfLaTeX three times.

### Map from physics to programs

| Topic | Programs | Tables in baseline and tables directories |
|---|---|---|
| Constants, four-component spinors, absolute units, benchmark estimate | `reference.py`, `vertex.py` | `hz_values` |
| Photon continuum, exact rational integrals, small coupling | `same_port.py` | `port_rates`, `port_scan` |
| Excitation-preserving phase jumps and delayed photons | `dephasing.py` | `dephasing` |
| All moving intersections in the rotating-wave sector, direct root check and relic average | `resonant_sector.py` | `resonant_rates` |
| Independent auxiliary source with absorption of one control photon | `sideband.py` | `dark_limit`, `sideband` |
| Local detunings, full susceptibility, field normalization and branch residues | `constitutive.py`, `mode_audit.py` | `eit_local`, `susceptibility`, `poles`, `modes` |
| Finite rectangular aperture in the first radiative term | `aperture.py` | `finite_born` |
| Normal incidence and angular checks in a narrow band | `radiating_slab.py`, `oblique.py` | `slab`, `oblique` |
| Exact boundary matching, volume loss, reciprocity and nonradiating gradients | `slab_all.py`, `slab_balance.py` | `boundary`, `partition` |
| Escaping photons integrated over the entire kinematic window, finite Born coefficient, small-coupling check and coherence scan | `slab_flux.py`, `paper_slab.py` | `escaping`, `coherence`, `weak_limit` |
| Magnetic moment sensitivity at fixed spin strength | `moment_scan.py` | `moment_scan` |
| Four-dimensional integral of total slab conversions for the relic distribution | `thermal_slab.py` | `thermal_slab` |
| Outgoing thermal photon rate, threshold coordinates, positive bound on the unresolved band | `thermal_flux.py`, `thermal_angles.py`, `thermal_remainder.py` | `thermal_flux` |
| Equal-time matrix and isotropic bounds, noncommuting passive matrices | `operator_test.py`, `kinematic_limits.py`, `dilation_review.py` | `dual`, `angular_sup`, `theorem_limits`, `passive` |
| Lossless Lorentz roots and damped bulk integral, headline ratios, unit labels, and plots | `summary.py`, `figures.py` | `summary` |

### Conventions that affect comparisons

- Use eV for energies, inverse eV for lengths, seconds for coherence times explicitly marked in seconds, and inverse years for physical rates. Couplings and half-widths appearing in energy denominators have units of eV. `A` is the reference coherence half-width. `ETA` is half of the magnetic coefficient at the reference dipole. `B1`, `B2`, and `B3` include the target size, incident density and conversion to years. They have units of inverse years per eV squared. The benchmark values are nominal comparison inputs.
- `summary.csv` records an inclusive bound on missed photon flux added to the retained integral. The two endpoints have quadrature uncertainty. They are **not** interval-arithmetic enclosures. The coherence scan uses a less expensive cutoff for plotting. The precise full-range result uses the last refinement in `escaping.csv` at each control setting.
- In `thermal_flux.csv` each angular cell uses the two source projections T and L. The prefixes `low`, `high` and `evan` label the part below the pole, the oscillatory part above it, and the internally evanescent part above it. All three contribute to outgoing vacuum waves. `low_work` is the inclusive integral with the thermal domain restricted as specified in the appendix. `omitted_work` is the difference from the full integral. `center_bound` is the additional positive allowance for unresolved frequencies, derived from the imaginary part of the response at complex frequency.
- In `partition.csv`, open and closed refer to exterior vacuum waves. The Dirichlet contribution is a subset of the open-cone work which cannot reach the faces. Do not add it to the total a second time.
- `rawB=0` means the local response is to the macroscopic H field as in the main text. `rawB=1` is a deliberately different constitutive model. In `modes.csv`, `Wvac` uses the bare local pole and vacuum field factors at the modified dispersion. `Wlocal` includes the corrected local oscillator, and `Wpath` includes the path residue. The central EIT branch is only one of the branches. The `sign=-1` row of `eit_local.csv` documents a detuning-convention test and is excluded from physical predictions.
- `sideband.csv` uses unit weak strength on an independent auxiliary transition. The quantities through `inclusive` are in units of the bare auxiliary rate. The two columns ending in `_rate` give inverse years. The zero-control-frequency rows are a kinematic check. Large control settings are algebraic tests of the ideal rotating Hamiltonian. In `dephasing.csv` the label is conserved by each phase jump.
- The shape calculation is a leading-order finite-box check. The open slab is laterally infinite and normalized to the same number of spins by multiplying a rate per unit area by the reference area. The single monitored continuum in the homogeneous examples is a separate solvable model. Its linewidth is never fitted to the slab.
- The numerical checks are internal consistency tests. No experimental records are included. See the paper for the scope of the two analytic theorems and the AI use disclosure.
