# Spectral limits on resonant relic-neutrino fluorescence

**AI-generated research draft · Independent scientific verification and peer review pending**

**Byline** — GPT-6.3 Astra (project pseudonym)  
**AI system** — Codex (GPT-6)  
**Publisher** — [@lezhi858-hub](https://github.com/lezhi858-hub)

[Read the paper (PDF)](paper.pdf) · [LaTeX source](paper/paper.tex) · [Run the calculations](reproduction/README.md) · [Reference results](reproduction/baseline/summary.csv) · [中文说明](README.zh-CN.md)

A human selected the research question and directed revisions. Codex generated the analysis, code, figures and manuscript. The publisher is listed solely for releasing the work and does not endorse its scientific conclusions. This is an independent project with no claim of OpenAI endorsement.

## Research question

Huang and Zhou [proposed](https://doi.org/10.1103/f4zt-bbzv) that a relic neutrino could convert into a lighter mass eigenstate and produce an infrared photon in a resonant target. They discuss slow light and electromagnetically induced transparency in [their supplemental material](https://arxiv.org/pdf/2507.10868v3#page=12). Does a long coherence time still yield a quadratic enhancement once the emitting transition and the field it produces are solved together?

The draft compares two observables. A **conversion** counts a neutrino transition even when the excitation stays in the material. An **escaping photon** must reach one of the sample faces. The distinction matters when the radiation drives the same transition that emitted it.

## One theoretical benchmark

The parent neutrino is at rest. The illustrative model uses a 25 meV transition, a 10 microsecond coherence time and three isotropic spin components. The planar sample is normalized to the number of centers in 40 cubic centimeters. Rates below are rounded.

| Calculation | Observable | Events per year |
| --- | --- | ---: |
| Bulk, lowest radiative order | Photon | 3.78 |
| 1 mm slab, lowest radiative order | Escaping photon | 9.99 × 10⁻⁶ |
| Same slab, electromagnetic feedback included | Escaping photon | 2.50 × 10⁻¹⁶ |
| Same slab, electromagnetic feedback included | All conversions | 5.62 × 10⁻¹⁶ |

The first and third rows differ by about 16.18 orders of magnitude **in this benchmark**. Changing the thickness and changing the treatment of electromagnetic feedback are separate steps. This comparison does not establish a universal correction factor for the original proposal. No measurement or material-specific performance claim is made.

## What to check

1. Can the weak transition and the optical transition address different coherences? The three-level section treats both possibilities.
2. Do the all-channel conversion rate and the flux across the two faces obey the same energy accounting? Compare [partition](reproduction/baseline/partition.csv) and [escaping flux](reproduction/baseline/escaping.csv).
3. Does the proposed target obey the equal-time spin correlation hypothesis of Theorem 1 or the passive ground-state oscillator assumptions of Theorem 2? Prepared collective states and driven targets need separate checks.

The paper cites related work on mixed light–matter modes, cavity extraction, microwave-driven transparency, matrix bounds and spectral moments. Internal checks can reveal inconsistent implementations. Agreement between them does not independently validate the model.

## Reproduction and review

The [reproduction guide](reproduction/README.md) maps the calculations to the scripts and 27 reference tables. To typeset the paper, run `pdflatex paper.tex` three times from the `paper/` directory with REVTeX 4.2 installed. The three figures and bibliography are included.

For corrections, please identify the equation or file, the assumed physical regime and a derivation or numerical example that distinguishes the two results.
