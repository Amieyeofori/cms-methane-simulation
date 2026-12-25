# Continuous Monitoring Systems Simulation

A Python simulation of how well fixed methane sensors detect leaks at oil and gas production sites, and how much emissions fall once those leaks are found and repaired.

## Why it matters

Oil and gas companies increasingly use sensors that watch their sites around the clock. How well these systems work depends on how they are set up. This tool lets users test different setups before installing them.

## What it models

- Steady leaks, and routine releases that run continuously or start and stop
- How methane spreads through the air (Gaussian puff model)
- Weather conditions
- The number, placement, and sensitivity of sensors
- The steps from detecting a leak to repairing it

Sensors only detect leaks. Emissions fall only after an operator finds the source and repairs it.

## Example result

In the simulations, with a 5-second persistence window and a 60-second background window:

| Sensors | Emission reduction at 10 ppb threshold | Emission reduction at 1000 ppb threshold |
|---|---|---|
| 1 | about 40% | about 20% |
| 10 | about 67% | about 58% |

These are model results for a simplified site, not field measurements.

They assume each detected leak is repaired immediately, so real reductions would depend on how quickly repairs happen.

## Credits

This is a separate model written for continuous monitoring. The work began with [FEAST](https://github.com/FEAST-SEDLab/FEAST_PtE) (Fugitive Emissions Abatement Simulation Toolkit), an open-source methane model that is typically run in daily time steps. Continuous sensors take readings far more often than that, so a new model with one-second steps was needed.

The second-by-second methane dispersion, the continuous sensors, and the detection steps were written for this project. Some basic classes, such as those for storing results, infrastructure, and emissions, are adapted from FEAST under its MIT License.

The emission rates used in the thesis come from Xia, Strayer, and Ravikumar, "The Role of Emission Size Distribution on the Efficacy of New Technologies to Reduce Methane Emissions from the Oil and Gas Sector," *Environmental Science & Technology*, 2024. https://doi.org/10.1021/acs.est.3c05245

## Data you need to run it

Two input files are not included: the emission rate file (`Development/EmissionsData/Xia_et_al_2023.xlsx`, with columns `General`, `Tank`, and `Large`) and the hourly weather file named in `Development/simulation_parameters.xlsx`.

## Thesis

Oladamola Amieyeofori, *Assessment of Continuous Monitoring Systems in Reducing Methane Emissions From the Oil and Gas Sector*, Master's thesis, The University of Texas at Austin, December 2025. https://doi.org/10.26153/tsw/63316

## License

MIT. See LICENSE, which also includes the FEAST license notice.
