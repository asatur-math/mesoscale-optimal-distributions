# Problem 3: particle-reinforced thermal switch

First-order (non-interacting) mesoscale model of a copper beam with tungsten and ZrW2O8 particles.
The beam is hinged with immovable ends on the hot plate and preloaded against the cold plate at mid-span.

- `switch.py`: model.
  - Dipole coefficients of the particles.
  - Section properties.
  - von Karman beam with unilateral contact (sine Galerkin basis).
  - 1D heat conduction with a pressure-dependent contact conductance.
  - Switching temperature (closed form), closed-state conductance and open-state conductance.
  - `python switch.py` prints the reference designs.
- `switch_opt.py`: maximise the closed-state conductance at a prescribed switching temperature (60, 70, 80 C). Output: `switch_opt.json`.
- `switch_sim.py`: quasi-static heating/cooling sweeps (hysteresis) and a transient hot-plate cycle for the 70 C design, with a reference run where contact is kept. Output: `switch_sim.json`.
- `switch_figs.py`: schematic, optimal designs, switching characteristics and transient figures (written to `figures/`).

Requirements: Python 3.9+, NumPy, SciPy and Matplotlib.
