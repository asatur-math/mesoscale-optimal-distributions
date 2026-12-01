# Optimal particle distributions in particle-reinforced beams and plates

Code accompanying the paper *Optimal particle distributions in particle-reinforced beams and plates* (As. Zh. Khurshudyan).

The paper uses a first-order mesoscale model. Every particle is an Eshelby stress dipole, a thermal-stress dipole, a heat dipole, a point mass and a point heat capacity; these enter the material parameters as Dirac functions. With this model the code solves three design problems:

1. **Vibration suppression:** a simply supported beam under a moving load (`sim_beam_moving_load.py`, `optimisation/beam_*.py`).
2. **Thermal bending:** a plate under a moving heat source (`sim_plate_moving_source.py`, `optimisation/plate_*.py`).
3. **Thermal switch:** a particle-reinforced beam that detaches from a cold plate at a prescribed temperature (`switch/`).

## Requirements
- Python 3.9 or later.
- `pip install -r requirements.txt`.
- ffmpeg, for the animations only.

The resolved unit-cell checks (`optimisation/cell.py`, `optimisation/fe3d.py`) also need gmsh, scikit-fem and pyamg.

## Layout
| path | content |
|---|---|
| `sim_beam_moving_load.py` | Problem 1. Simulates a beam with an arbitrary particle list under a single moving load or a train of loads: response, 3D snapshots, DAF against speed, animation. |
| `sim_plate_moving_source.py` | Problem 2. Simulates a plate with a through-thickness particle distribution under the moving source: temperature, deflection, thermal stress, animation. |
| `designs/` | Optimal designs: particle lists (beam), band volume fractions (plate). |
| `optimisation/` | Scripts that compute the designs of Problems 1 and 2, with their results (`*.json`). |
| `switch/` | Problem 3: model, optimisation, switching sweeps, transient cycle, animation (`switch_cycle.mp4`) and figures. |
| `schematics/` | Schematic figures of Problems 1 and 2. |
| `examples/` | Example outputs of the two simulation scripts. |

## Quick start
```
python sim_beam_moving_load.py --design designs/beam_W_all.json --sweep
python sim_plate_moving_source.py --design designs/plate_optimal.json --animate
cd switch && python switch_opt.py && python switch_sim.py && python switch_anim.py
```

`switch_anim.py` produces an animation of the switching cycle. It shows the beam detaching from the cold plate on heating and reattaching on cooling.

## Reference values
- Beam, `designs/beam_W_all.json`: worst DAF over [0.05, 1.6] v_cr = 1.290 (plain beam 1.712).
- Plate: largest deflection 138.9 µm without particles, 90.3 µm with `designs/plate_optimal.json`.
- Switch: the optimal designs open at 60, 70 and 80 °C; the same beam without particles opens at 53.7 °C.
