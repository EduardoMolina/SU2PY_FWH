# SU2PY_FWH

Python implementation of the Ffowcs Williams-Hawkings (FWH) acoustic analogy for SU2 CFD simulations. Predicts far-field sound pressure at arbitrary observer locations from near-field surface pressure data computed by SU2.

Implements Farassat's Formulation 1A and the wind-tunnel variant (1A_WT).

---

## Dependencies

- Python 3.10+
- numpy >= 1.21
- scipy >= 1.7
- numba >= 0.54
- vtk >= 9.0
- matplotlib >= 3.4

Install all dependencies:
```bash
pip install -r requirements.txt
```

---

## Usage
```bash
python SU2_FWH_Numba.py \
  --configFile your_case.cfg \
  --fwhFile fwh_bin.dat \
  --csvFile surface_flow_00001.csv \
  --nDim 2 \
  --analogy 1A \
  --type solid
```

---

## Input Files

| File | Description |
|------|-------------|
| `fwh_bin.dat` | FWH binary: surface pressure history (magic number 535532) |
| `CoordinatesNormals.dat` | Panel coordinates and outward normals |
| `Observers.dat` | Observer locations in physical coordinates |

---

## Example: Square Cylinder (2D)

Mach 0.1, Re 22000, SST turbulence model, 500 timesteps.
```bash
SU2_CFD turb_square.cfg
python vtu_to_fwh.py
python write_coords_normals.py
python SU2_FWH_Numba.py --configFile turb_square.cfg --fwhFile fwh_bin.dat --csvFile surface_flow_00001.csv --nDim 2 --analogy 1A --type solid
```

Expected output: `Observer_Noise.dat` — acoustic pressure vs time per observer. Observer at 90deg (crossflow) shows periodic vortex shedding signal. Inline observers show near-zero signal.

---

## Known Issues (Python 3 Port)

The original codebase requires Python 2. A Python 3 port fixing all known issues is available in PR #3:

- Python 2 print syntax at 24 locations
- Unused pandas import
- Missing input validation before SU2.io.Config() call
- Deprecated optparse replaced with argparse
- SU2 v7 config keys incompatible with SU2 v8.4
- surface_geo array undersized for 2D cases

Full bug documentation: https://github.com/riddhi1228/fea_learning/blob/main/notes/fwh_study/BUGS_FOUND.md

---

## References

- Farassat, F. (2007). Derivation of Formulations 1 and 1A. NASA/TM-2007-214853.
- Orselli et al. (2009). Two Formulations for FWH Equation. AIAA Paper 2009-3134.
- Zhou et al. (2017). A discrete adjoint framework for unsteady aeroacoustic optimization. AIAA.
