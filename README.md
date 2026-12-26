# Neuro-symbolic operator (NSO)

Code for the paper

A. Chandra, T. Kapoor, M. Curti, K. Tiels, E. A. Lomonova, Neuro-symbolic operator for interpretable and generalizable characterization of complex piezoelectric systems, Sensors and Actuators A: Physical (2026). https://doi.org/10.1016/j.sna.2026.119007

## Installation

```
pip install -r requirements.txt
```

## Files

- `nso.py`: data generation, DON, FNO, CNO, candidate library, STLSQ and threshold selection
- `run_exp1_4.py`: Experiments 1-4 and 6
- `run_exp5ab.py`: Experiments 5a and 5b
- `run_exp5cd.py`: Experiments 5c and 5d
- `run_exp7.py`: Experiment 7
- `data/`: data of Experiments 1-4

## Data

Each file in `data/` contains the voltages `v_*`, displacements `d_*` and states `y_*` of the splits `train`, `s2`, `val`, `test_sine`, `test_rbf` and `test_matern`.

Experiment 7 uses the dataset of Ayala et al., Piezoelectric micromanipulator dataset for hysteresis identification, Data in Brief 29 (2020) 105175, https://doi.org/10.1016/j.dib.2020.105175. Download it and save the 150 V, 1 Hz measurement as `data/hysteresis_v_150_1hz.csv` (no header; time, displacement and voltage in columns 2-4).

## Usage

```
python run_exp1_4.py 1 0
python run_exp5ab.py a 0
python run_exp5cd.py ntrain 0
python run_exp7.py 0
```

The last argument is the run number. Results are saved in `results/`.
