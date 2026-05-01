# PI Controller Optimization Research Project

A professional Python research project for comparing three PI controller optimization methods.

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Optimization (Easy!)

```bash
python run_optimization.py
```

This generates:

- Publication-ready plots (PNG, 300 DPI)
- CSV data file with all results
- Console output for your notes

### 3. Check Results

Open the `results/` folder to see all generated files.

## What It Does

Optimizes a PI controller using three methods and compares them:

1. **Newton-Raphson** - Fast gradient-based method
2. **Differential Evolution** - Robust global search
3. **Reinforcement Learning** - Random search approach

For each method, the script:

- Optimizes Kp and Ki parameters
- Measures performance metrics (ISE, overshoot, rise time, etc.)
- Generates detailed plots
- Creates a summary CSV

## Project Structure

```
PI/
├── src/
│   ├── controllers.py          # PI controller
│   ├── systems.py              # Plant model
│   ├── utils.py                # Simulation utilities
│   ├── optimizer_nr.py         # Newton-Raphson
│   ├── optimizer_de.py         # Differential Evolution
│   ├── optimizer_rl.py         # Reinforcement Learning
│   └── visualization.py        # Plotting
├── run_optimization.py         # Main script - RUN THIS
├── test_setup.py              # Verify installation
└── results/                   # Generated outputs
```

## What to Show Your Professor

In the `results/` folder:

1. `01_newton_raphson.png` - Method 1 response
2. `02_differential_evolution.png` - Method 2 response
3. `03_reinforcement_learning.png` - Method 3 response
4. `04_comparison.png` - All methods compared
5. `05_metrics_bars.png` - Performance metrics chart
6. `results_summary.csv` - Data table

## Verify Installation

```bash
python test_setup.py
```

Should show: ✓ All tests passed!

---

**Ready to optimize!**
