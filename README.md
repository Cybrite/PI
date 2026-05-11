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
- Measures performance metrics (ISE, MAE, MSE, RMSE, MAPE, overshoot, rise time, etc.)
- Generates detailed plots
- Creates a summary CSV

## Control Equations

The controller in this project is a discrete-time PI controller:

$$
e[k] = r[k] - y[k]
$$

$$
I[k] = I[k-1] + e[k] \Delta t
$$

$$
u[k] = K_p e[k] + K_i I[k]
$$

Where:

- $r[k]$ is the setpoint
- $y[k]$ is the measured output
- $e[k]$ is the control error
- $I[k]$ is the accumulated integral term
- $u[k]$ is the controller output

The simulated plant is a first-order system:

$$
\frac{dx}{dt} = -a x + b u
$$

with the default values $a = 1.0$, $b = 1.0$, and a small measurement noise term in the simulation.

## Simulation Test Points

The program evaluates the controller on this test case:

- Setpoint: `1.0`
- Initial controller gains: `Kp = 0.5`, `Ki = 0.1`
- Simulation length: `1000` steps
- Time step: `0.01 s`
- Total simulated time: `10 s`
- Plant parameters: `a = 1.0`, `b = 1.0`
- Measurement noise: `noise_std = 0.01`

These are the same test points used for the baseline, Newton-Raphson, Differential Evolution, and Reinforcement Learning comparisons.

## Conclusions From the Results

The latest results show that all three optimization methods significantly improve the baseline controller.

- The baseline controller has much larger error than the optimized controllers.
- Newton-Raphson and Differential Evolution both reached the best result in the current run, with the lowest ISE, MAE, MSE, RMSE, and MAPE.
- Reinforcement Learning also improved the baseline, but its final error values were slightly higher than the other two methods.
- All three optimized controllers achieved very small overshoot, indicating stable and well-damped tracking.
- In this configuration, the optimized controllers reduce tracking error by about 98% in terms of ISE compared with the baseline.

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
