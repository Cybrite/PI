#!/usr/bin/env python3
"""
PI Controller Optimization - Main Research Comparison Script

This script runs three optimization algorithms and compares their performance:
1. Newton-Raphson (gradient-based)
2. Differential Evolution (global search)
3. Reinforcement Learning (random search fallback)

Run this script to generate publication-ready results for your research.
"""

import sys
import time
from pathlib import Path

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent))

from src.controllers import PIController
from src.systems import FirstOrderPlant
from src.utils import run_simulation, calculate_metrics
from src.optimizer_nr import NewtonRaphsonOptimizer
from src.optimizer_de import DifferentialEvolutionOptimizer
from src.optimizer_rl import RLOptimizer
from src.visualization import plot_response, plot_comparison_all, plot_metrics_bars


def main():
    print("=" * 80)
    print("PI CONTROLLER OPTIMIZATION - COMPARATIVE RESEARCH STUDY".center(80))
    print("=" * 80)
    
    # Configuration
    SETPOINT = 1.0
    SIMULATION_STEPS = 1000
    DT = 0.01
    RESULTS_DIR = Path("results")
    RESULTS_DIR.mkdir(exist_ok=True)
    
    print(f"\nConfiguration:")
    print(f"  Setpoint: {SETPOINT}")
    print(f"  Simulation time: {SIMULATION_STEPS * DT:.1f} seconds")
    print(f"  Results saved to: {RESULTS_DIR.absolute()}")
    
    # Baseline
    print("\n" + "-" * 80)
    print("BASELINE - Initial Parameters (Kp=0.5, Ki=0.1)")
    print("-" * 80)
    
    baseline_plant = FirstOrderPlant(a=1.0, b=1.0, dt=DT, noise_std=0.01)
    baseline_controller = PIController(kp=0.5, ki=0.1, dt=DT)
    baseline_sim = run_simulation(baseline_controller, baseline_plant, SETPOINT, 
                                  SIMULATION_STEPS, DT)
    baseline_metrics = calculate_metrics(baseline_sim)
    
    print(f"  ISE (Baseline): {baseline_metrics['ISE']:.6f}")
    print(f"  MAE (Baseline): {baseline_metrics['MAE']:.6f}")
    print(f"  MSE (Baseline): {baseline_metrics['MSE']:.6f}")
    print(f"  RMSE (Baseline): {baseline_metrics['RMSE']:.6f}")
    print(f"  MAPE (Baseline): {baseline_metrics['MAPE (%)']:.2f}%")
    print(f"  Overshoot: {baseline_metrics['Overshoot (%)']:.2f}%")
    
    # Dictionary to store all results
    all_results = {'sim': {}, 'metrics': {}, 'params': {}}
    
    # ===== OPTIMIZATION 1: NEWTON-RAPHSON =====
    print("\n" + "-" * 80)
    print("OPTIMIZATION 1: NEWTON-RAPHSON (L-BFGS-B)")
    print("-" * 80)
    print("  Method: Gradient-based local optimization")
    print("  Characteristics: Fast, may converge to local optimum")
    
    start = time.time()
    nr_optimizer = NewtonRaphsonOptimizer(SETPOINT, SIMULATION_STEPS, DT)
    nr_controller = PIController(kp=0.5, ki=0.1, dt=DT)
    nr_plant = FirstOrderPlant(a=1.0, b=1.0, dt=DT, noise_std=0.01)
    nr_result = nr_optimizer.optimize(nr_controller, nr_plant)
    nr_time = time.time() - start
    
    nr_controller.set_parameters(nr_result['kp'], nr_result['ki'])
    nr_plant.reset()
    nr_sim = run_simulation(nr_controller, nr_plant, SETPOINT, SIMULATION_STEPS, DT)
    nr_metrics = calculate_metrics(nr_sim)
    
    nr_improvement = (baseline_metrics['ISE'] - nr_metrics['ISE']) / baseline_metrics['ISE'] * 100
    
    print(f"\n  Results:")
    print(f"    Computation time: {nr_time:.2f}s")
    print(f"    Optimized Kp: {nr_result['kp']:.6f}")
    print(f"    Optimized Ki: {nr_result['ki']:.6f}")
    print(f"    ISE: {nr_metrics['ISE']:.6f} ({nr_improvement:+.1f}%)")
    print(f"    MAE: {nr_metrics['MAE']:.6f}")
    print(f"    MSE: {nr_metrics['MSE']:.6f}")
    print(f"    RMSE: {nr_metrics['RMSE']:.6f}")
    print(f"    MAPE: {nr_metrics['MAPE (%)']:.2f}%")
    print(f"    Overshoot: {nr_metrics['Overshoot (%)']:.2f}%")
    
    all_results['sim']['Newton-Raphson'] = nr_sim
    all_results['metrics']['Newton-Raphson'] = nr_metrics
    all_results['params']['Newton-Raphson'] = {'kp': nr_result['kp'], 'ki': nr_result['ki']}
    
    # ===== OPTIMIZATION 2: DIFFERENTIAL EVOLUTION =====
    print("\n" + "-" * 80)
    print("OPTIMIZATION 2: DIFFERENTIAL EVOLUTION")
    print("-" * 80)
    print("  Method: Population-based global optimization")
    print("  Characteristics: Robust global search, moderate computation time")
    
    start = time.time()
    de_optimizer = DifferentialEvolutionOptimizer(SETPOINT, SIMULATION_STEPS, DT)
    de_controller = PIController(kp=0.5, ki=0.1, dt=DT)
    de_plant = FirstOrderPlant(a=1.0, b=1.0, dt=DT, noise_std=0.01)
    de_result = de_optimizer.optimize(de_controller, de_plant)
    de_time = time.time() - start
    
    de_controller.set_parameters(de_result['kp'], de_result['ki'])
    de_plant.reset()
    de_sim = run_simulation(de_controller, de_plant, SETPOINT, SIMULATION_STEPS, DT)
    de_metrics = calculate_metrics(de_sim)
    
    de_improvement = (baseline_metrics['ISE'] - de_metrics['ISE']) / baseline_metrics['ISE'] * 100
    
    print(f"\n  Results:")
    print(f"    Computation time: {de_time:.2f}s")
    print(f"    Optimized Kp: {de_result['kp']:.6f}")
    print(f"    Optimized Ki: {de_result['ki']:.6f}")
    print(f"    ISE: {de_metrics['ISE']:.6f} ({de_improvement:+.1f}%)")
    print(f"    MAE: {de_metrics['MAE']:.6f}")
    print(f"    MSE: {de_metrics['MSE']:.6f}")
    print(f"    RMSE: {de_metrics['RMSE']:.6f}")
    print(f"    MAPE: {de_metrics['MAPE (%)']:.2f}%")
    print(f"    Overshoot: {de_metrics['Overshoot (%)']:.2f}%")
    
    all_results['sim']['Differential Evolution'] = de_sim
    all_results['metrics']['Differential Evolution'] = de_metrics
    all_results['params']['Differential Evolution'] = {'kp': de_result['kp'], 'ki': de_result['ki']}
    
    # ===== OPTIMIZATION 3: REINFORCEMENT LEARNING =====
    print("\n" + "-" * 80)
    print("OPTIMIZATION 3: REINFORCEMENT LEARNING (Random Search)")
    print("-" * 80)
    print("  Method: Randomized search with convergence tracking")
    print("  Characteristics: Exploratory approach, scalable framework")
    
    start = time.time()
    rl_optimizer = RLOptimizer(SETPOINT, SIMULATION_STEPS, DT)
    rl_controller = PIController(kp=0.5, ki=0.1, dt=DT)
    rl_plant = FirstOrderPlant(a=1.0, b=1.0, dt=DT, noise_std=0.01)
    rl_result = rl_optimizer.optimize(rl_controller, rl_plant)
    rl_time = time.time() - start
    
    rl_controller.set_parameters(rl_result['kp'], rl_result['ki'])
    rl_plant.reset()
    rl_sim = run_simulation(rl_controller, rl_plant, SETPOINT, SIMULATION_STEPS, DT)
    rl_metrics = calculate_metrics(rl_sim)
    
    rl_improvement = (baseline_metrics['ISE'] - rl_metrics['ISE']) / baseline_metrics['ISE'] * 100
    
    print(f"\n  Results:")
    print(f"    Computation time: {rl_time:.2f}s")
    print(f"    Optimized Kp: {rl_result['kp']:.6f}")
    print(f"    Optimized Ki: {rl_result['ki']:.6f}")
    print(f"    ISE: {rl_metrics['ISE']:.6f} ({rl_improvement:+.1f}%)")
    print(f"    MAE: {rl_metrics['MAE']:.6f}")
    print(f"    MSE: {rl_metrics['MSE']:.6f}")
    print(f"    RMSE: {rl_metrics['RMSE']:.6f}")
    print(f"    MAPE: {rl_metrics['MAPE (%)']:.2f}%")
    print(f"    Overshoot: {rl_metrics['Overshoot (%)']:.2f}%")
    
    all_results['sim']['Reinforcement Learning'] = rl_sim
    all_results['metrics']['Reinforcement Learning'] = rl_metrics
    all_results['params']['Reinforcement Learning'] = {'kp': rl_result['kp'], 'ki': rl_result['ki']}
    
    # ===== GENERATE VISUALIZATIONS =====
    print("\n" + "=" * 80)
    print("GENERATING PUBLICATION-READY VISUALIZATIONS")
    print("=" * 80)
    
    print("\n1. Individual Method Responses:")
    plot_response(nr_sim, nr_metrics, "Newton-Raphson - PI Controller Optimization",
                 RESULTS_DIR / "01_newton_raphson.png")
    plot_response(de_sim, de_metrics, "Differential Evolution - PI Controller Optimization",
                 RESULTS_DIR / "02_differential_evolution.png")
    plot_response(rl_sim, rl_metrics, "Reinforcement Learning - PI Controller Optimization",
                 RESULTS_DIR / "03_reinforcement_learning.png")
    
    print("\n2. Comparison Plot:")
    plot_comparison_all(all_results['sim'], RESULTS_DIR / "04_comparison.png")
    
    print("\n3. Metrics Comparison:")
    plot_metrics_bars(all_results['metrics'], RESULTS_DIR / "05_metrics_bars.png")
    
    # ===== SUMMARY TABLE =====
    print("\n" + "=" * 80)
    print("SUMMARY COMPARISON TABLE")
    print("=" * 80)
    
    print("\n{:<25} {:<12} {:<12} {:<12} {:<12} {:<12} {:<12} {:<15}".format(
        "Method", "Kp", "Ki", "ISE", "MAE", "MSE", "RMSE", "Overshoot (%)"))
    print("-" * 80)
    
    for method in ['Newton-Raphson', 'Differential Evolution', 'Reinforcement Learning']:
        params = all_results['params'][method]
        metrics = all_results['metrics'][method]
        print("{:<25} {:<12.6f} {:<12.6f} {:<12.6f} {:<12.6f} {:<12.6f} {:<12.6f} {:<15.2f}".format(
            method, params['kp'], params['ki'], metrics['ISE'], metrics['MAE'], metrics['MSE'], metrics['RMSE'], metrics['Overshoot (%)']))
    
    # ===== EXPORT RESULTS =====
    print("\n" + "=" * 80)
    print("EXPORTING RESULTS FOR ANALYSIS")
    print("=" * 80)
    
    import csv
    csv_path = RESULTS_DIR / "results_summary.csv"
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Method', 'Kp', 'Ki', 'ISE', 'MAE', 'MSE', 'RMSE', 'MAPE (%)', 'Overshoot (%)', 
                        'Rise Time', 'Settling Time', 'Steady-State Error'])
        
        for method in ['Newton-Raphson', 'Differential Evolution', 'Reinforcement Learning']:
            params = all_results['params'][method]
            metrics = all_results['metrics'][method]
            writer.writerow([
                method,
                f"{params['kp']:.6f}",
                f"{params['ki']:.6f}",
                f"{metrics['ISE']:.6f}",
                f"{metrics['MAE']:.6f}",
                f"{metrics['MSE']:.6f}",
                f"{metrics['RMSE']:.6f}",
                f"{metrics['MAPE (%)']:.2f}",
                f"{metrics['Overshoot (%)']:.2f}",
                f"{metrics['Rise Time']:.4f}",
                f"{metrics['Settling Time']:.4f}",
                f"{metrics['Steady-State Error']:.6f}"
            ])
    
    print(f"  CSV file: {csv_path}")
    
    # ===== FINAL SUMMARY =====
    print("\n" + "=" * 80)
    print("RESEARCH SUMMARY")
    print("=" * 80)
    
    best_method = min(all_results['metrics'], 
                     key=lambda m: all_results['metrics'][m]['ISE'])
    print(f"\n✓ Best performing method: {best_method}")
    print(f"  ISE: {all_results['metrics'][best_method]['ISE']:.6f}")
    print(f"  MAE: {all_results['metrics'][best_method]['MAE']:.6f}")
    print(f"  MSE: {all_results['metrics'][best_method]['MSE']:.6f}")
    print(f"  RMSE: {all_results['metrics'][best_method]['RMSE']:.6f}")
    print(f"  MAPE: {all_results['metrics'][best_method]['MAPE (%)']:.2f}%")
    print(f"  Improvement vs baseline: {(baseline_metrics['ISE'] - all_results['metrics'][best_method]['ISE']) / baseline_metrics['ISE'] * 100:.1f}%")
    
    print(f"\n✓ All results saved to: {RESULTS_DIR.absolute()}")
    print(f"  - PNG plots (300 DPI, suitable for papers)")
    print(f"  - CSV summary for further analysis")
    
    print("\n" + "=" * 80)
    print("Analysis complete! Results are ready for your professor.")
    print("=" * 80)


if __name__ == "__main__":
    main()
