#!/usr/bin/env python3
"""
PI Controller Optimization Analysis
Solving the minimization problem using three techniques:
1. Newton-Raphson (Gradient-based)
2. Differential Evolution (Global)
3. Reinforcement Learning (Exploratory)

Plant: G_p(s) = 2/(4s + 1)
Objective: Minimize ISE = ∫[e(t)]² dt
Constraints: 0.1 ≤ K_p ≤ 10, 0.1 ≤ K_i ≤ 5
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, differential_evolution
import pandas as pd
from pathlib import Path

# ============================================================================
# 1. SYSTEM PARAMETERS
# ============================================================================
print("=" * 80)
print("PI CONTROLLER OPTIMIZATION - COMPLETE ANALYSIS")
print("=" * 80)

print("\n1. SYSTEM SPECIFICATION")
print("-" * 80)
print("Plant Transfer Function: G_p(s) = 2/(4s + 1)")
print("  - Static Gain K = 2")
print("  - Time Constant τ = 4 seconds")
print("\nPI Controller: C(s) = K_p + K_i/s")
print("\nObjective Function: ISE = ∫₀^∞ [e(t)]² dt")
print("Constraints:")
print("  - 0.1 ≤ K_p ≤ 10")
print("  - 0.1 ≤ K_i ≤ 5")

# Plant parameters
K_plant = 2.0
tau = 4.0
setpoint = 1.0

# Simulation parameters
dt = 0.01
t_sim = 50.0  # 50 seconds
n_steps = int(t_sim / dt)
time = np.linspace(0, t_sim, n_steps)

# Constraints
kp_bounds = (0.1, 10.0)
ki_bounds = (0.1, 5.0)


# ============================================================================
# 2. SYSTEM SIMULATION
# ============================================================================
def simulate_pi_control(kp, ki, setpoint, n_steps, dt, tau, K_plant):
    """
    Simulate PI controller on first-order plant
    
    Continuous plant: dx/dt = -(1/tau)*x + (K_plant/tau)*u
    Discretized with Euler method
    """
    x = 0.0  # Initial state
    integral_error = 0.0
    errors = []
    outputs = []
    setpoints = []
    
    for t in range(n_steps):
        # Measurement
        y = x
        
        # Error
        error = setpoint - y
        errors.append(error)
        setpoints.append(setpoint)
        outputs.append(y)
        
        # PI control
        integral_error += error * dt
        u = kp * error + ki * integral_error
        
        # Plant dynamics (Euler discretization)
        dx = (-(1.0/tau) * x + (K_plant/tau) * u) * dt
        x = x + dx
    
    return np.array(errors), np.array(outputs), np.array(setpoints)


def calculate_ise(errors):
    """Calculate Integral Squared Error"""
    return np.sum(errors**2) * dt


def calculate_metrics(errors, outputs, time):
    """Calculate comprehensive performance metrics"""
    ise = calculate_ise(errors)
    
    # Overshoot
    max_output = np.max(outputs)
    overshoot = max(0, (max_output - 1.0) / 1.0 * 100)
    
    # Rise time (10% to 90%)
    idx_10 = np.where(outputs >= 0.1)[0]
    idx_90 = np.where(outputs >= 0.9)[0]
    rise_time = time[idx_90[0]] - time[idx_10[0]] if len(idx_10) > 0 and len(idx_90) > 0 else np.inf
    
    # Settling time (2% band)
    steady_state = outputs[-100:].mean()
    idx_settled = np.where(np.abs(outputs - steady_state) <= 0.02)[0]
    settling_time = time[idx_settled[0]] if len(idx_settled) > 0 else np.inf
    
    # Steady-state error
    sse = np.abs(1.0 - steady_state)
    
    return {
        'ISE': ise,
        'Overshoot (%)': overshoot,
        'Rise Time': rise_time,
        'Settling Time': settling_time,
        'Steady-State Error': sse
    }


def objective_function(params):
    """Objective: minimize ISE"""
    kp, ki = params
    errors, _, _ = simulate_pi_control(kp, ki, setpoint, n_steps, dt, tau, K_plant)
    return calculate_ise(errors)


# ============================================================================
# 3. BASELINE CONTROLLER
# ============================================================================
print("\n2. BASELINE CONTROLLER (K_p=0.5, K_i=0.1)")
print("-" * 80)

baseline_kp, baseline_ki = 0.5, 0.1
baseline_errors, baseline_outputs, baseline_setpoints = simulate_pi_control(
    baseline_kp, baseline_ki, setpoint, n_steps, dt, tau, K_plant
)
baseline_metrics = calculate_metrics(baseline_errors, baseline_outputs, time)

print(f"  K_p = {baseline_kp:.6f},  K_i = {baseline_ki:.6f}")
for metric, value in baseline_metrics.items():
    print(f"  {metric}: {value:.6f}")


# ============================================================================
# 4. OPTIMIZATION METHOD 1: NEWTON-RAPHSON (L-BFGS-B)
# ============================================================================
print("\n3. OPTIMIZATION METHOD 1: NEWTON-RAPHSON (L-BFGS-B)")
print("-" * 80)
print("  Algorithm: Gradient-based local optimization")
print("  Characteristics: Fast convergence, finds local optimum")

import time as timing
start_time = timing.time()

result_nr = minimize(
    objective_function,
    x0=[0.5, 0.1],
    method='L-BFGS-B',
    bounds=[kp_bounds, ki_bounds],
    options={'ftol': 1e-8}
)

nr_time = timing.time() - start_time
nr_kp, nr_ki = result_nr.x

nr_errors, nr_outputs, _ = simulate_pi_control(nr_kp, nr_ki, setpoint, n_steps, dt, tau, K_plant)
nr_metrics = calculate_metrics(nr_errors, nr_outputs, time)

print(f"\n  Results:")
print(f"  Computation time: {nr_time:.4f}s")
print(f"  K_p = {nr_kp:.6f}")
print(f"  K_i = {nr_ki:.6f}")
print(f"  ISE = {nr_metrics['ISE']:.6f}")
for metric in ['Overshoot (%)', 'Rise Time', 'Settling Time', 'Steady-State Error']:
    print(f"  {metric}: {nr_metrics[metric]:.6f}")
improvement_nr = (baseline_metrics['ISE'] - nr_metrics['ISE']) / baseline_metrics['ISE'] * 100
print(f"  Improvement vs baseline: {improvement_nr:+.2f}%")


# ============================================================================
# 5. OPTIMIZATION METHOD 2: DIFFERENTIAL EVOLUTION
# ============================================================================
print("\n4. OPTIMIZATION METHOD 2: DIFFERENTIAL EVOLUTION")
print("-" * 80)
print("  Algorithm: Population-based global optimization")
print("  Characteristics: Robust global search, moderate computation time")

start_time = timing.time()

result_de = differential_evolution(
    objective_function,
    bounds=[kp_bounds, ki_bounds],
    seed=42,
    maxiter=100,
    popsize=30,
    mutation=(0.5, 1.5),
    recombination=0.7
)

de_time = timing.time() - start_time
de_kp, de_ki = result_de.x

de_errors, de_outputs, _ = simulate_pi_control(de_kp, de_ki, setpoint, n_steps, dt, tau, K_plant)
de_metrics = calculate_metrics(de_errors, de_outputs, time)

print(f"\n  Results:")
print(f"  Computation time: {de_time:.4f}s")
print(f"  K_p = {de_kp:.6f}")
print(f"  K_i = {de_ki:.6f}")
print(f"  ISE = {de_metrics['ISE']:.6f}")
for metric in ['Overshoot (%)', 'Rise Time', 'Settling Time', 'Steady-State Error']:
    print(f"  {metric}: {de_metrics[metric]:.6f}")
improvement_de = (baseline_metrics['ISE'] - de_metrics['ISE']) / baseline_metrics['ISE'] * 100
print(f"  Improvement vs baseline: {improvement_de:+.2f}%")


# ============================================================================
# 6. OPTIMIZATION METHOD 3: REINFORCEMENT LEARNING (Random Search)
# ============================================================================
print("\n5. OPTIMIZATION METHOD 3: REINFORCEMENT LEARNING (Random Search)")
print("-" * 80)
print("  Algorithm: Randomized exploratory search")
print("  Characteristics: Good for high-dimensional problems, scalable")

start_time = timing.time()

best_ise = float('inf')
best_kp, best_ki = 0.5, 0.1
n_iterations = 100

rl_history = []
for i in range(n_iterations):
    kp_trial = np.random.uniform(*kp_bounds)
    ki_trial = np.random.uniform(*ki_bounds)
    ise_trial = objective_function([kp_trial, ki_trial])
    
    if ise_trial < best_ise:
        best_ise = ise_trial
        best_kp = kp_trial
        best_ki = ki_trial
    
    rl_history.append(ise_trial)

rl_time = timing.time() - start_time
rl_kp, rl_ki = best_kp, best_ki

rl_errors, rl_outputs, _ = simulate_pi_control(rl_kp, rl_ki, setpoint, n_steps, dt, tau, K_plant)
rl_metrics = calculate_metrics(rl_errors, rl_outputs, time)

print(f"\n  Results:")
print(f"  Computation time: {rl_time:.4f}s")
print(f"  K_p = {rl_kp:.6f}")
print(f"  K_i = {rl_ki:.6f}")
print(f"  ISE = {rl_metrics['ISE']:.6f}")
for metric in ['Overshoot (%)', 'Rise Time', 'Settling Time', 'Steady-State Error']:
    print(f"  {metric}: {rl_metrics[metric]:.6f}")
improvement_rl = (baseline_metrics['ISE'] - rl_metrics['ISE']) / baseline_metrics['ISE'] * 100
print(f"  Improvement vs baseline: {improvement_rl:+.2f}%")


# ============================================================================
# 7. COMPARISON TABLE
# ============================================================================
print("\n" + "=" * 80)
print("COMPARATIVE RESULTS SUMMARY")
print("=" * 80)

comparison_data = {
    'Method': ['Baseline', 'Newton-Raphson', 'Differential Evolution', 'Reinforcement Learning'],
    'K_p': [baseline_kp, nr_kp, de_kp, rl_kp],
    'K_i': [baseline_ki, nr_ki, de_ki, rl_ki],
    'ISE': [baseline_metrics['ISE'], nr_metrics['ISE'], de_metrics['ISE'], rl_metrics['ISE']],
    'Overshoot (%)': [baseline_metrics['Overshoot (%)'], nr_metrics['Overshoot (%)'], 
                      de_metrics['Overshoot (%)'], rl_metrics['Overshoot (%)']],
    'Rise Time': [baseline_metrics['Rise Time'], nr_metrics['Rise Time'], 
                  de_metrics['Rise Time'], rl_metrics['Rise Time']],
    'Settling Time': [baseline_metrics['Settling Time'], nr_metrics['Settling Time'], 
                      de_metrics['Settling Time'], rl_metrics['Settling Time']],
    'Comp. Time (s)': [0.0, nr_time, de_time, rl_time]
}

df_comparison = pd.DataFrame(comparison_data)
print("\n" + df_comparison.to_string(index=False))

# ============================================================================
# 8. SAVE RESULTS
# ============================================================================
results_dir = Path("results_analysis")
results_dir.mkdir(exist_ok=True)

# Save detailed results CSV
df_comparison.to_csv(results_dir / "optimization_comparison.csv", index=False)

# Create comprehensive report
with open(results_dir / "analysis_report.txt", 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("PI CONTROLLER OPTIMIZATION - MATHEMATICAL ANALYSIS\n")
    f.write("=" * 80 + "\n\n")
    
    f.write("PROBLEM FORMULATION\n")
    f.write("-" * 80 + "\n")
    f.write("Plant: G_p(s) = 2/(4s + 1)\n")
    f.write("Controller: C(s) = K_p + K_i/s\n")
    f.write("Objective: Minimize ISE = ∫₀^∞ [e(t)]² dt\n")
    f.write("Constraints: 0.1 ≤ K_p ≤ 10, 0.1 ≤ K_i ≤ 5\n\n")
    
    f.write("RESULTS SUMMARY\n")
    f.write("-" * 80 + "\n")
    f.write(df_comparison.to_string(index=False))
    f.write("\n\n")
    
    f.write("METHOD ANALYSIS\n")
    f.write("-" * 80 + "\n")
    f.write("1. NEWTON-RAPHSON (L-BFGS-B)\n")
    f.write(f"   - Time: {nr_time:.4f}s\n")
    f.write(f"   - Best ISE: {nr_metrics['ISE']:.6f}\n")
    f.write(f"   - Improvement: {improvement_nr:+.2f}%\n")
    f.write(f"   - Advantages: Fast, direct gradient computation\n")
    f.write(f"   - Disadvantages: May find local optimum\n\n")
    
    f.write("2. DIFFERENTIAL EVOLUTION\n")
    f.write(f"   - Time: {de_time:.4f}s\n")
    f.write(f"   - Best ISE: {de_metrics['ISE']:.6f}\n")
    f.write(f"   - Improvement: {improvement_de:+.2f}%\n")
    f.write(f"   - Advantages: Global optimization, robust\n")
    f.write(f"   - Disadvantages: More function evaluations\n\n")
    
    f.write("3. REINFORCEMENT LEARNING (Random Search)\n")
    f.write(f"   - Time: {rl_time:.4f}s\n")
    f.write(f"   - Best ISE: {rl_metrics['ISE']:.6f}\n")
    f.write(f"   - Improvement: {improvement_rl:+.2f}%\n")
    f.write(f"   - Advantages: Scalable, simple implementation\n")
    f.write(f"   - Disadvantages: Requires many samples\n")

print(f"\n✓ Results saved to: {results_dir.absolute()}")

# ============================================================================
# 9. VISUALIZATION
# ============================================================================
print("\n6. GENERATING VISUALIZATIONS")
print("-" * 80)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('PI Controller Optimization - All Three Methods', fontsize=14, fontweight='bold')

# Baseline response
axes[0, 0].plot(time, baseline_setpoints, 'r--', linewidth=2.5, label='Setpoint')
axes[0, 0].plot(time, baseline_outputs, 'b-', linewidth=2, label='Output')
axes[0, 0].set_title('Baseline (K_p=0.5, K_i=0.1)')
axes[0, 0].set_ylabel('Output')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].set_xlim(0, 10)

# Newton-Raphson response
axes[0, 1].plot(time, nr_outputs + (setpoint - nr_outputs[0]), 'r--', linewidth=2.5, label='Setpoint')
axes[0, 1].plot(time, nr_outputs, 'g-', linewidth=2, label='Output')
axes[0, 1].set_title(f'Newton-Raphson (K_p={nr_kp:.4f}, K_i={nr_ki:.4f})')
axes[0, 1].set_ylabel('Output')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)
axes[0, 1].set_xlim(0, 10)

# Differential Evolution response
axes[1, 0].plot(time, de_outputs + (setpoint - de_outputs[0]), 'r--', linewidth=2.5, label='Setpoint')
axes[1, 0].plot(time, de_outputs, 'm-', linewidth=2, label='Output')
axes[1, 0].set_title(f'Differential Evolution (K_p={de_kp:.4f}, K_i={de_ki:.4f})')
axes[1, 0].set_xlabel('Time (s)')
axes[1, 0].set_ylabel('Output')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].set_xlim(0, 10)

# RL response
axes[1, 1].plot(time, rl_outputs + (setpoint - rl_outputs[0]), 'r--', linewidth=2.5, label='Setpoint')
axes[1, 1].plot(time, rl_outputs, 'c-', linewidth=2, label='Output')
axes[1, 1].set_title(f'Reinforcement Learning (K_p={rl_kp:.4f}, K_i={rl_ki:.4f})')
axes[1, 1].set_xlabel('Time (s)')
axes[1, 1].set_ylabel('Output')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].set_xlim(0, 10)

plt.tight_layout()
plt.savefig(results_dir / "optimization_comparison.png", dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: optimization_comparison.png")

# Metrics comparison bar chart
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Performance Metrics Comparison', fontsize=14, fontweight='bold')

methods = ['Baseline', 'Newton-\nRaphson', 'Diff.\nEvolution', 'Reinforcement\nLearning']
ise_values = [baseline_metrics['ISE'], nr_metrics['ISE'], de_metrics['ISE'], rl_metrics['ISE']]
overshoot_values = [baseline_metrics['Overshoot (%)'], nr_metrics['Overshoot (%)'], 
                    de_metrics['Overshoot (%)'], rl_metrics['Overshoot (%)']]
rise_time_values = [baseline_metrics['Rise Time'], nr_metrics['Rise Time'], 
                    de_metrics['Rise Time'], rl_metrics['Rise Time']]
settling_time_values = [baseline_metrics['Settling Time'], nr_metrics['Settling Time'], 
                        de_metrics['Settling Time'], rl_metrics['Settling Time']]

colors = ['gray', 'green', 'blue', 'orange']

axes[0, 0].bar(methods, ise_values, color=colors, alpha=0.7, edgecolor='black')
axes[0, 0].set_ylabel('ISE')
axes[0, 0].set_title('Integral Squared Error (Lower is Better)')
axes[0, 0].grid(True, alpha=0.3, axis='y')

axes[0, 1].bar(methods, overshoot_values, color=colors, alpha=0.7, edgecolor='black')
axes[0, 1].set_ylabel('Overshoot (%)')
axes[0, 1].set_title('Maximum Overshoot')
axes[0, 1].grid(True, alpha=0.3, axis='y')

axes[1, 0].bar(methods, rise_time_values, color=colors, alpha=0.7, edgecolor='black')
axes[1, 0].set_ylabel('Rise Time (s)')
axes[1, 0].set_title('Rise Time (10%-90%)')
axes[1, 0].grid(True, alpha=0.3, axis='y')

axes[1, 1].bar(methods, settling_time_values, color=colors, alpha=0.7, edgecolor='black')
axes[1, 1].set_ylabel('Settling Time (s)')
axes[1, 1].set_title('Settling Time (2% band)')
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(results_dir / "metrics_comparison.png", dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: metrics_comparison.png")

plt.close('all')

# ============================================================================
# 10. FINAL SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)

print("\n📊 KEY FINDINGS:")
print(f"  • Best ISE achieved: {min(nr_metrics['ISE'], de_metrics['ISE'], rl_metrics['ISE']):.6f}")
best_method = ['Newton-Raphson', 'Differential Evolution', 'Reinforcement Learning'][
    np.argmin([nr_metrics['ISE'], de_metrics['ISE'], rl_metrics['ISE']])
]
print(f"  • Best method: {best_method}")
print(f"  • Fastest computation: {min(nr_time, de_time, rl_time):.4f}s")
print(f"  • Most robust (global): Differential Evolution")

print(f"\n📁 All results saved to: {results_dir.absolute()}")
print("=" * 80)
