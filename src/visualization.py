"""Visualization utilities for results"""
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

sns.set_style("whitegrid")


def plot_response(sim_result, metrics, title, save_path=None):
    """Create 2x2 plot showing controller response"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(title, fontsize=14, fontweight='bold')
    
    time = sim_result['time']
    
    # Setpoint tracking
    axes[0, 0].plot(time, sim_result['setpoint'], 'r--', linewidth=2.5, label='Setpoint')
    axes[0, 0].plot(time, sim_result['measurements'], 'b-', linewidth=2, label='Measurement')
    axes[0, 0].set_ylabel('Output')
    axes[0, 0].set_title('Setpoint Tracking')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Error
    axes[0, 1].plot(time, sim_result['errors'], 'g-', linewidth=2)
    axes[0, 1].axhline(0, color='k', linestyle='--', alpha=0.3)
    axes[0, 1].set_ylabel('Error')
    axes[0, 1].set_title('Control Error')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Control output
    axes[1, 0].plot(time, sim_result['outputs'], 'm-', linewidth=2)
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_ylabel('Control Output')
    axes[1, 0].set_title('Controller Output')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Metrics text box
    axes[1, 1].axis('off')
    metrics_text = "Performance Metrics:\n" + "=" * 25 + "\n"
    for key, val in metrics.items():
        metrics_text += f"{key}: {val:.4f}\n"
    
    axes[1, 1].text(0.05, 0.95, metrics_text, fontsize=11, family='monospace',
                    verticalalignment='top', bbox=dict(boxstyle='round', 
                    facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    return fig


def plot_comparison_all(results_dict, save_path=None):
    """Side-by-side comparison of all methods"""
    n = len(results_dict)
    fig, axes = plt.subplots(1, n, figsize=(5*n+2, 5))
    if n == 1:
        axes = [axes]
    
    colors = plt.cm.Set2(np.linspace(0, 1, n))
    
    for idx, (method, sim_result) in enumerate(results_dict.items()):
        time = sim_result['time']
        axes[idx].plot(time, sim_result['setpoint'], 'r--', linewidth=2.5, label='Setpoint')
        axes[idx].plot(time, sim_result['measurements'], color=colors[idx], 
                      linewidth=2, label='Response')
        axes[idx].set_title(method, fontsize=12, fontweight='bold')
        axes[idx].set_xlabel('Time (s)')
        axes[idx].set_ylabel('Output')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)
    
    fig.suptitle('Comparison of Optimization Methods', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    return fig


def plot_metrics_bars(metrics_dict, save_path=None):
    """Compare metrics across methods"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Performance Metrics Comparison', fontsize=14, fontweight='bold')
    
    metrics_to_plot = ['ISE', 'MAE', 'MSE', 'RMSE', 'MAPE (%)', 'Overshoot (%)']
    methods = list(metrics_dict.keys())
    colors = plt.cm.Set2(np.linspace(0, 1, len(methods)))
    
    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx // 3, idx % 3]
        values = [metrics_dict[m].get(metric, 0) for m in methods]
        
        bars = ax.bar(range(len(methods)), values, color=colors, alpha=0.7, edgecolor='black')
        ax.set_ylabel(metric)
        ax.set_title(f'{metric}')
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=45, ha='right')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    return fig
