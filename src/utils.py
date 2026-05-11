"""Simulation utilities for PI controller analysis"""
import numpy as np


def run_simulation(controller, plant, setpoint, num_steps, dt=0.01):
    """Run PI controller simulation"""
    controller.reset()
    plant.reset()
    
    time = np.linspace(0, num_steps * dt, num_steps)
    measurements = np.zeros(num_steps)
    errors = np.zeros(num_steps)
    outputs = np.zeros(num_steps)
    
    for i in range(num_steps):
        measurement = plant.get_state()
        measurements[i] = measurement
        
        error = setpoint - measurement
        errors[i] = error
        
        output = controller.step(error)
        outputs[i] = output
        
        plant.step(output)
    
    return {
        'time': time,
        'measurements': measurements,
        'setpoint': np.full_like(measurements, setpoint),
        'errors': errors,
        'outputs': outputs
    }


def calculate_metrics(sim_result):
    """Calculate performance metrics from simulation"""
    errors = sim_result['errors']
    measurements = sim_result['measurements']
    setpoint = sim_result['setpoint'][0]
    dt = sim_result['time'][1] - sim_result['time'][0] if len(sim_result['time']) > 1 else 0.01
    
    # Primary metric
    ise = np.sum(errors**2) * dt
    mae = np.mean(np.abs(errors))
    mse = np.mean(errors**2)
    rmse = np.sqrt(mse)
    denominator = max(abs(setpoint), 1e-12)
    mape = np.mean(np.abs(errors) / denominator) * 100
    
    # Overshoot
    overshoot = max(0, (measurements.max() - setpoint) / setpoint * 100)
    
    # Rise time (to 90% of setpoint)
    ninety_percent = 0.9 * setpoint
    rise_time_idx = np.where(measurements >= ninety_percent)[0]
    rise_time = sim_result['time'][rise_time_idx[0]] if len(rise_time_idx) > 0 else np.inf
    
    # Settling time (within 5% of setpoint)
    settle_time_idx = np.where(np.abs(errors) <= 0.05 * setpoint)[0]
    settle_time = sim_result['time'][settle_time_idx[0]] if len(settle_time_idx) > 0 else np.inf
    
    return {
        'ISE': float(ise),
        'MAE': float(mae),
        'MSE': float(mse),
        'RMSE': float(rmse),
        'MAPE (%)': float(mape),
        'Overshoot (%)': float(overshoot),
        'Rise Time': float(rise_time),
        'Settling Time': float(settle_time),
        'Steady-State Error': float(np.mean(np.abs(errors[-100:])))
    }
