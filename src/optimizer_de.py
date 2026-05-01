"""Differential Evolution optimization for PI controller"""
import numpy as np
from scipy.optimize import differential_evolution


class DifferentialEvolutionOptimizer:
    """Global optimization using Differential Evolution"""
    
    def __init__(self, setpoint=1.0, simulation_steps=1000, dt=0.01):
        self.setpoint = setpoint
        self.simulation_steps = simulation_steps
        self.dt = dt
        
    def objective(self, params, controller, plant):
        """Minimize ISE"""
        kp, ki = params
        if kp <= 0 or ki <= 0:
            return 1e10
        
        controller.set_parameters(kp, ki)
        controller.reset()
        plant.reset()
        
        ise = 0.0
        for _ in range(self.simulation_steps):
            measurement = plant.get_state()
            error = self.setpoint - measurement
            output = controller.step(error)
            plant.step(output)
            ise += error**2 * self.dt
        
        return ise
    
    def optimize(self, controller, plant, bounds=((0.01, 10), (0.001, 10))):
        """Run optimization"""
        result = differential_evolution(
            lambda p: self.objective(p, controller, plant),
            bounds,
            popsize=30,
            maxiter=100,
            seed=42,
            workers=1
        )
        
        return {
            'kp': result.x[0],
            'ki': result.x[1],
            'ise': result.fun,
            'method': 'Differential Evolution'
        }
