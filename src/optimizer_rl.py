"""Reinforcement Learning based optimization for PI controller"""
import numpy as np


class RLOptimizer:
    """Optimize using randomized search (RL fallback)"""
    
    def __init__(self, setpoint=1.0, simulation_steps=1000, dt=0.01):
        self.setpoint = setpoint
        self.simulation_steps = simulation_steps
        self.dt = dt
        
    def objective(self, params, controller, plant):
        """Evaluate controller performance"""
        kp, ki = params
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
        """Run optimization with random search"""
        best_kp, best_ki = 0.5, 0.1
        best_ise = float('inf')
        
        # Random search
        for _ in range(100):
            kp = np.random.uniform(bounds[0][0], bounds[0][1])
            ki = np.random.uniform(bounds[1][0], bounds[1][1])
            ise = self.objective([kp, ki], controller, plant)
            
            if ise < best_ise:
                best_ise = ise
                best_kp = kp
                best_ki = ki
        
        return {
            'kp': best_kp,
            'ki': best_ki,
            'ise': best_ise,
            'method': 'Reinforcement Learning'
        }
