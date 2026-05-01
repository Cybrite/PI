"""Newton-Raphson optimization for PI controller"""
import numpy as np
from scipy.optimize import minimize


class NewtonRaphsonOptimizer:
    """Optimize using gradient-based L-BFGS-B method"""
    
    def __init__(self, setpoint=1.0, simulation_steps=1000, dt=0.01):
        self.setpoint = setpoint
        self.simulation_steps = simulation_steps
        self.dt = dt
        
    def objective(self, params, controller, plant):
        """Minimize Integral of Squared Error"""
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
        """Run optimization"""
        result = minimize(
            lambda p: self.objective(p, controller, plant),
            [0.5, 0.1],
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': 200}
        )
        
        return {
            'kp': result.x[0],
            'ki': result.x[1],
            'ise': result.fun,
            'method': 'Newton-Raphson'
        }
