"""Plant/System models for simulation"""
import numpy as np


class FirstOrderPlant:
    """First-order linear system: dx/dt = -a*x + b*u"""
    
    def __init__(self, a=1.0, b=1.0, dt=0.01, noise_std=0.0):
        self.a = a
        self.b = b
        self.dt = dt
        self.noise_std = noise_std
        self.state = 0.0
        
    def step(self, control_input):
        """Update plant and return measurement"""
        self.state += self.dt * (-self.a * self.state + self.b * control_input)
        measurement = self.state + np.random.normal(0, self.noise_std)
        return measurement
    
    def reset(self):
        self.state = 0.0
    
    def get_state(self):
        return self.state
