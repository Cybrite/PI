"""PI Controller implementation"""
import numpy as np


class PIController:
    """Proportional-Integral Controller"""
    
    def __init__(self, kp, ki, dt=0.01):
        """
        Args:
            kp: Proportional gain
            ki: Integral gain
            dt: Time step (seconds)
        """
        self.kp = kp
        self.ki = ki
        self.dt = dt
        self.integral = 0.0
        
    def step(self, error, reset=False):
        """Calculate control output"""
        if reset:
            self.integral = 0.0
        
        self.integral += error * self.dt
        output = self.kp * error + self.ki * self.integral
        return output
    
    def reset(self):
        """Reset controller state"""
        self.integral = 0.0
    
    def set_parameters(self, kp, ki):
        """Update controller gains"""
        self.kp = kp
        self.ki = ki
