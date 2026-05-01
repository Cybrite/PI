"""Test script to verify project setup"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

def main():
    print("=" * 70)
    print("PI CONTROLLER OPTIMIZATION - SETUP VERIFICATION")
    print("=" * 70)
    
    tests_passed = 0
    tests_total = 0
    
    # Test 1: Import core libraries
    print("\n[1] Checking core libraries...")
    libraries = ['numpy', 'scipy', 'matplotlib', 'pandas']
    for lib in libraries:
        tests_total += 1
        try:
            __import__(lib)
            print(f"  ✓ {lib}")
            tests_passed += 1
        except ImportError:
            print(f"  ✗ {lib} - NOT FOUND")
    
    # Test 2: Import project modules
    print("\n[2] Checking project modules...")
    try:
        tests_total += 1
        from src.controllers import PIController
        print(f"  ✓ PIController")
        tests_passed += 1
    except ImportError as e:
        print(f"  ✗ PIController: {e}")
    
    try:
        tests_total += 1
        from src.systems import FirstOrderPlant
        print(f"  ✓ FirstOrderPlant")
        tests_passed += 1
    except ImportError as e:
        print(f"  ✗ FirstOrderPlant: {e}")
    
    try:
        tests_total += 1
        from src.optimizer_nr import NewtonRaphsonOptimizer
        from src.optimizer_de import DifferentialEvolutionOptimizer
        from src.optimizer_rl import RLOptimizer
        print(f"  ✓ All optimizers")
        tests_passed += 1
    except ImportError as e:
        print(f"  ✗ Optimizers: {e}")
    
    # Test 3: Basic functionality
    print("\n[3] Testing basic functionality...")
    try:
        tests_total += 1
        from src.controllers import PIController
        from src.systems import FirstOrderPlant
        from src.utils import run_simulation, calculate_metrics
        
        controller = PIController(kp=0.5, ki=0.1, dt=0.01)
        plant = FirstOrderPlant(a=1.0, b=1.0, dt=0.01)
        sim = run_simulation(controller, plant, 1.0, 100, 0.01)
        metrics = calculate_metrics(sim)
        
        print(f"  ✓ Simulation test passed (ISE={metrics['ISE']:.4f})")
        tests_passed += 1
    except Exception as e:
        print(f"  ✗ Simulation failed: {e}")
    
    # Summary
    print("\n" + "=" * 70)
    print(f"Results: {tests_passed}/{tests_total} tests passed")
    
    if tests_passed == tests_total:
        print("\n✓ Setup is complete! Ready to run:")
        print("  python run_optimization.py")
        return 0
    else:
        print("\n✗ Setup incomplete. Install dependencies:")
        print("  pip install -r requirements.txt")
        return 1

if __name__ == "__main__":
    sys.exit(main())
