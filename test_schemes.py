import numpy as np
import matplotlib.pyplot as plt
from hyperbolic_solver import *

def test_schemes():
    """
    Test each numerical scheme individually to verify correctness
    """
    print("Testing individual numerical schemes...")
    
    # Test parameters
    a = 0.2
    t_final = 0.5  # shorter time for testing
    x_left, x_right = 0.0, 1.0
    nx = 100
    cfl = 0.4
    
    dx = (x_right - x_left) / nx
    dt = cfl * dx / abs(a)
    
    # Create grid
    x = np.linspace(x_left, x_right, nx)
    
    # Initial condition
    u_init = initial_condition(x)
    
    print(f"Grid: nx={nx}, dx={dx:.6f}, dt={dt:.6f}, CFL={cfl}")
    
    # Test each scheme individually with one time step
    print("\n1. Testing 1st Order Upwind Scheme...")
    u_up = np.copy(u_init)
    u_up = upwind_1st_order(u_up, dx, dt, a)
    print(f"   Initial sum: {np.sum(u_init):.6f}, After upwind: {np.sum(u_up):.6f}")
    
    print("\n2. Testing Lax-Wendroff Scheme...")
    u_lw = np.copy(u_init)
    u_lw = lax_wendroff(u_lw, dx, dt, a)
    print(f"   Initial sum: {np.sum(u_init):.6f}, After Lax-Wendroff: {np.sum(u_lw):.6f}")
    
    print("\n3. Testing TVD Scheme...")
    u_tvd = np.copy(u_init)
    u_tvd = tvd_minmod(u_tvd, dx, dt, a)
    print(f"   Initial sum: {np.sum(u_init):.6f}, After TVD: {np.sum(u_tvd):.6f}")
    
    print("\n4. Testing WENO5 Scheme...")
    u_weno = np.copy(u_init)
    u_weno = weno5_rk3(u_weno, dx, dt, a)
    print(f"   Initial sum: {np.sum(u_init):.6f}, After WENO5: {np.sum(u_weno):.6f}")
    
    # Additional test: Run the full system for a simple case
    print("\n5. Running full comparison test...")
    
    # Run longer simulation to see behavior
    nt = int(0.5 / dt)  # Run for 0.5 seconds
    
    # Reset initial condition
    u_up, u_lw, u_tvd, u_weno = np.copy(u_init), np.copy(u_init), np.copy(u_init), np.copy(u_init)
    
    for n in range(nt):
        u_up = upwind_1st_order(u_up, dx, dt, a)
        u_lw = lax_wendroff(u_lw, dx, dt, a)
        u_tvd = tvd_minmod(u_tvd, dx, dt, a)
        u_weno = weno5_rk3(u_weno, dx, dt, a)
    
    # Compare with exact solution at t=0.5
    u_exact_half = exact_solution(x, 0.5, a)
    
    print(f"\nErrors at t=0.5:")
    print(f"   Upwind L1 error: {np.mean(np.abs(u_exact_half - u_up)):.8f}")
    print(f"   Lax-Wendroff L1 error: {np.mean(np.abs(u_exact_half - u_lw)):.8f}")
    print(f"   TVD L1 error: {np.mean(np.abs(u_exact_half - u_tvd)):.8f}")
    print(f"   WENO5 L1 error: {np.mean(np.abs(u_exact_half - u_weno)):.8f}")
    
    # Plot the results
    plt.figure(figsize=(14, 8))
    plt.plot(x, u_init, label='Initial Condition', linestyle='--', color='black', linewidth=1)
    plt.plot(x, u_exact_half, label='Exact Solution (t=0.5)', linewidth=2, color='red')
    plt.plot(x, u_up, label='1st Order Upwind', linewidth=1.5)
    plt.plot(x, u_lw, label='Lax-Wendroff', linewidth=1.5)
    plt.plot(x, u_tvd, label='TVD Scheme', linewidth=1.5)
    plt.plot(x, u_weno, label='WENO5', linewidth=1.5)
    
    plt.xlabel('x')
    plt.ylabel('u(x, t)')
    plt.title('Validation of Numerical Schemes at t=0.5\na=0.2, CFL=0.4, nx=100')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig('scheme_validation.png', dpi=300, bbox_inches='tight')
    print("Validation plot saved as scheme_validation.png")
    plt.close()

def test_conservation():
    """
    Test if schemes preserve certain properties like total mass
    """
    print("\nTesting conservation properties...")
    
    # Simple test with constant initial condition
    a = 0.2
    x = np.linspace(0, 1, 100)
    u_init = np.ones_like(x) * 2.0  # constant initial condition
    
    dx = x[1] - x[0]
    dt = 0.4 * dx / abs(a)
    
    # Test each scheme
    schemes = [
        ("Upwind", lambda u: upwind_1st_order(u, dx, dt, a)),
        ("Lax-Wendroff", lambda u: lax_wendroff(u, dx, dt, a)),
        ("TVD", lambda u: tvd_minmod(u, dx, dt, a)),
        ("WENO5", lambda u: weno5_rk3(u, dx, dt, a))
    ]
    
    for name, scheme in schemes:
        u_test = np.copy(u_init)
        u_test = scheme(u_test)
        print(f"   {name}: Initial mean={np.mean(u_init):.6f}, Final mean={np.mean(u_test):.6f}")

def test_stability():
    """
    Test stability with different CFL numbers
    """
    print("\nTesting stability with different CFL numbers...")
    
    a = 0.2
    x = np.linspace(0, 1, 50)
    u_init = initial_condition(x)
    
    dx = x[1] - x[0]
    
    cfl_values = [0.1, 0.4, 0.8, 1.0]
    schemes = ["upwind", "lax_wendroff", "tvd", "weno5"]
    
    for cfl in cfl_values:
        dt = cfl * dx / abs(a)
        print(f"\n   CFL = {cfl}")
        
        # Test each scheme
        u_up = np.copy(u_init)
        u_lw = np.copy(u_init)
        u_tvd = np.copy(u_init)
        u_weno = np.copy(u_init)
        
        max_iter = 10
        try:
            for n in range(max_iter):
                u_up = upwind_1st_order(u_up, dx, dt, a)
                u_lw = lax_wendroff(u_lw, dx, dt, a)
                u_tvd = tvd_minmod(u_tvd, dx, dt, a)
                u_weno = weno5_rk3(u_weno, dx, dt, a)
            
            # Check if solution has reasonable values (not NaN or huge)
            all_finite = all([
                np.all(np.isfinite(u_up)),
                np.all(np.isfinite(u_lw)), 
                np.all(np.isfinite(u_tvd)),
                np.all(np.isfinite(u_weno))
            ])
            
            if all_finite:
                print(f"      All schemes stable: max values - Upwind: {np.max(np.abs(u_up)):.2e}, "
                      f"LW: {np.max(np.abs(u_lw)):.2e}, TVD: {np.max(np.abs(u_tvd)):.2e}, "
                      f"WENO5: {np.max(np.abs(u_weno)):.2e}")
            else:
                print(f"      At least one scheme unstable at CFL={cfl}")
                
        except Exception as e:
            print(f"      Error at CFL={cfl}: {e}")

if __name__ == "__main__":
    test_schemes()
    test_conservation()
    test_stability()
    print("\nValidation tests completed!")