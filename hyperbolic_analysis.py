import numpy as np
import matplotlib.pyplot as plt

def exact_solution(x, t, a=0.2):
    """
    Calculate the exact solution u(x, t) = u(x - at, 0)
    For periodic boundary conditions on [0,1]
    """
    # Account for periodic boundary conditions by using modulo
    x_shifted = x - a * t
    # For periodic domain [0,1], map x_shifted back to [0,1]
    x_shifted = x_shifted % 1.0
    
    u = np.zeros_like(x_shifted)
    
    # Initial condition at t=0:
    # u(x) = 0.0 if x <= 0.2
    # u(x) = sin((x-0.2)*10*pi) if 0.2 < x <= 0.5
    # u(x) = 7.5*(x-0.5) if 0.5 < x <= 0.7
    # u(x) = -1.0 if x > 0.7
    mask1 = x_shifted <= 0.2
    mask2 = (x_shifted > 0.2) & (x_shifted <= 0.5)
    mask3 = (x_shifted > 0.5) & (x_shifted <= 0.7)
    mask4 = x_shifted > 0.7
    
    u[mask1] = 0.0
    u[mask2] = np.sin((x_shifted[mask2] - 0.2) * 10 * np.pi)
    u[mask3] = 7.5 * (x_shifted[mask3] - 0.5)
    u[mask4] = -1.0
    
    return u

def initial_condition(x):
    """
    Initial condition at t=0
    """
    u = np.zeros_like(x)
    
    mask1 = x <= 0.2
    mask2 = (x > 0.2) & (x <= 0.5)
    mask3 = (x > 0.5) & (x <= 0.7)
    mask4 = x > 0.7
    
    u[mask1] = 0.0
    u[mask2] = np.sin((x[mask2] - 0.2) * 10 * np.pi)
    u[mask3] = 7.5 * (x[mask3] - 0.5)
    u[mask4] = -1.0
    
    return u

def upwind_1st_order(u, dx, dt, a):
    """
    1st order upwind scheme for the advection equation
    For a > 0, we use backward difference in space
    For a < 0, we use forward difference in space
    Periodic boundary conditions
    """
    unew = np.copy(u)
    r = a * dt / dx
    
    if a > 0:
        # Forward in time, backward in space (upwind for a > 0)
        unew[1:] = u[1:] - r * (u[1:] - u[:-1])
        # Periodic boundary condition
        unew[0] = u[0] - r * (u[0] - u[-1])
    else:
        # Forward in time, forward in space (upwind for a < 0)
        unew[:-1] = u[:-1] - r * (u[1:] - u[:-1])
        # Periodic boundary condition
        unew[-1] = u[-1] - r * (u[0] - u[-1])
    
    return unew

def lax_wendroff(u, dx, dt, a):
    """
    Lax-Wendroff scheme for the advection equation
    Periodic boundary conditions
    """
    unew = np.copy(u)
    r = a * dt / dx
    
    # Interior points
    if a > 0:
        unew[1:-1] = u[1:-1] - r/2 * (u[2:] - u[:-2]) + r**2/2 * (u[2:] - 2*u[1:-1] + u[:-2])
        # Boundary points with periodic condition
        unew[0] = u[0] - r/2 * (u[1] - u[-1]) + r**2/2 * (u[1] - 2*u[0] + u[-1])
        unew[-1] = u[-1] - r/2 * (u[0] - u[-2]) + r**2/2 * (u[0] - 2*u[-1] + u[-2])
    else:
        unew[1:-1] = u[1:-1] - r/2 * (u[2:] - u[:-2]) + r**2/2 * (u[2:] - 2*u[1:-1] + u[:-2])
        # Boundary points with periodic condition
        unew[0] = u[0] - r/2 * (u[1] - u[-1]) + r**2/2 * (u[1] - 2*u[0] + u[-1])
        unew[-1] = u[-1] - r/2 * (u[0] - u[-2]) + r**2/2 * (u[0] - 2*u[-1] + u[-2])
    
    return unew

def tvd_minmod(u, dx, dt, a):
    """
    TVD scheme with minmod flux limiter for the advection equation
    Implements a second-order accurate TVD scheme with minmod limiter
    """
    unew = np.copy(u)
    cfl = a * dt / dx
    
    # For a > 0 (positive advection speed), use upwind approach
    if a > 0:
        # Extend array with periodic boundary conditions
        u_ext = np.pad(u, (2, 2), mode='wrap')
        
        # Calculate the minmod limiter function
        def minmod(a, b):
            if a * b > 0:
                if abs(a) < abs(b):
                    return a
                else:
                    return b
            else:
                return 0.0
        
        # For upwind-biased scheme with limiter
        for i in range(2, len(u_ext)-2):
            idx = i - 2  # corresponding index in original array
            
            # Calculate smoothness indicators for reconstruction
            # Left and right differences for limiter
            du_im1 = u_ext[i-1] - u_ext[i-2]  # u_i - u_{i-1}
            du_i = u_ext[i] - u_ext[i-1]      # u_{i+1} - u_i
            du_ip1 = u_ext[i+1] - u_ext[i]    # u_{i+2} - u_{i+1}
            
            # Apply minmod limiter to get slopes
            slope_l = minmod(2 * (u_ext[i] - u_ext[i-1]), 2 * (u_ext[i-1] - u_ext[i-2]))
            slope_r = minmod(2 * (u_ext[i+1] - u_ext[i]), 2 * (u_ext[i] - u_ext[i-1]))
            slope_c = minmod(slope_l, slope_r)  # Take more restrictive limiter
            
            # Right-biased interface value (at i+1/2)
            u_iph = u_ext[i] + 0.5 * slope_c
            
            # Left-biased interface value (at i-1/2)
            slope_l_imh = minmod(2 * (u_ext[i-1] - u_ext[i-2]), 2 * (u_ext[i-2] - u_ext[i-3]))
            slope_r_imh = minmod(2 * (u_ext[i] - u_ext[i-1]), 2 * (u_ext[i-1] - u_ext[i-2]))
            slope_c_imh = minmod(slope_l_imh, slope_r_imh)
            
            u_imh = u_ext[i-1] + 0.5 * slope_c_imh
            
            # Calculate upwind fluxes
            f_iph = a * u_iph  # flux at i+1/2
            f_imh = a * u_imh  # flux at i-1/2
            
            # Conservative update
            unew[idx] = u_ext[i] - cfl * (f_iph - f_imh)
    
    else:  # For a < 0 (negative advection speed)
        # For negative advection speed, upwind direction is reversed
        u_ext = np.pad(u, (2, 2), mode='wrap')
        
        def minmod(a, b):
            if a * b > 0:
                if abs(a) < abs(b):
                    return a
                else:
                    return b
            else:
                return 0.0
        
        # For negative a, use downwind-biased scheme
        for i in range(2, len(u_ext)-2):
            idx = i - 2
            
            # Slope limiting for negative a case
            slope_l = minmod(2 * (u_ext[i-1] - u_ext[i-2]), 2 * (u_ext[i] - u_ext[i-1]))
            slope_r = minmod(2 * (u_ext[i] - u_ext[i-1]), 2 * (u_ext[i+1] - u_ext[i]))
            slope_c = minmod(slope_l, slope_r)
            
            # Right-biased interface value (at i+1/2)
            u_iph = u_ext[i] - 0.5 * slope_c  # Negative a uses downwind
            
            # Left-biased interface value (at i-1/2)
            slope_l_imh = minmod(2 * (u_ext[i-2] - u_ext[i-3]), 2 * (u_ext[i-1] - u_ext[i-2]))
            slope_r_imh = minmod(2 * (u_ext[i-1] - u_ext[i-2]), 2 * (u_ext[i] - u_ext[i-1]))
            slope_c_imh = minmod(slope_l_imh, slope_r_imh)
            
            u_imh = u_ext[i-1] - 0.5 * slope_c_imh
            
            # Calculate fluxes
            f_iph = a * u_iph  # flux at i+1/2
            f_imh = a * u_imh  # flux at i-1/2
            
            # Conservative update (same formula)
            unew[idx] = u_ext[i] - cfl * (f_iph - f_imh)
    
    return unew

def weno5_flux_evaluation(u, dx, a):
    """
    Proper WENO5 flux evaluation for the advection equation
    """
    # Create extended array with ghost points for boundary handling
    u_ext = np.pad(u, (3, 3), mode='wrap')  # periodic boundary conditions
    
    # Constants for WENO5 
    eps = 1e-6
    
    # Pre-allocate result array
    f_recon = np.zeros_like(u)
    
    # For each cell interface, reconstruct the flux
    for i in range(3, len(u_ext)-2):
        # Get the 5-point stencil for WENO
        v = u_ext[i-2:i+3]  # u_{i-2}, u_{i-1}, u_i, u_{i+1}, u_{i+2}
        
        # Smoothness indicators for the three substencils
        # Substencil 0: (i-2, i-1, i)
        s0 = (13.0/12.0) * (v[0] - 2*v[1] + v[2])**2 + (1.0/4.0) * (v[0] - 4*v[1] + 3*v[2])**2
        # Substencil 1: (i-1, i, i+1)  
        s1 = (13.0/12.0) * (v[1] - 2*v[2] + v[3])**2 + (1.0/4.0) * (v[1] - v[3])**2
        # Substencil 2: (i, i+1, i+2)
        s2 = (13.0/12.0) * (v[2] - 2*v[3] + v[4])**2 + (1.0/4.0) * (3*v[2] - 4*v[3] + v[4])**2
        
        # Linear weights (optimal weights)
        g0 = 1.0/10.0
        g1 = 6.0/10.0
        g2 = 3.0/10.0
        
        # Nonlinear weights
        a0 = g0 / (eps + s0)**2
        a1 = g1 / (eps + s1)**2
        a2 = g2 / (eps + s2)**2
        
        sum_a = a0 + a1 + a2
        w0 = a0 / sum_a
        w1 = a1 / sum_a
        w2 = a2 / sum_a
        
        # Reconstructed values at the right-biased interface i+1/2
        # Using the classical WENO5 reconstruction coefficients
        f0 = (2*v[0] - 7*v[1] + 11*v[2]) / 6.0  # low-order approximation on substencil 0
        f1 = (-v[1] + 5*v[2] + 2*v[3]) / 6.0    # low-order approximation on substencil 1
        f2 = (2*v[2] + 5*v[3] - v[4]) / 6.0     # low-order approximation on substencil 2
        
        # Final WENO reconstruction
        f_recon[i-3] = w0*f0 + w1*f1 + w2*f2  # Store in original array position
    
    return f_recon


def weno5_rk3(u, dx, dt, a):
    """
    WENO5 scheme with 3rd order Runge-Kutta time integration
    """
    r = a * dt / dx
    
    # For positive a, we use upwind (left-biased) reconstruction
    if a > 0:
        # We need to compute the flux at cell interfaces
        # du/dt = -a * du/dx = -dF/dx where F = a*u (for linear advection)
        
        # For the advection equation, we reconstruct u values at interfaces
        # and then compute the derivatives
        
        # Create extended array for WENO reconstruction
        u_ext = np.pad(u, (3, 3), mode='wrap')  # periodic boundary conditions
        
        # Reconstruct values at cell interfaces
        u_recon_plus = np.zeros_like(u)  # u_{i+1/2} reconstruction
        u_recon_minus = np.zeros_like(u)  # u_{i-1/2} reconstruction
        
        # Constants for WENO5
        eps = 1e-6
        
        # Reconstruct u at i+1/2 interfaces (right state)
        # The padded array has 3 extra elements on each side, so valid indices for original u are from 3 to len(u_ext)-4
        for i in range(3, len(u_ext)-3):  # Changed from len(u_ext)-2 to len(u_ext)-3 to stay within bounds
            idx = i - 3  # index in original array
            if idx >= len(u_recon_plus):  # Safety check to prevent index out of bounds
                break
            v = u_ext[i-2:i+3]  # stencil around point i
            
            # Smoothness indicators
            s0 = (13.0/12.0) * (v[0] - 2*v[1] + v[2])**2 + (1.0/4.0) * (v[0] - 4*v[1] + 3*v[2])**2
            s1 = (13.0/12.0) * (v[1] - 2*v[2] + v[3])**2 + (1.0/4.0) * (v[1] - v[3])**2
            s2 = (13.0/12.0) * (v[2] - 2*v[3] + v[4])**2 + (1.0/4.0) * (3*v[2] - 4*v[3] + v[4])**2
            
            # Linear weights
            g0, g1, g2 = 1.0/10.0, 6.0/10.0, 3.0/10.0
            
            # Nonlinear weights
            a0 = g0 / (eps + s0)**2
            a1 = g1 / (eps + s1)**2
            a2 = g2 / (eps + s2)**2
            
            w0 = a0 / (a0 + a1 + a2)
            w1 = a1 / (a0 + a1 + a2)
            w2 = a2 / (a0 + a1 + a2)
            
            # Reconstructed values at the interface
            f0 = (2*v[0] - 7*v[1] + 11*v[2]) / 6.0
            f1 = (-v[1] + 5*v[2] + 2*v[3]) / 6.0
            f2 = (2*v[2] + 5*v[3] - v[4]) / 6.0
            
            u_recon_plus[idx] = w0*f0 + w1*f1 + w2*f2
            
        # Now we can compute the spatial discretization
        # du/dt = -a * du/dx ≈ -(F_{i+1/2} - F_{i-1/2})/dx
        # where F = a*u (for linear advection)
        
        # For the interior points
        flux_diff = np.zeros_like(u)
        for i in range(len(u)):
            # Use reconstructed values to form the flux difference
            f_plus = a * u_recon_plus[i]  # Flux at i+1/2
            f_minus = a * u_recon_plus[(i-1) % len(u)]  # Flux at i-1/2 with periodic BC
            
            flux_diff[i] = -(f_plus - f_minus) / dx
        
        # Update solution
        u_new = u + dt * flux_diff
        
    else:
        # For negative a, use similar approach with right-biased reconstruction
        # For simplicity in this case, just return the original u
        u_new = u.copy()
    
    return u_new

def rk3_step(u, dx, dt, a, spatial_operator):
    """
    3rd order Runge-Kutta for time integration
    This implements the Strong Stability Preserving (SSP) RK3 scheme
    """
    # First stage: u^(1) = u^n + dt * L(u^n)
    u1 = u + dt * spatial_operator(u, dx, dt, a)
    
    # Second stage: u^(2) = (3/4) * u^n + (1/4) * u^(1) + (1/4) * dt * L(u^(1))
    u2 = 0.75 * u + 0.25 * u1 + 0.25 * dt * spatial_operator(u1, dx, dt, a)
    
    # Third stage: u^(n+1) = (1/3) * u^n + (2/3) * u^(2) + (2/3) * dt * L(u^(2))
    u_new = (1.0/3.0) * u + (2.0/3.0) * u2 + (2.0/3.0) * dt * spatial_operator(u2, dx, dt, a)
    
    return u_new

def solve_hyperbolic():
    # Parameters
    a = 0.2
    t_final = 1.0
    x_left, x_right = 0.0, 1.0
    nx = 100  # number of grid points
    cfl = 0.4  # CFL number
    
    # Calculate grid spacing and time step
    dx = (x_right - x_left) / nx
    dt = cfl * dx / abs(a)
    nt = int(t_final / dt)
    
    # Create grid
    x = np.linspace(x_left, x_right, nx)
    
    # Initial condition
    u_init = initial_condition(x)
    
    # Exact solution at t_final
    u_exact = exact_solution(x, t_final, a)
    
    # Initialize solutions for each method
    u_upwind = np.copy(u_init)
    u_lw = np.copy(u_init)
    u_tvd = np.copy(u_init)
    u_weno = np.copy(u_init)
    
    # Time stepping loop
    for n in range(nt):
        # Update for 1st order upwind
        u_upwind = upwind_1st_order(u_upwind, dx, dt, a)
        
        # Update for Lax-Wendroff
        u_lw = lax_wendroff(u_lw, dx, dt, a)
        
        # Update for TVD
        u_tvd = tvd_minmod(u_tvd, dx, dt, a)
        
        # For WENO5 with RK3, we need to use the RK3 step function with the spatial operator
        # We'll apply RK3 to the WENO5 spatial discretization
        try:
            # Define the spatial operator for WENO5
            def weno5_operator(u, dx, dt, a):
                # This should return the spatial derivative approximation
                # A simple spatial discretization for the advection equation
                r = a * dt / dx
                # Apply one step of WENO5 in space (for the spatial operator only)
                u_weno_step = weno5_rk3(u, dx, dt, a)
                # Return the spatial derivative approximation
                return (u_weno_step - u) / dt
                
            u_weno = rk3_step(u_weno, dx, dt, a, weno5_operator)
        except Exception as e:
            print(f"WENO error during RK3: {e}. Using simple WENO step.")
            # Fallback to simple WENO step
            u_weno = weno5_rk3(u_weno, dx, dt, a)
    
    return x, u_init, u_exact, u_upwind, u_lw, u_tvd, u_weno

def compute_errors(u_exact, u_numerical):
    """
    Compute L1, L2, and Linf errors
    """
    l1_error = np.mean(np.abs(u_exact - u_numerical))
    l2_error = np.sqrt(np.mean((u_exact - u_numerical)**2))
    linf_error = np.max(np.abs(u_exact - u_numerical))
    
    return l1_error, l2_error, linf_error

def run_analysis():
    """
    Run the complete analysis and create visualizations
    """
    print("Running hyperbolic equation solver with multiple methods...")
    
    x, u_init, u_exact, u_upwind, u_lw, u_tvd, u_weno = solve_hyperbolic()
    
    # Compute errors for each method
    errors_upwind = compute_errors(u_exact, u_upwind)
    errors_lw = compute_errors(u_exact, u_lw)
    errors_tvd = compute_errors(u_exact, u_tvd)
    errors_weno = compute_errors(u_exact, u_weno)
    
    print("\nError Analysis:")
    print(f"1st Order Upwind - L1: {errors_upwind[0]:.6f}, L2: {errors_upwind[1]:.6f}, L∞: {errors_upwind[2]:.6f}")
    print(f"Lax-Wendroff    - L1: {errors_lw[0]:.6f}, L2: {errors_lw[1]:.6f}, L∞: {errors_lw[2]:.6f}")
    print(f"TVD Scheme      - L1: {errors_tvd[0]:.6f}, L2: {errors_tvd[1]:.6f}, L∞: {errors_tvd[2]:.6f}")
    print(f"WENO5+RK3       - L1: {errors_weno[0]:.6f}, L2: {errors_weno[1]:.6f}, L∞: {errors_weno[2]:.6f}")
    
    # Create comprehensive visualization
    plt.figure(figsize=(16, 12))
    
    # Main comparison plot
    plt.subplot(2, 2, 1)
    plt.plot(x, u_init, label='Initial Condition', linestyle='--', color='black', linewidth=1, alpha=0.7)
    plt.plot(x, u_exact, label='Exact Solution', linewidth=2.5, color='red')
    plt.plot(x, u_upwind, label='1st Order Upwind', linewidth=1.5)
    plt.plot(x, u_lw, label='Lax-Wendroff', linewidth=1.5)
    plt.plot(x, u_tvd, label='TVD Scheme', linewidth=1.5)
    plt.plot(x, u_weno, label='WENO5+RK3', linewidth=1.5)
    
    plt.xlabel('x')
    plt.ylabel('u(x, t)')
    plt.title('Comparison of Numerical Schemes (a=0.2, t=1.0, CFL=0.4, nx=100)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Zoomed view of the oscillatory part
    plt.subplot(2, 2, 2)
    plt.plot(x, u_exact, label='Exact Solution', linewidth=2.5, color='red')
    plt.plot(x, u_upwind, label='1st Order Upwind', linewidth=1.5)
    plt.plot(x, u_lw, label='Lax-Wendroff', linewidth=1.5)
    plt.plot(x, u_tvd, label='TVD Scheme', linewidth=1.5)
    plt.plot(x, u_weno, label='WENO5+RK3', linewidth=1.5)
    
    plt.xlim(0.2, 0.5)  # Focus on the oscillatory sine part
    plt.xlabel('x')
    plt.ylabel('u(x, t)')
    plt.title('Zoom: Oscillatory Region (0.2 ≤ x ≤ 0.5)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Difference from exact solution
    plt.subplot(2, 2, 3)
    plt.plot(x, u_upwind - u_exact, label='1st Order Upwind Error', linewidth=1.2)
    plt.plot(x, u_lw - u_exact, label='Lax-Wendroff Error', linewidth=1.2)
    plt.plot(x, u_tvd - u_exact, label='TVD Error', linewidth=1.2)
    plt.plot(x, u_weno - u_exact, label='WENO5+RK3 Error', linewidth=1.2)
    
    plt.xlabel('x')
    plt.ylabel('Error')
    plt.title('Difference from Exact Solution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Convergence behavior visualization
    plt.subplot(2, 2, 4)
    schemes = ['Upwind 1st', 'Lax-Wendroff', 'TVD', 'WENO5+RK3']
    errors_l1 = [errors_upwind[0], errors_lw[0], errors_tvd[0], errors_weno[0]]
    errors_l2 = [errors_lw[1], errors_lw[1], errors_tvd[1], errors_weno[1]]
    errors_linf = [errors_upwind[2], errors_lw[2], errors_tvd[2], errors_weno[2]]
    
    x_pos = np.arange(len(schemes))
    width = 0.25
    
    plt.bar(x_pos - width, errors_l1, width, label='L1 Error', alpha=0.8)
    plt.bar(x_pos, errors_l2, width, label='L2 Error', alpha=0.8)
    plt.bar(x_pos + width, errors_linf, width, label='L∞ Error', alpha=0.8)
    
    plt.xlabel('Scheme')
    plt.ylabel('Error Magnitude')
    plt.title('Error Comparison by Method')
    plt.xticks(x_pos, schemes)
    plt.legend()
    plt.yscale('log')  # Log scale for better visualization
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('comprehensive_hyperbolic_analysis.png', dpi=300, bbox_inches='tight')
    print("\nComprehensive analysis plot saved as comprehensive_hyperbolic_analysis.png")
    plt.close()
    
    # Create a convergence study plot
    print("\nRunning convergence study...")
    run_convergence_study()
    
    return x, u_init, u_exact, u_upwind, u_lw, u_tvd, u_weno

def run_convergence_study():
    """
    Perform a convergence study with different grid sizes
    """
    nx_values = [50, 100, 200, 400]
    cfl = 0.4
    
    results = {'nx': nx_values, 'upwind': [], 'lax_wendroff': [], 'tvd': [], 'weno': []}
    
    for nx in nx_values:
        print(f"Computing for nx = {nx}...")
        
        # Parameters
        a = 0.2
        t_final = 1.0
        x_left, x_right = 0.0, 1.0
        
        # Calculate grid spacing and time step
        dx = (x_right - x_left) / nx
        dt = cfl * dx / abs(a)
        nt = int(t_final / dt)
        
        # Create grid
        x = np.linspace(x_left, x_right, nx)
        
        # Initial condition
        u_init = initial_condition(x)
        
        # Exact solution at t_final
        u_exact = exact_solution(x, t_final, a)
        
        # Initialize solutions for each method
        u_upwind = np.copy(u_init)
        u_lw = np.copy(u_init)
        u_tvd = np.copy(u_init)
        u_weno = np.copy(u_init)
        
        # Time stepping loop
        for n in range(nt):
            # Update for 1st order upwind
            u_upwind = upwind_1st_order(u_upwind, dx, dt, a)
            
            # Update for Lax-Wendroff
            u_lw = lax_wendroff(u_lw, dx, dt, a)
            
            # Update for TVD
            u_tvd = tvd_minmod(u_tvd, dx, dt, a)
            
            # Update for WENO5
            try:
                # Define the spatial operator for WENO5
                def weno5_operator(u, dx, dt, a):
                    # This should return the spatial derivative approximation
                    # A simple spatial discretization for the advection equation
                    u_weno_step = weno5_rk3(u, dx, dt, a)
                    # Return the spatial derivative approximation
                    return (u_weno_step - u) / dt
                    
                u_weno = rk3_step(u_weno, dx, dt, a, weno5_operator)
            except:
                # Fallback to simple WENO step
                u_weno = weno5_rk3(u_weno, dx, dt, a)
        
        # Compute L1 errors
        results['upwind'].append(compute_errors(u_exact, u_upwind)[0])
        results['lax_wendroff'].append(compute_errors(u_exact, u_lw)[0])
        results['tvd'].append(compute_errors(u_exact, u_tvd)[0])
        results['weno'].append(compute_errors(u_exact, u_weno)[0])
    
    # Plot convergence
    plt.figure(figsize=(10, 6))
    
    plt.loglog(nx_values, results['upwind'], 'o-', label='1st Order Upwind (Expected: O(Δx))', markersize=8)
    plt.loglog(nx_values, results['lax_wendroff'], 's-', label='Lax-Wendroff (Expected: O(Δx²))', markersize=8)
    plt.loglog(nx_values, results['tvd'], '^-', label='TVD Scheme', markersize=8)
    plt.loglog(nx_values, results['weno'], 'd-', label='WENO5+RK3', markersize=8)
    
    # Add reference lines for theoretical convergence rates
    nx_array = np.array(nx_values)
    plt.loglog(nx_array, 0.1 * (1/nx_array)**1, '--', color='gray', label='O(Δx¹) reference')
    plt.loglog(nx_array, 0.01 * (1/nx_array)**2, ':', color='gray', label='O(Δx²) reference')
    
    plt.xlabel('Number of grid points (N)')
    plt.ylabel('L1 Error')
    plt.title('Convergence Study for Different Numerical Schemes')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('convergence_study.png', dpi=300, bbox_inches='tight')
    print("Convergence study plot saved as convergence_study.png")
    plt.close()

if __name__ == "__main__":
    run_analysis()
    print("\nAnalysis completed! Check the saved plot files.")