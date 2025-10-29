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

def weno5_reconstruct(u, a, r):
    """
    WENO5 reconstruction for the flux evaluation
    """
    # For the advection equation: du/dt + a*du/dx = 0
    # We use the smooth reconstruction
    
    # Constants for WENO5 
    eps = 1e-6
    
    # Pre-allocate result array
    f_recon = np.zeros_like(u)
    
    # For each cell center, reconstruct the right-biased flux
    for i in range(2, len(u)-2):
        # Smoothness indicators for the three substencils
        v = u[i-2:i+3]  # u_{i-2}, u_{i-1}, u_i, u_{i+1}, u_{i+2}
        
        # Smoothness indicators
        s1 = (13.0/12.0) * (v[0] - 2*v[1] + v[2])**2 + (1.0/4.0) * (v[0] - 4*v[1] + 3*v[2])**2
        s2 = (13.0/12.0) * (v[1] - 2*v[2] + v[3])**2 + (1.0/4.0) * (v[1] - v[3])**2
        s3 = (13.0/12.0) * (v[2] - 2*v[3] + v[4])**2 + (1.0/4.0) * (3*v[2] - 4*v[3] + v[4])**2
        
        # Linear weights (optimal weights)
        g1 = 1.0/10.0
        g2 = 6.0/10.0
        g3 = 3.0/10.0
        
        # Nonlinear weights
        a1 = g1 / (eps + s1)**2
        a2 = g2 / (eps + s2)**2
        a3 = g3 / (eps + s3)**2
        
        w1 = a1 / (a1 + a2 + a3)
        w2 = a2 / (a1 + a2 + a3)
        w3 = a3 / (a1 + a2 + a3)
        
        # Reconstruction on each substencil
        f1 = (2*v[0] - 7*v[1] + 11*v[2]) / 6.0
        f2 = (-v[1] + 5*v[2] + 2*v[3]) / 6.0
        f3 = (2*v[2] + 5*v[3] - v[4]) / 6.0
        
        # Final WENO reconstruction
        f_recon[i] = w1*f1 + w2*f2 + w3*f3
    
    # Handle boundaries with lower order reconstruction
    # For simplicity, we'll use a lower-order scheme near boundaries
    
    # Left boundary
    f_recon[0] = u[0]  # Simplified - in practice use lower-order reconstruction
    f_recon[1] = u[1]
    
    # Right boundary  
    f_recon[-1] = u[-1]
    f_recon[-2] = u[-2]
    
    return f_recon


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
    # Properly loop through indices that map back to the original u array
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
        # Map the extended index back to the original array index
        orig_idx = i - 3
        if orig_idx < len(f_recon):  # Safety check to prevent index out of bounds
            f_recon[orig_idx] = w0*f0 + w1*f1 + w2*f2  # Store in original array position
    
    return f_recon


def weno5_rk3(u, dx, dt, a):
    """
    WENO5 scheme with 3rd order Runge-Kutta time integration
    """
    r = a * dt / dx
    
    # For positive a, we use upwind (left-biased) reconstruction
    if a > 0:
        # Calculate reconstructed values at cell interfaces using WENO5
        u_plus = weno5_flux_evaluation(u, dx, a)
        
        # For the conservative finite difference scheme
        # du_i/dt = -(f_{i+1/2} - f_{i-1/2})/dx where f = a*u is the flux
        flux_diff = np.zeros_like(u)
        for i in range(len(u)):
            # Compute fluxes at interfaces
            f_plus = a * u_plus[i]  # flux at i+1/2
            f_minus = a * u_plus[(i-1) % len(u)]  # flux at i-1/2 with periodic BC
            
            # Conservative difference
            flux_diff[i] = -(f_plus - f_minus) / dx
            
        # Forward Euler update
        u_new = u + dt * flux_diff
        
    else:
        # For negative a, use a right-biased reconstruction
        # For simplicity, reuse the positive a approach but adjust the sign
        # Create extended array for WENO reconstruction
        u_ext = np.pad(u, (3, 3), mode='wrap')  # periodic boundary conditions
        
        eps = 1e-6
        u_recon_plus = np.zeros_like(u)  # u_{i+1/2} reconstruction (right-biased)
        
        # Reconstruct u at i+1/2 interfaces (right-biased)
        for i in range(3, len(u_ext)-2):
            idx = i - 3  # corresponding index in original array
            if idx >= len(u):  # Safety check
                break
                
            # Get the 5-point stencil for WENO
            v = u_ext[i-2:i+3]  # u_{i-2}, u_{i-1}, u_i, u_{i+1}, u_{i+2}
            
            # Smoothness indicators for the three substencils
            s0 = (13.0/12.0) * (v[0] - 2*v[1] + v[2])**2 + (1.0/4.0) * (v[0] - 4*v[1] + 3*v[2])**2
            s1 = (13.0/12.0) * (v[1] - 2*v[2] + v[3])**2 + (1.0/4.0) * (v[1] - v[3])**2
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
            f0 = (2*v[0] - 7*v[1] + 11*v[2]) / 6.0  # low-order approximation on substencil 0
            f1 = (-v[1] + 5*v[2] + 2*v[3]) / 6.0    # low-order approximation on substencil 1
            f2 = (2*v[2] + 5*v[3] - v[4]) / 6.0     # low-order approximation on substencil 2
            
            # Final WENO reconstruction
            u_recon_plus[idx] = w0*f0 + w1*f1 + w2*f2  # Store in original array position
        
        # For the conservative finite difference scheme (for negative a)
        flux_diff = np.zeros_like(u)
        for i in range(len(u)):
            # Compute fluxes at interfaces (for negative a)
            f_plus = a * u_recon_plus[i]  # flux at i+1/2
            f_minus = a * u_recon_plus[(i-1) % len(u)]  # flux at i-1/2 with periodic BC
            
            # Conservative difference
            flux_diff[i] = -(f_plus - f_minus) / dx
            
        # Forward Euler update
        u_new = u + dt * flux_diff
    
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

# Main solver function
def solve_hyperbolic():
    # Parameters
    a = 0.2
    t_final = 1.0
    x_left, x_right = 0.0, 1.0
    nx = 100  # number of grid points
    cfl = 0.4  # CFL number (changed from 0.004 to 0.4 for better stability)
    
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
        
        # Update for WENO5+RK3 - Use the WENO5 spatial discretization with RK3 time integration
        # Define a function that represents the spatial operator for WENO5 
        def weno5_spatial_operator(u, dx, dt, a):
            # One step of WENO5 to calculate the time derivative
            u_next = weno5_rk3(u, dx, dt, a)  # This is a forward Euler step
            # Return the time derivative approximation
            return (u_next - u) / dt
        
        # Apply the RK3 time stepping to the WENO5 spatial discretization
        u_weno = rk3_step(u_weno, dx, dt, a, weno5_spatial_operator)
    
    return x, u_init, u_exact, u_upwind, u_lw, u_tvd, u_weno



if __name__ == "__main__":
    x, u_init, u_exact, u_upwind, u_lw, u_tvd, u_weno = solve_hyperbolic()
    
    # Plotting
    plt.figure(figsize=(14, 8))
    plt.plot(x, u_init, label='Initial Condition', linestyle='--', color='black', linewidth=1)
    plt.plot(x, u_exact, label='Exact Solution', linewidth=2, color='red')
    plt.plot(x, u_upwind, label='1st Order Upwind', linewidth=1.5, marker='o', markersize=4, markevery=5)
    plt.plot(x, u_lw, label='Lax-Wendroff', linewidth=1.5, marker='s', markersize=4, markevery=5)
    plt.plot(x, u_tvd, label='TVD Scheme', linewidth=1.5, marker='^', markersize=4, markevery=5)
    plt.plot(x, u_weno, label='WENO5+RK3', linewidth=1.5, marker='d', markersize=4, markevery=5)
    
    plt.xlabel('x')
    plt.ylabel('u(x, t)')
    plt.title('Comparison of Numerical Schemes for 1D Hyperbolic Equation\na=0.2, t=1.0, CFL=0.4, nx=100')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save the plot to a file instead of showing it
    plt.savefig('hyperbolic_comparison.png', dpi=300, bbox_inches='tight')
    print("Plot saved as hyperbolic_comparison.png")
    plt.close()  # Close the figure to free memory