"""
Experiments regarding the performance of my implementation. 
 
- Spatial convergence
- Temporal convergence

NOTE: some of the items implemented in `galerkin.py` are repeated here. 

Author: Christian Lentz 
"""


import galerkin
from functools import partial


try:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax import jit
    HAS_JAX = True
except ImportError:
    HAS_JAX = False
    print("JAX not available -- falling back to NumPy. "
          "Everything still works; you just lose the jit.")
    
    
# reference element quadrature points and weights 
a = 0.44594849091189254 
b = 0.09157621351434554 
wa = 0.11169079483601721 
wb = 0.05497587183064945
points = jnp.array([ (a,a), (1-2*a,a), (a, 1-2*a), (b,b), (1-2*b, b), (b, 1-2*b) ])
weights = jnp.array([wa,wa,wa,wb,wb,wb])
    

@partial(jax.jit, static_argnames=("u_exact"))
def compute_squared_L2_error_at_fixed_time(nodes, u_numerical, u_exact, t):
    """
    Compute the L2 norm error at a fixed time for a given element. 

    Parameters
    ---------- 
    nodes : `jnp.ndarray` 
        An orderd list of physical coordinates for the P2 element. 
    u_numerical : `jnp.ndarray`
        The numerical solution at the nodes. 
    u_exact : callable
        The exact analytical solution. 
    t : float 
        A time to evaluate the exact solution. 
    """
    
    # reference quadrature points and weights
    xi = points[:, 0]
    eta = points[:, 1]

    # evaluate P2 basis functions at all quadrature points
    batch_basis = jax.vmap(galerkin.p2_basis)(xi, eta)
    
    # Jacobian 
    J = jnp.column_stack((
        nodes[1] - nodes[0],
        nodes[2] - nodes[0]
    ))
    detJ = jnp.linalg.det(J)

    # map reference quadrature points to physical coordinates
    physical_points = nodes[0] + points @ J.T

    # interpolate numerical solution at quadrature points
    uh = batch_basis @ u_numerical

    # evaluate exact solution at physical quadrature points
    uex = jax.vmap(lambda x: u_exact(x[0], x[1], t))(physical_points)

    # integrate over reference element
    error_squared = jnp.abs(detJ) * jnp.sum(weights * (uh - uex)**2)
    return error_squared


def L2_convergence(nodes_coordinates, u_numerical, u_exact, T): 
    """
    Compute a sequence of L2 errors to determine convergence behavior. 
    
    Parameters
    ---------- 
    
    nodes_coordinates : `jnp.ndarray`, shape (n_elements, 6, 2)
        A batch of physical coordinates of elements. 
    u_numerical : `jnp.ndarray`, shape (n_elements, 6)
        A batch of element-wise computed solutions. 
    u_exact : callable
        The exact analytical solution. 
    T : float 
        The time at which to assess error. 
    """
    
    # vectorize the L2 error function defined on elements 
    batch_L2 = jax.vmap(compute_squared_L2_error_at_fixed_time, in_axes=(0,0,None,None))

    # element-wise errors
    L2_squared_batch = batch_L2(nodes_coordinates, u_numerical, u_exact, T)
        
    # total error 
    return jnp.sqrt(jnp.sum(L2_squared_batch))


if __name__ == "__main__": 
    print()