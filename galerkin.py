"""
Uses a Galerkin FEM approach to discretize a scalar wave equation with constant wave 
speed. This file includes: 

- reference element quadrature 
- assembly of local element stiffness and element mass matrices
- load vector assembly

Note that we use triangular reference elements with P2 basis functions. 

It is assumed that the isomparametric map takes the reference element to triangular 
elements in 2D Euclidean space. For example, this means that our Jacobian matrices 
will be 2x2 and invertible.

For future improvement/generalization, adapt this to work in non-affine geometry. 

NOTE: this file was debugged with an AI assistant. 
    
Author: Christian Lentz
"""

import scipy as sp
import numpy as np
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

    
@jax.jit
def p2_basis(xi, eta):
    """
    Given a point `(xi, eta)` evaluate the P2 quadratic basis functionns. 
    
    Parameters
    ----------
    xi : float 
    eta : float 

    Returns
    ----------
    L : `jnp.ndarray`
        the values taken by the P2 quadratic basis functions at `(xi, eta)`
    """
    
    l1 = xi
    l2 = eta
    l3 = 1 - xi - eta
    return jnp.array([
        l1 * (2*l1 - 1),
        l2 * (2*l2 - 1),
        l3 * (2*l3 - 1),
        4*l2*l3,
        4*l3*l1,
        4*l1*l2
    ])
    
  
@jax.jit  
def p2_basis_gradients(xi, eta):
    """
    Given a point `(xi, eta)` evaluate the gradients of the P2 quadratic basis functionns. 
    
    Parameters
    ----------
    xi : float 
    eta : float 

    Returns
    ----------
    gradL : `jnp.ndarray`
        The values taken by the gradients of the P2 quadratic basis functions at `(xi, eta)`
    """
    
    l3 = 1 - xi - eta
    return jnp.array([
        [4*xi - 1, 0], 
        [0, 4*eta - 1], 
        [(-4*l3)+1, (-4*l3)+1], 
        [-4*eta, 4*(1 - xi - 2*eta)],
        [4*(1 - 2*xi - eta), -4*xi], 
        [4*eta, 4*xi]
    ])


@jax.jit
def element_stiffness(Jinv, detJ, c): 
    """
    Compute the local stiffness matrix for a given element.
    
    NOTE: since our elements are triangular and live in 2D Euclidean space, then each 
    is affine, meaning that the Jacobian of the associated isomparametric map is 
    constant on the element. Furthermore, we do not need to provide any points on the 
    element: we are mapping to quadrature over a reference element, and have already 
    defined the quadrature points in that setting. See the functions at the end of 
    this file for an example on how those were derived. 
    
    NOTE: this function is vectorized in `solve.py`.
    
    Parameters
    ---------- 
    Jinv : `jnp.ndarray`
        The inverse of the Jacobian of the isomparametric map. 
    detJ : float 
        The determinant of the Jacobian of the isoparametric map. 
    c : callable 
        Spatially varying wave speed. 
        
    Returns
    ---------- 
    K : `jnp.ndarray`, shape (6,6)
        The element stiffness. 
    """
    
    # vectorize gradient computations 
    vec_grads = jax.vmap(p2_basis_gradients)
    batch_grads = vec_grads(points[:,0], points[:,1])
    
    # initialize element stiffness matrix 
    K_loop = jnp.zeros((6,6))
    
    # define the looping logic to be accelerated in Jax 
    def loop_func(i, K_loop): 
        
        # gradients on the reference element 
        ref_grads = batch_grads[i]
            
        # transform to physical coordinetes (chain rule) 
        element_grads = ref_grads @ Jinv
            
        # perform the quadrature
        # NOTE: the outer product allows us to compute the whole matrix, rather than 2 x 2 chunks! 
        K_loop += jnp.abs(detJ) * weights[i] * c**2 * (element_grads @ element_grads.T)
        
        return K_loop
    
    # return
    K = jax.lax.fori_loop(0, 6, loop_func, K_loop)
    return K


@jax.jit
def element_mass(detJ): 
    """
    Given the nodes of a triangular element, compute the local mass matrix. 
    
    NOTE: this function is vectorized in `solve.py`.
        
    Parameters
    ---------- 
    detJ : float 
        The determinant of the Jacobian of the isoparametric map.  
            
    Returns
    ---------- 
    M : `jnp.ndarray`, shape (6,6)
        The element mass matrix.
    """
    
    # vectorize basis computations 
    vec_basis = jax.vmap(p2_basis)
    batch_basis = vec_basis(points[:,0], points[:,1])

    # initialize element mass matrix 
    M_loop = jnp.zeros((6,6))
        
    # define looping logic to be accelerated in Jax 
    def loop_func(i, M_loop): 
            
        # basis on the reference element 
        ref_basis = batch_basis[i]
                    
        # perform the quadrature
        # NOTE: the outer product allows us to compute the whole matrix, rather than 2 x 2 chunks! 
        M_loop += jnp.abs(detJ) * weights[i] * (ref_basis @ ref_basis.T)
        
        return M_loop
            
    M = jax.lax.fori_loop(0, 6, loop_func, M_loop)
    return M

    
@jax.jit
def element_load(detJ, ff): 
    """
    Compute the load vector for the given element.
    
    NOTE: this function is vectorized in `solve.py`.
    
    Parameters
    ---------- 
    ff : `jnp.ndarray`
        The forcing function evaluated at the quadrature points. 
    t : float
        A time at which the forcing function is evaluated. 
    
    Parameters
    ----------
    F : `jnp.ndarray`, shape (1,6)
        The element load vector
    """
    
    # vectorize basis computations 
    vec_basis = jax.vmap(p2_basis)
    batch_basis = vec_basis(points[:,0], points[:,1])
    
    # initialze element load vector
    F_loop = jnp.zeros((1,6))
    
    # implement looping logic to be accelerated in Jax
    def loop_func(i, F_loop): 
        
        # compute basis on the reference element 
        ref_basis = batch_basis[i]
                    
        # perform the quadrature
        F_loop += jnp.abs(detJ) * weights[i] * ff[i] * ref_basis
        
        return F_loop
    
    F = jax.lax.fori_loop(0, 6, loop_func, F_loop)        
    return F


@partial(jax.jit, static_argnames=("f", "t"))
def evaluate_forcing_function(nodes, f, t):
    """
    Evaluate the forcing function on a local element. 
    
    Parameters
    ---------- 
    nodes : `jnp.ndarray`
        An ordered list of coordinates for the nodes of the element.
    f : callable
        The forcing function. 
    t : float
        A time at which to evalute. 
    """
    
    return jnp.array( [f(x,y,t) for (x,y) in nodes] )
    
    
@jax.jit
def element_jacobian(nodes, xi=0.33, eta=0.33):
    """
    Given an element defined by its Barycentric vertices, compute the Jacobian of the isoparametric map 
    that takes the reference element to the given element. 
    
    NOTE: we are using triangles in R2. Hence, the mapping is affine. It follows that our Jacobian and 
    its inverse are constant on each element. 
    
    NOTE: this function is vectorized in `solve.py`.
    
    Parameters
    ----------
    nodes : `jnp.ndarray`
        An ordered list of coordinates for the nodes of the element.
    xi : float
    eta : float
    
    NOTE: (xi, eta) is defaulted to the centorid of the reference element. This does not need to be specified 
    in our case since Jacobians are constant along elements. 
    
    Returns
    ----------
    Jinv : `jnp.ndarray` 
        The inverse of the Jacobian; used for gradient transforms via the Chain Rule. 
    detJ : float
        The determinant of the Jacobian; used for integration via the Change of Variable Theorem.
    """
    
    # column-stack the given nodes to obtain a matrix with two rows and six columns 
    GT = jnp.column_stack(nodes)
    
    # row-stack and transpose the gradients on the reference element
    DL = jnp.column_stack(p2_basis_gradients(xi, eta)).T
    
    # apply the chain rule: multiply to obtain a 2 x 2 Jacobian 
    J = GT @ DL
    
    # return the inverse of this matrix and its determinant 
    a = J[0,0] 
    b = J[0,1] 
    c = J[1,0]
    d = J[1,1]
    detJ = a*d-b*c
    Jinv = (1/detJ) * jnp.array( [[d, -b], [-c, a]] )
    return (Jinv, detJ)


# ========== NOTE: the functions below this are for testing
    

def reference_element_guass_quadrature(f, detJ): 
    """
    Use a Gaussian quadrature rule to integrate over the reference element. Each entry of the stiffness and 
    mass matrices are constructed by mapping real elements to this element and integrating. The corresponding 
    gradients we integrate over and forms which we integrate against are transformed accordingly. 
    
    Our given problem will not require that we ever integrate over polynomials with degree higher than 4. 
    
    As such, we may invoke a six-point, symmetric Gaussain quadrature to compute the integration exactly. This 
    rule is often called a six-point Dunavant Rule as it is due to the following work of D.A. Dunavant:
    
    https://onlinelibrary.wiley.com/doi/10.1002/nme.1620210612 
    
    Parameters
    ----------
    f : callable 
        a function which takes two input parameters 
    detJ : float
        the determinant of the isoparametric map from the reference to the current element
    """
    
    # parameters determined by the nonlinear solve (see the main method!)
    a = 0.44594849091189254 
    b = 0.09157621351434554 
    wa = 0.11169079483601721 
    wb = 0.05497587183064945
    
    # implement the rule 
    fA = f(a, a) + f(1-2*a, a) + f(a, 1-2*a)
    fB = f(b, b) + f(1-2*b, b) + f(b, 1-2*b)
    return jnp.abs(detJ) * ( wa*fA + wb*fB ) 
    
    
def quadrature_equations(z): 
    """
    The nonlinear system used to detmine the quadrature points and weights for the rule implemented above. 
    
    Parameters
    ----------
    z : list
        a list of floats; the current best guess for the root
    """
    
    # set up the nonlinear system and evaluate the current choice for z
    a, b, wa, wb = z
    A = 2*a - 3*a**2
    B = 2*b - 3*b**2
    return np.array([
        (wa + wb) - 1/6,
        (wa*A + wb*B) - 1/24,
        (wa*a**2*(1-2*a) + wb*b**2*(1-2*b)) - 1/360,
        (wa*A**2 + wb*B**2) - 1/90
    ])
    
    
def constant_function(xi, eta): 
    """
    Define the constant fuction f = 1 on 2D Euclidean space. Used to test the implemented quadrature rule. 
    """
    
    return 1
    
    
if __name__ == "__main__": 
    print("\n")
    print(" ========== ")
    print("Solving nonlinear system to determine weights for the Gaussian Quadrature:")
    print("Compare the output here to the hardcoded values used for the implemented quadrature rule!")
    # initial guess -- close to standard tabulated values
    z0 = [
        0.44,
        0.09,
        0.11,
        0.055
    ]

    # use a nonlinear solver in scipy
    # NOTE: this function needs a callable for the FPI and an initial guess 
    sol = sp.optimize.root(quadrature_equations, z0)
    if sol.success:
        a, b, wa, wb = sol.x
    print(a, b, wa, wb)
    print(" ========== ")
    
    print("\n")
    print(" ========== ")
    print("Element Quadrature Test: Integrating the constat function f = 1 over the reference element")
    nodes = jnp.array([ [1, 0], [0, 1], [0, 0], [0.5, 0], [0, 0.5], [0.5, 0.5]])
    int = reference_element_guass_quadrature(
        constant_function,
        element_jacobian(nodes, 0.25, 0.25)[1]
    )
    print(int)
    print(" ========== ")