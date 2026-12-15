"""
The solver implemented utilizes: 

- vectorized assebly over elements via Jax
- time stepping with implicit RK via the midpoint rule 
- linear solves are performed with `scipy.linalg`

Future steps for improved or more general performance:

- parallelize time stepping across elements 
- allow for spatially-varying wave speed
- implement periodic boundary conditions 

NOTE: this file was debugged with an AI assistant. 

Author: Christian Lentz
"""

import galerkin
import mesh
import convergence as cnv
import scipy.sparse as sp
import numpy as np
from functools import partial
import matplotlib.pyplot as plt
import plot as pltter

try:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import jax.scipy.linalg as jsl
    from jax import jit
    HAS_JAX = True
except ImportError:
    HAS_JAX = False
    print("JAX not available -- falling back to NumPy. "
          "Everything still works; you just lose the jit.")
    

@partial(jax.jit, static_argnames=("c"))
def vectorized_assembly(elements_batch, c): 
    """
    Assemble the semi-discrete FEM system for an element defined by the vertices of the triangles. 
    
    Parameters
    ----------
    elements_batch: `jnp.ndarray`, shape(n_elements, 6, 2)
        The physical coordinates of the six nodes corresponding to each triangular element. 
    c : float 
        A constant wave speed. 
    convergence : boolean 
        A static boolean. 
    
    Returns
    ----------
    a batch of tuples (K_batch, M_batch, F_batch) of which gives a batch of local semidiscrete systems.
    """
    
    # vectorize element-wise functions 
    # NOTE: in_axes=None specifies parameters that remain unchanged across the batch
    element_jacobian_batch = jax.vmap(galerkin.element_jacobian)
    element_stiffness_batch = jax.vmap(galerkin.element_stiffness, in_axes=(0,0,None))
    element_mass_batch = jax.vmap(galerkin.element_mass)
    # element_load_batch = jax.vmap(galerkin.element_load, in_axes=(0, None))
    
    # compute Jacobian information 
    Jinv_batch, detJ_batch = element_jacobian_batch(elements_batch)
    detJ_batch = detJ_batch.reshape(-1, 1)
    
    # element stiffness, K
    K_batch = element_stiffness_batch(Jinv_batch, detJ_batch, c)
    
    # element mass, M
    M_batch = element_mass_batch(detJ_batch)
    
    return K_batch, M_batch

@jax.jit 
def get_nodes(triangle):
    """
    Return the six barycentric nodes of a triangle given its vertices. That is, compute the 
    midpoint of each edge of the triangle and order all points to be compatible with our FEM 
    discretization. 

    Parameters
    ----------
    triangle : `jnp.ndarray`
        A list of the vertices of the triangle. 
        
    Returns 
    ----------
    nodes : `jnp.ndarray`, shape
    """
    
    # NOTE: the order in which the nodes are provided depends on two things: 
    # (1) how we chose the name the vertices here
    # (2) how the basis and gradient functions are implemented in `galerkin.py`
    # these are arbitrary choices that depend on how the code is written
    (v1,v2,v3) = triangle
    m12 = v1 + 0.5*(v2-v1)
    m23 = v2 + 0.5*(v3-v2)
    m31 = v3 + 0.5*(v1-v3)
    return jnp.stack([v1,v2,v3,m23,m31,m12])


def global_assembly(nodes_connectivity, K_batch, M_batch, n_dofs): 
    """
    Construct a sparse global system from the batched element-wise systems. 
    
    Parameters
    ----------
    nodes_connectivity : `jnp.ndarray`, shape (n_elements, 6)
        Node connectivity for the P2 discretization. 
    K_batch : `jnp.ndarray`, shape (n_elements, 6, 6)
        The 6 x 6 element stiffness matrix batched across elements. 
    M_batch : `jnp.ndarray`, shape (n_elements, 6, 6)
        The 6 x 6 element mass matrix batched across elements. 
    n_dofs : int
        The global DOFs, or the total number of unique nodes in the given mesh.  
            
    Returns 
    ----------
    The semi-discrete mass and stiffness matrices K and M. 
    """
    
    # transfer Jax arrays to NumPy
    elements = np.asarray(nodes_connectivity, dtype=int)
    K_local = np.asarray(K_batch)
    M_local = np.asarray(M_batch)

    # global elements and local nodes 
    n_elements, n_local = elements.shape

    # generate global row and column indices
    rows = np.broadcast_to(elements[:, :, None], (n_elements, n_local, n_local))
    cols = np.broadcast_to(elements[:, None, :], (n_elements, n_local, n_local))

    # flatten indices and matrix entries
    rows = rows.reshape(-1)
    cols = cols.reshape(-1)
    K_data = K_local.reshape(-1)
    M_data = M_local.reshape(-1)

    # assemble COO matrices
    K = sp.coo_matrix((K_data, (rows, cols)), shape=(n_dofs, n_dofs))
    M = sp.coo_matrix((M_data, (rows, cols)), shape=(n_dofs, n_dofs))

    # convert to CSR 
    K = K.tocsr()
    M = M.tocsr()

    return K, M


def assemble_load(nodes_connectivity, F_batch, n_dofs):
    """
    Construct the global load vector. 

    Parameters
    ----------
    nodes_connectivity : `jnp.ndarray`, shape (n_elements, 6)
        Node connectivity for the P2 discretization. 
    F_batch : `jnp.ndarray`, shape (n_elements, 1, 6)
        The element load vectors batched across elements. 
    n_dofs : int
        The global DOFs, or the total number of unique nodes in the given mesh.  
                
    Returns 
    ----------
    Global load vector, F. 
    """
    
    # transfer Jax arrays to numpy
    elements = np.asarray(nodes_connectivity, dtype=int)
    F_local = np.asarray(F_batch)
    
    # flatten 
    F_local = F_local.reshape(np.shape(elements)[0], np.shape(elements)[1])
    
    # define vector to return 
    F = np.zeros(n_dofs, dtype=F_local.dtype)
    
    # add into the global load
    np.add.at(F, elements.reshape(-1), F_local.reshape(-1))
    
    # return 
    return F


def construct_p2_connectivity(elements_batch, n_elements, decimals=12):
    """
    Construct global P2 connectivity and identify boundary nodes.

    Local ordering: [v1, v2, v3, m23, m31, m12]
    
    Parameters
    ----------
    elements_batch : `jnp.ndarray`, shape (n_elements, 6, 2)
        The batched nodes stored as physical coordinates. 
    n_elements : int

    Returns
    -------
    nodes_coordinates : ndarray, shape (n_nodes, 2)
        A flattened array of nodes and their coordinates. 
    nodes_connectivity : ndarray, shape (n_elements, 6)
        A flattened array of nodes stored as a list of vertices and 
        midpoints. The six nodes are given as integer indices into 
        the `nodes_coordinates` array. 
    boundary_nodes : ndarray, shape (n_boundary_nodes, 1)
        A list of nodes belonging to the boundary. These are stored 
        as integer indices into the `nodes_coordinates` array. 
    """

    elements_batch = np.asarray(elements_batch) # shape (n_elements, 6, 2)

    # flatten all element coordinates
    flat_nodes = elements_batch.reshape(-1, 2) # shape (n_vertices, 2)

    # # identify unique coordinates
    # rounded_nodes = np.round(flat_nodes, decimals=decimals)

    # use unique coordinates to determine unique nodes 
    _, first_indices, inverse = np.unique(
        flat_nodes,
        axis=0,
        return_index=True,
        return_inverse=True
    )
    nodes_coordinates = flat_nodes[first_indices] # shape (n_elements, 2)

    # global node connectivity
    nodes_connectivity = inverse.reshape(n_elements, 6)

    # count how many elements share a given edge
    edge_count = {}
    edge_midpoint = {}
    for element in nodes_connectivity:
        v1, v2, v3 = element[:3]
        m23, m31, m12 = element[3:]
        edges = [
            (v1, v2, m12),
            (v2, v3, m23),
            (v3, v1, m31)
        ]
        for a, b, midpoint in edges:
            edge = tuple(sorted((int(a), int(b))))
            edge_count[edge] = edge_count.get(edge, 0) + 1
            edge_midpoint[edge] = int(midpoint)

    # use the fact that boundary edges belong to exactly one element
    boundary_edges = [
        edge for edge, count in edge_count.items()
        if count == 1
    ]

    # include vertices and P2 midpoint DOFs.
    boundary_nodes = set()
    for a, b in boundary_edges:
        boundary_nodes.add(a)
        boundary_nodes.add(b)
        boundary_nodes.add(edge_midpoint[(a, b)])
    boundary_nodes = np.array(sorted(boundary_nodes), dtype=int)

    # return 
    return nodes_coordinates, nodes_connectivity, boundary_nodes
    

def wave_solver(u, v, n_steps, filename, f, c=1.0, dt=None, convergence=False): 
    """
    Solve the wave equation using the vectorized FEM discretization and sparse, implicit midpoint time-stepping. 
    
    The spatial discretization consists of P2 triangles on the domain [x1, x2] x [y1, y2]. 
    
    Implicit time-stepping is performed using `dt` as a provided time step. 
    
    Parameters
    ----------
    u : callable 
        An initial condition.
    v : callable 
        An initial velocity.
    n_steps: int
        Number of time steps to take. 
    filename: string 
        The name of a .msh file that contains a mesh on the spatial domain generated by GMSH package. 
    f : callable
        A forcing function. 
    c : float
        A constant wave speed that defaults to 1.0
    dt : float
        An optional time-stepping parameter. 
    convergence : boolean 
        To determine whether or not a convergence study is reuqired. 
    
    Returns
    -------
    Time-stepping history for the solver. 
    """
    
    # spatial discretization 
    vertices, triangles, _ = mesh.extract_mesh_from_gmsh(filename)
    n_elements = np.shape(triangles)[0]
    
    # get the P2 nodes for each element 
    # `elements_batch` contains the physical coordinates of the six nodes cooresponding to each element in the batch  
    element_nodes_batch = jax.vmap(get_nodes)
    triangle_coordinates = jnp.array([ [vertices[i], vertices[j], vertices[k]] for (i,j,k) in triangles ])
    elements_batch = element_nodes_batch(triangle_coordinates)
    
    # construct P2 connectivity for global assembly and determine vertices and midpoints along the domain boundary
    # NOTE: this is important to understand how the P2 assembly works:
    # - `nodes_connectivity` is anologous to the `triangles` array above
    # - on the other hand, `nodes_coordinates` is analogous to `triangle_coordinates`
    nodes_coordinates, nodes_connectivity, boundary_nodes = construct_p2_connectivity(elements_batch, n_elements)
    
    # choose a time step 
    # NOTE: we are on a (very) non-uniform grid and using an unconditionally stable time integration method
    if dt == None: 
        batched_edge_lengths = jax.vmap(mesh.compute_minimal_length_of_edge)
        dx_batch = batched_edge_lengths(elements_batch)
        dx = float(jnp.min(dx_batch))
        # squaring the dx term kills temporal error for the convergence analysis
        dt = dx**2/c
    
    # vectorized FEM discretization 
    evaluate_forcing_function_batch = jax.vmap(galerkin.evaluate_forcing_function, in_axes=(0, None, None))
    K_batch, M_batch = vectorized_assembly(elements_batch, c)
    
    # initial condition 
    U, V = initial_condition(nodes_coordinates, u, v, boundary_nodes)
    
    # global sparse assembly
    n_nodes = len(nodes_coordinates)
    K, M = global_assembly(nodes_connectivity, K_batch, M_batch, n_nodes)

    # restrict to non-boundary nodes
    # NOTE: the IC already sets the values on the boundary to zero, so we never change this! 
    nb_nodes = np.setdiff1d(np.arange(n_nodes), boundary_nodes)
    M_nb = M[nb_nodes, :][:, nb_nodes].tocsc()
    K_nb = K[nb_nodes, :][:, nb_nodes].tocsc()
    U_nb = U[nb_nodes]
    V_nb = V[nb_nodes]

    # matrices to implict timestep via midpoint rule 
    # NOTE: we are solving M U_tt + KU = F.
    A = M_nb + (dt**2 / 4) * K_nb
    B = M_nb - (dt**2 / 4) * K_nb

    # factorize once, and use for repeated solves
    # NOTE: this returns a callable that solves a linear system of the form Ax = b given b 
    solve_A = sp.linalg.factorized(A)
    
    # time step with implicit midpoint 
    # NOTE: step the velocity forward, and use this to step the solution forward
    history = np.zeros((n_steps+1, n_nodes))
    history[0,:] = U
    U_new_nb = np.zeros_like(U_nb)
    V_new_nb = np.zeros_like(V_nb)
    t = 0
    for i in range(n_steps):
        # assemble element load
        F_batch_loop = evaluate_forcing_function_batch(elements_batch, f, t + dt/2)
        F = assemble_load(nodes_connectivity, F_batch_loop, n_nodes)
        F_nb = F[nb_nodes]
        # updates take place on non-boundary nodes
        rhs = (B @ V_nb - dt * (K_nb @ U_nb) + dt * F_nb)
        V_new_nb = solve_A(rhs)                      
        U_new_nb = U_nb + (dt / 2) * (V_nb + V_new_nb)
        # handle boundary nodes
        U_full = np.zeros_like(U)
        U_full[nb_nodes] = U_new_nb 
        # update history
        U_nb = U_new_nb
        V_nb = V_new_nb
        history[i+1,:] = U_full
        # update time
        t = t+dt

    # compute errors and return 
    if convergence == True: 
        L2_err = cnv.L2_convergence(
            nodes_coordinates[nodes_connectivity], 
            history[-1, nodes_connectivity], 
            sin_forcing_exact_solution,  
            t, 
        )
        return nodes_coordinates, history, L2_err, n_elements
    else:
        return nodes_coordinates, history, None
    
    
def initial_condition(nodes_coordinates, IC, IV, boundary_nodes=None):
    """
    Initialize displacement and velocity.

    Parameters
    ----------
    nodes_coordinates : ndarray, shape (n_dofs, 2)
        Coordinates of all P2 degrees of freedom.
    IC : callable
        Initial displacement u0(x, y).
    IV : callable or None
        Initial velocity v0(x, y).Defaults to zero.
    boundary_nodes : ndarray or None
        Indices of DOFs satisfying homogeneous Dirichlet BCs.

    Returns
    -------
    U, V : ndarray
        Initial displacement and velocity vectors.
    """

    # extract coordinates of triangles, vertices and midpoints
    x = nodes_coordinates[:, 0]
    y = nodes_coordinates[:, 1]

    # evaluate the initial condition at these points 
    U = jnp.array(IC(x, y), dtype=float)
    
    # evaluate initial velocity at these points
    V = np.array(IV(x, y), dtype=float)
    if jnp.shape(V) == (): 
        V = jnp.full(jnp.shape(U)[0], V)
    
    # enforce (zero Dirichlet) BCs
    # NOTICE: the integer indices of U, V are identical to those of `boundary_nodes`
    if boundary_nodes is not None:
        U = U.at[boundary_nodes[0]].set(0.0)
        V = V.at[boundary_nodes[0]].set(0.0)
    
    # return the ICs
    return U, V
    

# ========== NOTE: the functions below this are for testing and visualizations

    
def gaussian_u0(x, y):
    """
    An initial Gaussian wave. 
    """
    
    x0, y0 = 0.5, 0.5
    sigma = 0.1
    return np.exp( -((x-x0)**2 + (y-y0)**2) / (2*sigma**2) )


def gaussian_v0(x, y): 
    """
    An initial velocity for the Gaussian wave. 
    """
    
    x0, y0 = 0.5, 0.5
    sigma = 0.1
    r = np.sqrt((x-x0)**2 + (y-y0)**2)
    return (r / sigma**2) * gaussian_u0(x, y)


def sin_forcing(x, y, t, c=1.0):
    """
    Define a forcing function for testing. 
    """
     
    return (2 * c**2 * jnp.pi**2 - 1) * jnp.sin(jnp.pi*x) * jnp.sin(jnp.pi*y) * jnp.cos(t)


def sin_forcing_exact_solution(x,y,t): 
    """
    A manufactured solution for the sinusodal forcing. 
    
    NOTE: this assumes a constant wave speed of c=1. Any convergence study using this 
    maufactured solution needs to be implemented accordingly! 
    """
    
    return jnp.sin(jnp.pi*x) * jnp.sin(jnp.pi*y) * jnp.cos(t)


def sin_u0(x, y): 
    """
    An initial sinusodal wave. 
    """
    
    return jnp.sin(jnp.pi*x) * jnp.sin(jnp.pi*y)


def sin_v0(x,y): 
    """
    An initial velocity for the sinusodal wave. 
    """
    
    return 0.0


def time_free_forcing(x,y,t): 
    """
    Define a forcing function for testing.
    """
    
    return 1.0


def call_solver_for_convergence_study(filename): 
    """
    Call the `wave_solver()` during a convergence study. 

    Ensure to provide the name of a .msh file. 
    """
    
    _, _, L2_err, n_elements = wave_solver(
        sin_u0, sin_v0,
        100,
        filename,
        sin_forcing,
        c=1, 
        dt=None, 
        convergence = True
    )
    return L2_err, n_elements


if __name__ == "__main__": 
    
    # ===== use this chunk to create a visualization of the solver 
    # nodes_coordinates, history _ = wave_solver(
    #     u0, v0,
    #     1000,
    #     "convergence_studies/mesh_data/spatial_2.msh",
    #     time_free_forcing,
    #     c=10.0, 
    #     dt=None, 
    # )
    # pltter.animate_solutions(nodes_coordinates, history)
    
    # ===== use this chunk to run a spatial convergence study 
    # data = np.array([
    #     call_solver_for_convergence_study("convergence_studies/mesh_data/spatial_0.msh"),
    #     call_solver_for_convergence_study("convergence_studies/mesh_data/spatial_1.msh"),
    #     call_solver_for_convergence_study("convergence_studies/mesh_data/spatial_2.msh"),
    #     call_solver_for_convergence_study("convergence_studies/mesh_data/spatial_3.msh"),
    #     call_solver_for_convergence_study("convergence_studies/mesh_data/spatial_4.msh"),
    #     call_solver_for_convergence_study("convergence_studies/mesh_data/spatial_5.msh"),
    #     call_solver_for_convergence_study("convergence_studies/mesh_data/spatial_6.msh"),
    # ])
    # spatial_errs = data[:,0]
    # Ns = data[:,1]
    
    # # create plot
    # fig, ax = plt.subplots(figsize=(7, 5))
    # ax.loglog(Ns, spatial_errs)

    # # label and format
    # ax.set_xlabel("N")
    # ax.set_ylabel("error")
    # ax.set_title(r"log-log plot: error in 2D FEM vs. number of elements")
    # ax.grid(True, which="both", linestyle="--", alpha=0.5)
    # ax.legend()
    # fig.tight_layout()
    
    # # save and dispaly 
    # plt.savefig("spatial_convergence.png", dpi=300, bbox_inches="tight")
    # plt.show()
    
    print("Nothing is happeneing! \n\n Uncomment one of the chunks above. ")
    
    