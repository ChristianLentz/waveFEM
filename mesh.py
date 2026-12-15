"""
Functions for generating data and meshing in the plane. 

NOTE: all data is returned as a jax.numpy array for compatibility with the rest of this project. 

Author: Christian Lentz
"""

import random
import gmsh
import meshio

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


def uniform_grid_plane(N, a, b): 
    """
    Uniform sample of points on [a,b] x [a,b] 
    
    Parameters
    ----------
    N : int 
        Number of points to sample along each axis. 
    
    Returns
    ----------
    x : shape(N)
        A `jnp.ndarray` containing the uniform sample along x axis. 
    y : shape(N)
        A `jnp.ndarray` containing the uniform sample along y axis. 
    """
    
    xx = jnp.linspace(a, b, N) 
    return jnp.column_stack( (xx,xx) )
    
    
def random_sample_with_obstacles(a, b, obstacles, mesh_size=0.125, filename="domain.msh"):
    """
    Randomly sample data in [a,b] x [a,b] while avoiding circular obstacles and create a 
    mesh from this data using GMSH. 
    
    See https://gmsh.info/ for more on GMSH. 
    
    The resulting mesh is saved to a `.msh` file. 
    
    NOTE: this function was written in part by an AI assistant. 
        
    Parameters
    ----------
    a : float 
        lower bound of domain 
    b: float 
        upper bound of domain 
    obstacles : list 
        Pairs ((x,y), r) of centers and radii for the obstacles
    mesh_size : float, optional
        the size of the mesh elements (default is 0.025)
    """
    
    gmsh.initialize()
    gmsh.model.add("random_domain")

    # square on [a,b] x [a,b] to outline the domain
    square = gmsh.model.occ.addRectangle(0, a, a, b, b)
    
    if obstacles is not None: 
        # circular obstacles
        disks = [
            gmsh.model.occ.addDisk(x, y, 0, r, r)
            for ((x, y), r) in obstacles
        ]
        # remove obstacles from the square
        domain, _ = gmsh.model.occ.cut(
            [(2, square)],
            [(2, disk) for disk in disks]
        )

    gmsh.model.occ.synchronize()

    # set mesh resolution
    gmsh.option.setNumber("Mesh.MeshSizeMin", mesh_size)
    gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size)

    # generate 2D mesh
    gmsh.model.mesh.generate(2)
    gmsh.write(filename)
    gmsh.finalize()
    

def extract_mesh_from_gmsh(filename):
    """
    Extract the mesh from a GMSH file and return the points and triangles. 
    
    NOTE: this function was written in part by an AI assistant.
    
    Parameters
    ----------
    filename : str
        The name of the GMSH file to read.
        
    Returns
    ----------
    points : shape (N,2)
        A `jnp.ndarray` containing the coordinates of the mesh points.
    triangles : shape (M,3)
        A `jnp.ndarray` containing the indices of the mesh triangles.
    n_nodes : int
        The global degrees of freedom, or the number of unique nodes in the mesh. 
    """
    
    # load saved mesh
    mesh = meshio.read(filename)

    # extract the points and triangles from the saved mesh 
    points = jnp.array(mesh.points[:, :2])
    triangles = jnp.array(mesh.cells_dict["triangle"])
    n_nodes = points.shape[0]
    
    return points, triangles, n_nodes


@jax.jit
def compute_minimal_length_of_edge(nodes): 
    """
    Given a node from a FEM mesh, compute the minimal length of an edge. 
    
    Used for determining appropriate time stepping parameters. 
    """
    
    # coordinates of the six points
    v1, v2, v3, m23, m31, m12 = nodes
    
    # compute distances between edges in the P2 discretization 
    distances = jnp.array([
        jnp.linalg.vector_norm(v1-m12),
        jnp.linalg.vector_norm(v1-m31),
        jnp.linalg.vector_norm(v2-m12), 
        jnp.linalg.vector_norm(v2-m23), 
        jnp.linalg.vector_norm(v3-m23) , 
        jnp.linalg.vector_norm(v3-m31) 
    ])
    
    # return
    return jnp.min(distances)


if __name__ == "__main__": 
    # random_sample_with_obstacles(0, 1, None, mesh_size=0.008, filename="spatial_8.msh")
    print("Nothing is happening! \n Uncomment the code above to generate a mesh.")