"""
Functions for plotting and animating data generated throughout this project. 

Author: Christian Lentz
"""

import mesh as mymesh
import numpy as np
import matplotlib.pyplot as plt 
import matplotlib.tri as mtri
import matplotlib.animation as ani
from matplotlib.animation import PillowWriter
    

def plot_3D(points, values): 
    """
    Plot a set of `values` at the designated (x,y) `points`. 
    
    Plot as a 3D surface. 
    """
    
    # set up the figure
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_trisurf(
        points[:, 0],
        points[:, 1],
        values,
        cmap='viridis',
        linewidth=0.1
    )

    # label 
    fig.colorbar(surf, ax=ax, label='u(x, y)')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('u(x, y)')
    plt.show()


def plot_frame(frame, ax, points, solutions, vmax): 
    """
    Plot a single frame of an animated solution. 
    
    Parameters
    ----------
    frame : ndarray
        A single solution to plot. 
    """
    
    # clear the current frame 
    ax.clear()
    
    # plot the new frame
    ax.plot_trisurf(
        points[:, 0],
        points[:, 1],
        solutions[frame],
        cmap='viridis',
        vmin=-vmax,
        vmax=vmax,
        linewidth=0.1
    )

    # labels 
    ax.set_zlim(-vmax, vmax)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("u(x,y,t)")
    
    
def animate_solutions(points, solutions): 
    """
    Plot a sequence of solutions over time. 
    
    Parameters
    ----------
    points : ndarray, shape (n_nodes, 2)
        the physical points at which solutions are plotted. 
    solutions : ndarray, shape (n_steps, N)
        An where each new row (with increaisng row index) is a new 
        solution at a new time. 
    """
    
    # setup matplotlib
    pillow = PillowWriter(fps=50)
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection='3d')
    
    # determine bounds of the plot 
    vmax = np.max(np.abs(solutions))
    
    # animate
    animation = ani.FuncAnimation(
        fig,
        func = plot_frame,
        fargs = (ax, points, solutions, vmax, ),
        frames = len(solutions),
        interval = 50,
    )
    # plt.show()
    animation.save('animation.gif', writer=pillow)
    
    
def plot_mesh_in_plane(points, triangles, filename=None):
    """
    Plot a finite element mesh in the plane.
    
    Parameters
    ----------
    points : shape (N,2)
        A `jnp.ndarray` containing the coordinates of the mesh points.
    triangles : shape (M,3)
        A `jnp.ndarray` containing the indices of the mesh triangles.
    """ 

    x = points[:, 0]
    y = points[:, 1]

    # create triangulation
    triangulation = mtri.Triangulation(x, y, triangles)

    # plot
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.triplot(
        triangulation,
        color="black",
        linewidth=0.4
    )
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Finite Element Mesh")
    
    # save and show
    if filename is not None: 
        plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.show()
    
    
if __name__ == "__main__":
    # points, triangles, _ = mymesh.extract_mesh_from_gmsh("convergence_studies/mesh_data/negligible_spatial_error.msh")
    # plot_mesh_in_plane(points, triangles, filename="plot.png") 
    print("Nothing is happening. \n Uncomment the code above to generate the a mesh.")