import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from scipy.sparse.linalg import spsolve
from read_mesh import read_mesh
from assemble_dense import assemble_dense, boundary_value
from assemble_sparse import assemble_sparse

def recover_full_solution(vertices, u_interior, interior_nodes):
    """
    Reconstructs the full nodal solution from the reduced sparse solve.
    The boundary values are placed in based on the Dirichlet condition.
    """
    N = vertices.shape[0]
    u_full = np.zeros(N, dtype=float)

    boundary_nodes = np.where(vertices[:, 2] == 1)[0]
    for node in boundary_nodes:
        x, y = vertices[node, 0], vertices[node, 1]
        u_full[node] = boundary_value(x, y)

    for k, node in enumerate(interior_nodes):
        u_full[node] = u_interior[k]

    return u_full

def solve_dense(vertices, elements, case_number):
    """
    Assembles and solves the dense system. Returns solution and timing.
    """
    t0 = time.perf_counter()
    A, b = assemble_dense(vertices, elements, case_number)
    t1 = time.perf_counter()

    u = np.linalg.solve(A, b)
    t2 = time.perf_counter()

    assembly_time = t1 - t0
    solve_time = t2 - t1

    return u, assembly_time, solve_time

def solve_sparse(vertices, elements, case_number):
    """
    Assembles and solves the sparse system. Returns full solution and timing.
    """
    t0 = time.perf_counter()
    A, b, interior_nodes, boundary_nodes, interior_map = assemble_sparse(
        vertices, elements, case_number
    )
    t1 = time.perf_counter()

    u_interior = spsolve(A, b)
    u_full = recover_full_solution(vertices, u_interior, interior_nodes)
    t2 = time.perf_counter()

    assembly_time = t1 - t0
    solve_time = t2 - t1

    return u_full, assembly_time, solve_time

def plot_solution(vertices, elements, u, title, filename):
    """
    Plots and save solutions to HW3
    """
    X = vertices[:, 0]
    Y = vertices[:, 1]
    triangles = elements[:, 0:3].astype(int)

    triang = Triangulation(X, Y, triangles)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_trisurf(triang, u)
    ax.set_title(title)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('u')

    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

def main():
    vertices, elements = read_mesh("vertices.dat", "elements.dat")

    for case_number in [1, 2]:
        print("=" * 60)
        print(f"Case {case_number}")

        # Dense
        u_dense, dense_assembly, dense_solve = solve_dense(vertices, elements, case_number)
        print("Dense matrix:")
        print(f"  Assembly time: {dense_assembly:.6f} seconds")
        print(f"  Solve time:    {dense_solve:.6f} seconds")

        # Sparse
        u_sparse, sparse_assembly, sparse_solve = solve_sparse(vertices, elements, case_number)
        print("Sparse matrix:")
        print(f"  Assembly time: {sparse_assembly:.6f} seconds")
        print(f"  Solve time:    {sparse_solve:.6f} seconds")

        # Plot and save both
        plot_solution(
            vertices, elements, u_dense,
            f"Dense FEM solution, Case {case_number}",
            f"dense_case_{case_number}.png"
        )
        plot_solution(
            vertices, elements, u_sparse,
            f"Sparse FEM solution, Case {case_number}",
            f"sparse_case_{case_number}.png"
        )


if __name__ == "__main__":
    main()
