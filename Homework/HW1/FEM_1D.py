import numpy as np
import matplotlib.pyplot as plt


def solve_1D_Poisson(num_nodes, f, c=0.0, d=0.0):
    """
    Solve the 1D Poisson equation -u'' = f on [0, 1] with Dirichlet BCs u(0)=c, u(1)=d using P1 FEM.

    Args:
        num_nodes (int): Number of nodes in the mesh.
        f (Callable): Source term f(x). Should accept numpy array input.
        c (float): Dirichlet value at x=0.
        d (float): Dirichlet value at x=1.

    Returns:
        u (np.array): FEM solution at the nodes (including boundary nodes).
    """

    ########## Mesh Data Structures   ##########################

    # Nodes
    Verts = np.linspace(0.0, 1.0, num_nodes)  # Node coordinates

    # Cells (2 x num_ele)
    Elems = np.array([np.arange(0, num_nodes - 1), np.arange(1, num_nodes)])
    num_ele = Elems.shape[1]

    # Boundary node indices (Dirichlet)
    B = np.array([0, num_nodes - 1], dtype=int)

    ########## Assembly   #######################################

    A = np.zeros((num_nodes, num_nodes))  # Global stiffness matrix (including boundary nodes)
    b = np.zeros(num_nodes)               # Global load vector

    for i in range(num_ele):  # Loop over elements
        ele = Elems[:, i]
        pts = np.array([Verts[ele[0]], Verts[ele[1]]])

        A_local, b_local = get_local_stiffness_and_load(pts, f)

        # Assemble into global matrix/vector
        for j in range(2):
            b[ele[j]] += b_local[j]
            for k in range(2):
                A[ele[j], ele[k]] += A_local[j, k]

    ########## Apply Dirichlet boundary conditions (non-homogeneous) ##########

    free_dofs = np.setdiff1d(np.arange(num_nodes), B)

    # boundary values at nodes 0 and num_nodes-1
    uB = np.array([c, d], dtype=float)

    # Reduced system: A_ff u_f = b_f - A_fB u_B
    A_ff = A[np.ix_(free_dofs, free_dofs)]
    b_f = b[free_dofs]
    A_fB = A[np.ix_(free_dofs, B)]

    A_reduced = A_ff
    b_reduced = b_f - A_fB @ uB

    ########## Solve   #######################################

    u = np.zeros(num_nodes)
    u[B[0]] = c
    u[B[1]] = d
    u[free_dofs] = np.linalg.solve(A_reduced, b_reduced)
    return u


def get_local_stiffness_and_load(pts, f):
    """
    Compute the local stiffness matrix and load vector for a 1D linear (P1) element.

    Args:
        pts (np.array): Two endpoints [x1, x2].
        f (Callable): Source term f(x). Should accept numpy array input.

    Returns:
        A_local (np.array): 2x2 local stiffness matrix.
        b_local (np.array): 2-entry local load vector.
    """
    x1, x2 = pts
    h = x2 - x1

    # Local stiffness matrix for linear element
    A_local = (1.0 / h) * np.array([[1.0, -1.0],
                                    [-1.0,  1.0]])

    # Local load vector (Gaussian quadrature)
    b_local = np.zeros(2)

    # basis functions on [x1,x2]:
    # phi_0(x) = (x2-x)/h, phi_1(x) = (x-x1)/h
    b_local[0] = gauss_integrate(lambda x: f(x) * (x2 - x) / h, x1, x2, 5)
    b_local[1] = gauss_integrate(lambda x: f(x) * (x - x1) / h, x1, x2, 5)

    return A_local, b_local


def gauss_integrate(f, a, b, n):
    """
    Integrate f over (a, b) using n-point Gauss–Legendre quadrature.

    NOTE: This routine assumes f can accept a numpy array input.
    """
    # Gauss points and weights on [-1, 1]
    xi, wi = np.polynomial.legendre.leggauss(n)

    # Affine map from [-1, 1] -> [a, b]
    x = 0.5 * (b - a) * xi + 0.5 * (b + a)

    # Quadrature formula
    return 0.5 * (b - a) * np.sum(wi * f(x))


# ============================================================
# Part (c) helper routines
# ============================================================

def uh_eval(x, u_nodes):
    """
    (c)(i) Evaluate the P1 FEM solution u_h at a point x in [0,1],
    assuming a UNIFORM mesh and nodal values u_nodes.
    """
    num_nodes = len(u_nodes)
    h = 1.0 / (num_nodes - 1)

    # handle endpoints
    if x <= 0.0:
        return float(u_nodes[0])
    if x >= 1.0:
        return float(u_nodes[-1])

    # find element i such that x in [x_i, x_{i+1}]
    i = int(x / h)
    xL = i * h
    xR = (i + 1) * h

    uL = u_nodes[i]
    uR = u_nodes[i + 1]

    # Lagrange basis on [xL, xR]
    l0 = (xR - x) / h
    l1 = (x - xL) / h

    return float(uL * l0 + uR * l1)


def L2_norm_sq(w, num_nodes, quad_n=5):
    """
    (c)(ii) Compute \int_0^1 w(x)^2 dx by splitting into element integrals and
    applying Gaussian quadrature on each element.

    Args:
        w (Callable): function of x (may or may not accept vector input)
        num_nodes (int): number of nodes in uniform mesh
        quad_n (int): number of Gauss points per element

    Returns:
        float: \int_0^1 w(x)^2 dx
    """
    h = 1.0 / (num_nodes - 1)
    total = 0.0

    # make a vector-safe wrapper for w (so gauss_integrate works)
    def w_vec(x):
        x = np.asarray(x)
        return np.vectorize(w)(x)

    for i in range(num_nodes - 1):
        a = i * h
        b = (i + 1) * h
        total += gauss_integrate(lambda x: (w_vec(x) ** 2), a, b, quad_n)

    return float(total)


if __name__ == "__main__":
    # (b) Demo run for Problem 4: 6 nodes, non-homogeneous Dirichlet BCs
    f = lambda x: 4.0 * np.pi**2 * np.cos(2.0 * np.pi * x)
    true_soln = lambda x: np.cos(2.0 * np.pi * x)

    num_nodes = 6
    u_fem = solve_1D_Poisson(num_nodes, f, c=1.0, d=1.0)

    x_fem = np.linspace(0.0, 1.0, num_nodes)
    x_true = np.linspace(0.0, 1.0, 1000)
    u_true = true_soln(x_true)

    plt.figure()
    plt.plot(x_fem, u_fem, label="FEM Solution", marker="o")
    plt.plot(x_true, u_true, label="True Solution")
    plt.legend()
    plt.savefig("1D_poisson_nonhom.png", dpi=300, bbox_inches="tight")
    plt.show()
