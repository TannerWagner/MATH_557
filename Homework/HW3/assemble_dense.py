import numpy as np
from element_matrices import local_element_matrices

def boundary_value(x, y, tol=1e-14):
    """
    Dirichlet boundary condition:
        g(x,y) = x(1-x) on y = 0,
                 0 otherwise.
    """
    if abs(y) < tol:
        return x * (1.0 - x)
    return 0.0

def f_on_triangle(subdomain, case_number):
    """
    Return the value of f on a triangle.
    case_number = 1: f = 0 everywhere
    case_number = 2: f = 0 on subdomain 1, f = 7.5 on subdomain 2
    """
    if case_number == 1:
        return 0.0
    elif case_number == 2:
        if subdomain == 1:
            return 0.0
        elif subdomain == 2:
            return 7.5
        else:
            raise ValueError(f"Unknown subdomain: {subdomain}")
    else:
        raise ValueError("case_number: needs to be 1 or 2")

def assemble_dense(vertices, elements, case_number):
    """
    Assembles the full dense global stiffness matrix A and RHS vector b,
    then uses the Dirichlet boundary conditions.
    """
    N = vertices.shape[0]
    A = np.zeros((N, N), dtype=float)
    b = np.zeros(N, dtype=float)

    for elem in elements:
        node_ids = elem[:3].astype(int)
        subdomain = int(elem[3])

        triangle_vertices = vertices[node_ids, :2]
        f_value = f_on_triangle(subdomain, case_number)

        A_loc, b_loc = local_element_matrices(triangle_vertices, f_value)

        for i_local in range(3):
            i_global = node_ids[i_local]
            b[i_global] += b_loc[i_local]

            for j_local in range(3):
                j_global = node_ids[j_local]
                A[i_global, j_global] += A_loc[i_local, j_local]

    boundary_nodes = np.where(vertices[:, 2] == 1)[0]

    for node in boundary_nodes:
        x, y = vertices[node, 0], vertices[node, 1]
        g_val = boundary_value(x, y)

        for i in range(N):
            b[i] -= A[i, node] * g_val

        A[node, :] = 0.0
        A[:, node] = 0.0
        A[node, node] = 1.0
        b[node] = g_val

    return A, b
