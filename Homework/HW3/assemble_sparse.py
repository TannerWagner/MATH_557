import numpy as np
from scipy.sparse import lil_matrix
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
    Returns the value of f on the triangle.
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
        raise ValueError("case_number needs to be 1 or 2")

def assemble_sparse(vertices, elements, case_number):
    """
    Assembles the sparse system just using the interior nodes as unknowns.
    The Dirichlet boundary conditions are implemented as welld.
    """
    boundary_nodes = np.where(vertices[:, 2] == 1)[0]
    interior_nodes = np.where(vertices[:, 2] == 0)[0]

    interior_map = {node: k for k, node in enumerate(interior_nodes)}
    n_interior = len(interior_nodes)

    A = lil_matrix((n_interior, n_interior), dtype=float)
    b = np.zeros(n_interior, dtype=float)

    for elem in elements:
        node_ids = elem[:3].astype(int)
        subdomain = int(elem[3])

        triangle_vertices = vertices[node_ids, :2]
        f_value = f_on_triangle(subdomain, case_number)

        A_loc, b_loc = local_element_matrices(triangle_vertices, f_value)

        for i_local in range(3):
            i_global = node_ids[i_local]

            if i_global in interior_map:
                i_red = interior_map[i_global]
                b[i_red] += b_loc[i_local]

                for j_local in range(3):
                    j_global = node_ids[j_local]
                    a_ij = A_loc[i_local, j_local]

                    if j_global in interior_map:
                        j_red = interior_map[j_global]
                        A[i_red, j_red] += a_ij
                    else:
                        xj, yj = vertices[j_global, 0], vertices[j_global, 1]
                        g_val = boundary_value(xj, yj)
                        b[i_red] -= a_ij * g_val

    return A.tocsr(), b, interior_nodes, boundary_nodes, interior_map
