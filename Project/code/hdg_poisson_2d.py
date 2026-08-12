import numpy as np
import matplotlib.pyplot as plt
import os


def generate_unit_square_mesh(nx, ny):
    """
    Generate a triangular mesh of the unit square [0,1] x [0,1].

    Each rectangle is split into two triangles.
    """

    vertices = []

    for j in range(ny + 1):
        for i in range(nx + 1):
            x = i / nx
            y = j / ny
            vertices.append([x, y])

    vertices = np.array(vertices, dtype=float)

    def vertex_id(i, j):
        return j * (nx + 1) + i

    triangles = []

    for j in range(ny):
        for i in range(nx):
            v0 = vertex_id(i, j)
            v1 = vertex_id(i + 1, j)
            v2 = vertex_id(i, j + 1)
            v3 = vertex_id(i + 1, j + 1)

            # Split each square into two triangles.
            # Triangles: (v0, v1, v3) and (v0, v3, v2)

            triangles.append([v0, v1, v3])
            triangles.append([v0, v3, v2])

    triangles = np.array(triangles, dtype=int)

    return vertices, triangles


def build_edges(triangles):

    edge_dict = {}
    elem_edges = []

    # Local edges for a triangle with local vertices [0, 1, 2].
    # Edge 0: between local vertices 1 and 2
    # Edge 1: between local vertices 2 and 0
    # Edge 2: between local vertices 0 and 1
    local_edge_vertices = [(1, 2), (2, 0), (0, 1)]

    edge_to_elements = []

    for elem_id, tri in enumerate(triangles):
        current_elem_edges = []

        for local_edge_id, (a, b) in enumerate(local_edge_vertices):
            va = tri[a]
            vb = tri[b]

            edge_key = tuple(sorted((va, vb)))

            if edge_key not in edge_dict:
                edge_id = len(edge_dict)
                edge_dict[edge_key] = edge_id
                edge_to_elements.append([])

            edge_id = edge_dict[edge_key]
            edge_to_elements[edge_id].append(elem_id)
            current_elem_edges.append(edge_id)

        elem_edges.append(current_elem_edges)

    edges = np.zeros((len(edge_dict), 2), dtype=int)

    for edge_key, edge_id in edge_dict.items():
        edges[edge_id, :] = edge_key

    elem_edges = np.array(elem_edges, dtype=int)

    return edges, elem_edges, edge_to_elements


def classify_edges(edge_to_elements):
    """
    Classify edges as boundary or interior edges.

    Boundary edge: adjacent to exactly one triangle.
    Interior edge: adjacent to exactly two triangles.
    """

    boundary_edges = []
    interior_edges = []

    for edge_id, elems in enumerate(edge_to_elements):
        if len(elems) == 1:
            boundary_edges.append(edge_id)
        elif len(elems) == 2:
            interior_edges.append(edge_id)
        else:
            raise ValueError(
                f"Edge {edge_id} has {len(elems)} adjacent elements. "
                "This should not happen for a valid triangular mesh."
            )

    return np.array(boundary_edges, dtype=int), np.array(interior_edges, dtype=int)


def assign_trace_dofs(edges, boundary_edges):
    """
    Assign trace degrees of freedom for u_hat.

    For the simplified p = 1 HDG method, u_hat is linear on each edge.
    Therefore, each edge has 2 local trace DOFs.
    """

    num_edges = edges.shape[0]

    edge_trace_dofs = np.zeros((num_edges, 2), dtype=int)

    for e in range(num_edges):
        edge_trace_dofs[e, 0] = 2 * e
        edge_trace_dofs[e, 1] = 2 * e + 1

    num_trace_dofs = 2 * num_edges
    is_boundary_trace_dof = np.zeros(num_trace_dofs, dtype=bool)

    for e in boundary_edges:
        dofs = edge_trace_dofs[e, :]
        is_boundary_trace_dof[dofs] = True

    return edge_trace_dofs, is_boundary_trace_dof


def plot_mesh(vertices, triangles, edges, boundary_edges, interior_edges, filename):
    """
    Plot the triangular mesh and label edge types.

    Boundary edges are drawn thicker.
    Interior edges are drawn thinner.
    """

    plt.figure(figsize=(6, 6))

    # Draw triangles.
    for tri in triangles:
        pts = vertices[tri]
        closed_pts = np.vstack([pts, pts[0]])
        plt.plot(closed_pts[:, 0], closed_pts[:, 1], linewidth=0.8)

    # Draw boundary edges thicker.
    for e in boundary_edges:
        v0, v1 = edges[e]
        x = [vertices[v0, 0], vertices[v1, 0]]
        y = [vertices[v0, 1], vertices[v1, 1]]
        plt.plot(x, y, linewidth=2.5)

    plt.gca().set_aspect("equal")
    plt.title("Triangular Mesh and Boundary Skeleton")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()


def print_mesh_summary(vertices, triangles, edges, elem_edges,
                       boundary_edges, interior_edges,
                       edge_trace_dofs, is_boundary_trace_dof):
    """
    Summary of the mesh and trace DOF information.
    """

    num_vertices = vertices.shape[0]
    num_triangles = triangles.shape[0]
    num_edges = edges.shape[0]
    num_boundary_edges = len(boundary_edges)
    num_interior_edges = len(interior_edges)
    num_trace_dofs = edge_trace_dofs.size
    num_boundary_trace_dofs = np.count_nonzero(is_boundary_trace_dof)
    num_interior_trace_dofs = num_trace_dofs - num_boundary_trace_dofs

    print()
    print("============================================================")
    print("HDG 2D Poisson: Mesh Skeleton Summary")
    print("============================================================")
    print(f"Number of vertices:              {num_vertices}")
    print(f"Number of triangles:             {num_triangles}")
    print(f"Number of edges:                 {num_edges}")
    print(f"Number of boundary edges:        {num_boundary_edges}")
    print(f"Number of interior edges:        {num_interior_edges}")
    print()
    print("Trace space information for p = 1:")
    print(f"Trace DOFs per edge:             2")
    print(f"Total trace DOFs:                {num_trace_dofs}")
    print(f"Boundary trace DOFs:             {num_boundary_trace_dofs}")
    print(f"Interior trace DOFs:             {num_interior_trace_dofs}")
    print("============================================================")
    print()

    print("First few vertices:")
    print(vertices[:min(5, num_vertices)])
    print()

    print("First few triangles:")
    print(triangles[:min(5, num_triangles)])
    print()

    print("First few edges:")
    print(edges[:min(5, num_edges)])
    print()

    print("First few element-to-edge connections:")
    print(elem_edges[:min(5, num_triangles)])
    print()


# ============================================================
# Reference element geometry, basis functions, and quadrature
# ============================================================


def triangle_geometry(vertices, tri):
    """
    Compute geometric data for a triangle
    """

    coords = vertices[tri]

    x0, y0 = coords[0]
    x1, y1 = coords[1]
    x2, y2 = coords[2]

    # Mapping from reference triangle:
    # x = x0 + J[:,0] * xi + J[:,1] * eta
    J = np.array([
        [x1 - x0, x2 - x0],
        [y1 - y0, y2 - y0]
    ], dtype=float)

    detJ = np.linalg.det(J)
    area = 0.5 * abs(detJ)

    if area <= 0:
        raise ValueError("Triangle has non positive area.")

    invJ = np.linalg.inv(J)

    # Reference P1 basis gradients:
    # phi0 = 1 - xi - eta
    # phi1 = xi
    # phi2 = eta
    grad_phi_ref = np.array([
        [-1.0, -1.0],
        [1.0, 0.0],
        [0.0, 1.0]
    ])

    grad_phi = grad_phi_ref @ invJ

    return coords, area, J, invJ, grad_phi


def triangle_quadrature():
    """
    Quadrature rule on the reference triangle.

    3 point degree 2 exact quadrature rule.

    Reference triangle:
        (xi, eta), xi >= 0, eta >= 0, xi + eta <= 1.
    """

    quad_pts = np.array([
        [1.0 / 6.0, 1.0 / 6.0],
        [2.0 / 3.0, 1.0 / 6.0],
        [1.0 / 6.0, 2.0 / 3.0]
    ])

    quad_wts = np.array([
        1.0 / 6.0,
        1.0 / 6.0,
        1.0 / 6.0
    ])

    return quad_pts, quad_wts


def eval_p1_basis(xi_eta):
    """
    Evaluate P1 basis functions on the reference triangle.
    """

    xi, eta = xi_eta

    phi = np.array([
        1.0 - xi - eta,
        xi,
        eta
    ])

    return phi


def reference_to_physical(coords, xi_eta):
    """
    Map a point from the reference triangle to a physical triangle.
    """

    phi = eval_p1_basis(xi_eta)
    x = phi @ coords

    return x


def edge_geometry(vertices, edge):
    """
    Compute geometric data for an edge.
    """

    v0, v1 = edge
    x0 = vertices[v0]
    x1 = vertices[v1]

    edge_vec = x1 - x0
    length = np.linalg.norm(edge_vec)

    if length <= 0:
        raise ValueError("Edge has non-positive length.")

    tangent = edge_vec / length

    return x0, x1, length, tangent


def edge_quadrature():
    """
    Two-point Gauss quadrature on the interval [0,1].
    """

    # Standard two-point Gauss rule on [-1,1]:
    # points = +/- 1/sqrt(3), weights = 1.
    # Mapped to [0,1]:
    # s = (r + 1)/2, weight = 1/2.

    r = 1.0 / np.sqrt(3.0)

    s_pts = np.array([
        0.5 * (1.0 - r),
        0.5 * (1.0 + r)
    ])

    s_wts = np.array([
        0.5,
        0.5
    ])

    return s_pts, s_wts


def eval_edge_p1_basis(s):
    """
    Evaluate P1 basis functions on an edge parameterized by s in [0,1].
    """

    return np.array([
        1.0 - s,
        s
    ])

# ============================================================
# Manufactured solution and source term
# ============================================================


def exact_solution(x, y):
    """
    Exact solution for the manufactured Poisson problem.

        u(x,y) = sin(pix) sin(piy)

    satisfying u = 0 on the boundary of the unit square.
    """

    return np.sin(np.pi * x) * np.sin(np.pi * y)


def source_function(x, y):
    """
    Source term for -Delta u = f when u(x,y) = sin(pi x) sin(pi y).
    """

    return 2.0 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y)


def eval_p1_basis_physical(coords, x):
    """
    Evaluate P1 basis functions on a physical triangle.
    """

    x0 = coords[0]

    J = np.array([
        [coords[1, 0] - coords[0, 0], coords[2, 0] - coords[0, 0]],
        [coords[1, 1] - coords[0, 1], coords[2, 1] - coords[0, 1]]
    ])

    xi_eta = np.linalg.solve(J, x - x0)

    return eval_p1_basis(xi_eta)


def local_edge_outward_normal(coords, local_edge_id):
    """
    Compute outward unit normal for a local triangle edge.

    Triangle vertices are ordered counterclockwise.
    """

    local_edge_vertices = [(1, 2), (2, 0), (0, 1)]

    a, b = local_edge_vertices[local_edge_id]

    xa = coords[a]
    xb = coords[b]

    tangent = xb - xa
    length = np.linalg.norm(tangent)

    if length <= 0:
        raise ValueError("Local edge has non-positive length.")

    tangent = tangent / length

    normal = np.array([tangent[1], -tangent[0]])

    return normal


def assemble_local_hdg_matrix(vertices, triangles, edges, elem_edges, elem_id, tau=1.0):
    """
    Assemble the local HDG matrix for one triangle.

    Unknown ordering on one element:

        [u_0, u_1, u_2,
         qx_0, qx_1, qx_2,
         qy_0, qy_1, qy_2]

    The local matrix has size 9 x 9.

    The local trace vector has 6 DOFs: 2 trace DOFs per edge x 3 edges.
    """

    tri = triangles[elem_id]
    coords, area, J, invJ, grad_phi = triangle_geometry(vertices, tri)

    detJ = abs(np.linalg.det(J))

    A = np.zeros((9, 9))
    B = np.zeros((9, 6))
    F = np.zeros(9)

    # ------------------------------------------------------------
    # Volume integrals
    # ------------------------------------------------------------

    quad_pts, quad_wts = triangle_quadrature()

    for qp, w_ref in zip(quad_pts, quad_wts):
        phi = eval_p1_basis(qp)
        x_phys = reference_to_physical(coords, qp)

        x, y = x_phys
        f_val = source_function(x, y)

        weight = w_ref * detJ

        # Load vector for the scalar equation:
        # (v, f)_K
        for i in range(3):
            F[i] += weight * phi[i] * f_val

        # Matrix terms:
        for i in range(3):
            for j in range(3):
                # Coupling from qx_j to scalar test v_i
                A[i, 3 + j] += weight * phi[i] * grad_phi[j, 0]

                # Coupling from qy_j to scalar test v_i
                A[i, 6 + j] += weight * phi[i] * grad_phi[j, 1]

        # Second equation:
        for i in range(3):
            for j in range(3):
                # qx test row, u trial column
                A[3 + i, j] += weight * grad_phi[i, 0] * phi[j]

                # qy test row, u trial column
                A[6 + i, j] += weight * grad_phi[i, 1] * phi[j]

                # - (w, q)_K terms for qx and qy
                A[3 + i, 3 + j] += -weight * phi[i] * phi[j]
                A[6 + i, 6 + j] += -weight * phi[i] * phi[j]

    # ------------------------------------------------------------
    # Boundary integrals over the three local edges
    # ------------------------------------------------------------

    s_pts, s_wts = edge_quadrature()

    for local_edge_id in range(3):
        global_edge_id = elem_edges[elem_id, local_edge_id]
        edge = edges[global_edge_id]

        x0, x1, edge_length, tangent = edge_geometry(vertices, edge)
        normal = local_edge_outward_normal(coords, local_edge_id)

        for s, w_1d in zip(s_pts, s_wts):
            x_phys = (1.0 - s) * x0 + s * x1

            phi = eval_p1_basis_physical(coords, x_phys)
            psi = eval_edge_p1_basis(s)

            weight = w_1d * edge_length

            # Boundary contribution to A_uu:
            for i in range(3):
                for j in range(3):
                    A[i, j] += weight * tau * phi[i] * phi[j]

            # Coupling to trace unknown u_hat:
            for a in range(2):
                trace_col = 2 * local_edge_id + a

                for i in range(3):
                    # Scalar test equation
                    B[i, trace_col] += weight * tau * phi[i] * psi[a]

                    # qx test equation: n dot (e_x phi_i) = n_x phi_i
                    B[3 + i, trace_col] += weight * normal[0] * phi[i] * psi[a]

                    # qy test equation: n dot (e_y phi_i) = n_y phi_i
                    B[6 + i, trace_col] += weight * normal[1] * phi[i] * psi[a]

    return A, B, F


def assemble_local_trace_mass(vertices, triangles, edges, elem_edges, elem_id, tau=1.0):
    """
    Assemble the local trace mass/stabilization matrix.
    """

    D = np.zeros((6, 6))

    s_pts, s_wts = edge_quadrature()

    for local_edge_id in range(3):
        global_edge_id = elem_edges[elem_id, local_edge_id]
        edge = edges[global_edge_id]

        x0, x1, edge_length, tangent = edge_geometry(vertices, edge)

        for s, w_1d in zip(s_pts, s_wts):
            psi = eval_edge_p1_basis(s)
            weight = w_1d * edge_length

            for a in range(2):
                row = 2 * local_edge_id + a

                for b in range(2):
                    col = 2 * local_edge_id + b
                    D[row, col] += weight * tau * psi[a] * psi[b]

    return D


def get_local_trace_dofs(elem_edges, edge_trace_dofs, elem_id):
    """
    Get the six global trace DOF indices associated with one triangle.
    """

    local_trace_dofs = []

    for local_edge_id in range(3):
        global_edge_id = elem_edges[elem_id, local_edge_id]
        dofs = edge_trace_dofs[global_edge_id]

        local_trace_dofs.append(dofs[0])
        local_trace_dofs.append(dofs[1])

    return np.array(local_trace_dofs, dtype=int)


def assemble_global_trace_system(vertices, triangles, edges, elem_edges,
                                 edge_trace_dofs, is_boundary_trace_dof,
                                 tau=1.0):
    """
    Assemble the global HDG trace system.

    The global unknown is u_hat on the mesh skeleton.

    Since we are using homogeneous Dirichlet boundary data, the boundary
    trace values are fixed to zero so we only solve for interior
    trace DOFs.
    """

    num_trace_dofs = edge_trace_dofs.size

    K_global = np.zeros((num_trace_dofs, num_trace_dofs))
    rhs_global = np.zeros(num_trace_dofs)

    num_elements = triangles.shape[0]

    for elem_id in range(num_elements):
        A_loc, B_loc, F_loc = assemble_local_hdg_matrix(
            vertices,
            triangles,
            edges,
            elem_edges,
            elem_id,
            tau=tau
        )

        D_loc = assemble_local_trace_mass(
            vertices,
            triangles,
            edges,
            elem_edges,
            elem_id,
            tau=tau
        )

        # Local elimination:
        #
        # x_K = [u_K, qx_K, qy_K]^T
        #
        # A_loc x_K = F_loc + B_loc lambda_K
        #
        # Therefore:
        #
        # x_K = A_loc^{-1} F_loc + A_loc^{-1} B_loc lambda_K

        Ainv_B = np.linalg.solve(A_loc, B_loc)
        Ainv_F = np.linalg.solve(A_loc, F_loc)

        # The global condition enforces continuity/conservation of the
        # numerical normal flux:

        K_loc = B_loc.T @ Ainv_B - D_loc
        rhs_loc = -B_loc.T @ Ainv_F

        local_trace_dofs = get_local_trace_dofs(
            elem_edges,
            edge_trace_dofs,
            elem_id
        )

        # Assemble into global matrix/vector.
        for a_local, a_global in enumerate(local_trace_dofs):
            rhs_global[a_global] += rhs_loc[a_local]

            for b_local, b_global in enumerate(local_trace_dofs):
                K_global[a_global, b_global] += K_loc[a_local, b_local]

    # Homogeneous Dirichlet boundary condition:
    # u_hat = 0 on boundary edges.
    free_dofs = np.where(~is_boundary_trace_dof)[0]

    K_free = K_global[np.ix_(free_dofs, free_dofs)]
    rhs_free = rhs_global[free_dofs]

    uhat = np.zeros(num_trace_dofs)

    uhat[free_dofs] = np.linalg.solve(K_free, rhs_free)

    return uhat, K_free, rhs_free, free_dofs



# ============================================================
# Local recovery, error computation, and plotting
# ============================================================


def exact_flux(x, y):
    """
    Exact flux q = -grad(u) for

        u(x,y) = sin(pi x) sin(pi y).

    thus,

        q_x = -pi cos(pi x) sin(pi y),
        q_y = -pi sin(pi x) cos(pi y).
    """

    qx = -np.pi * np.cos(np.pi * x) * np.sin(np.pi * y)
    qy = -np.pi * np.sin(np.pi * x) * np.cos(np.pi * y)

    return np.array([qx, qy])


def recover_local_solutions(vertices, triangles, edges, elem_edges,
                            edge_trace_dofs, uhat, tau=1.0):
    """
    Recover local element unknowns u_h and q_h from the solved trace u_hat.
    """

    num_elements = triangles.shape[0]
    local_solutions = np.zeros((num_elements, 9))

    for elem_id in range(num_elements):
        A_loc, B_loc, F_loc = assemble_local_hdg_matrix(
            vertices,
            triangles,
            edges,
            elem_edges,
            elem_id,
            tau=tau
        )

        local_trace_dofs = get_local_trace_dofs(
            elem_edges,
            edge_trace_dofs,
            elem_id
        )

        uhat_loc = uhat[local_trace_dofs]
        rhs_loc = F_loc + B_loc @ uhat_loc
        x_loc = np.linalg.solve(A_loc, rhs_loc)
        local_solutions[elem_id, :] = x_loc

    return local_solutions


def compute_l2_errors(vertices, triangles, local_solutions):
    """
    Compute approximate L2 errors for u_h and q_h.
    """

    u_error_sq = 0.0
    q_error_sq = 0.0
    u_norm_sq = 0.0
    q_norm_sq = 0.0

    quad_pts, quad_wts = triangle_quadrature()

    for elem_id, tri in enumerate(triangles):
        coords, area, J, invJ, grad_phi = triangle_geometry(vertices, tri)
        detJ = abs(np.linalg.det(J))

        coeffs = local_solutions[elem_id]

        u_coeff = coeffs[0:3]
        qx_coeff = coeffs[3:6]
        qy_coeff = coeffs[6:9]

        for qp, w_ref in zip(quad_pts, quad_wts):
            phi = eval_p1_basis(qp)
            x_phys = reference_to_physical(coords, qp)

            x, y = x_phys

            u_ex = exact_solution(x, y)
            q_ex = exact_flux(x, y)

            u_h = phi @ u_coeff
            qx_h = phi @ qx_coeff
            qy_h = phi @ qy_coeff
            q_h = np.array([qx_h, qy_h])

            weight = w_ref * detJ

            u_error_sq += weight * (u_ex - u_h) ** 2
            q_error_sq += weight * np.dot(q_ex - q_h, q_ex - q_h)

            u_norm_sq += weight * u_ex ** 2
            q_norm_sq += weight * np.dot(q_ex, q_ex)

    u_error = np.sqrt(u_error_sq)
    q_error = np.sqrt(q_error_sq)
    u_norm = np.sqrt(u_norm_sq)
    q_norm = np.sqrt(q_norm_sq)

    return u_error, q_error, u_norm, q_norm


def plot_recovered_solution(vertices, triangles, local_solutions, filename):
    """
    Plot a piecewise constant visualization of the recovered u_h.
    """

    cell_values = np.zeros(triangles.shape[0])

    for elem_id in range(triangles.shape[0]):
        u_coeff = local_solutions[elem_id, 0:3]
        cell_values[elem_id] = np.mean(u_coeff)

    plt.figure(figsize=(7, 6))

    plt.tripcolor(
        vertices[:, 0],
        vertices[:, 1],
        triangles,
        facecolors=cell_values,
        edgecolors="k"
    )

    plt.gca().set_aspect("equal")
    plt.colorbar(label="Recovered element-average $u_h$")
    plt.title("Recovered HDG Solution")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

# ============================================================
# Full solver and convergence study
# ============================================================


def solve_hdg_poisson(nx, ny, tau=1.0, make_plots=False, output_dir="output"):
    """
    Solve the HDG Poisson problem on an nx by ny triangular mesh.
    """

    vertices, triangles = generate_unit_square_mesh(nx, ny)

    edges, elem_edges, edge_to_elements = build_edges(triangles)
    boundary_edges, interior_edges = classify_edges(edge_to_elements)

    edge_trace_dofs, is_boundary_trace_dof = assign_trace_dofs(
        edges,
        boundary_edges
    )

    uhat, K_free, rhs_free, free_dofs = assemble_global_trace_system(
        vertices,
        triangles,
        edges,
        elem_edges,
        edge_trace_dofs,
        is_boundary_trace_dof,
        tau=tau
    )

    local_solutions = recover_local_solutions(
        vertices,
        triangles,
        edges,
        elem_edges,
        edge_trace_dofs,
        uhat,
        tau=tau
    )

    u_error, q_error, u_norm, q_norm = compute_l2_errors(
        vertices,
        triangles,
        local_solutions
    )

    if make_plots:
        os.makedirs(output_dir, exist_ok=True)

        mesh_plot_file = os.path.join(output_dir, f"mesh_N{nx}.png")
        solution_plot_file = os.path.join(output_dir, f"solution_N{nx}.png")

        plot_mesh(
            vertices,
            triangles,
            edges,
            boundary_edges,
            interior_edges,
            mesh_plot_file
        )

        plot_recovered_solution(
            vertices,
            triangles,
            local_solutions,
            solution_plot_file
        )

    h = 1.0 / nx

    result = {
        "N": nx,
        "h": h,
        "num_vertices": vertices.shape[0],
        "num_triangles": triangles.shape[0],
        "num_edges": edges.shape[0],
        "num_trace_dofs": edge_trace_dofs.size,
        "num_free_trace_dofs": len(free_dofs),
        "u_error": u_error,
        "q_error": q_error,
        "relative_u_error": u_error / u_norm,
        "relative_q_error": q_error / q_norm,
        "cond_K": np.linalg.cond(K_free),
    }

    return result


def compute_rates(errors):
    """
    Compute convergence rates from a list of errors.
    """

    rates = [None]

    for i in range(1, len(errors)):
        rate = np.log(errors[i - 1] / errors[i]) / np.log(2.0)
        rates.append(rate)

    return rates


def run_convergence_study(N_values, tau=1.0, output_dir="output"):
    """
    Run the HDG solver on a sequence of meshes and print/save convergence data.
    """

    os.makedirs(output_dir, exist_ok=True)

    results = []

    print()
    print("============================================================")
    print("Running HDG convergence study")
    print("============================================================")

    for N in N_values:
        print(f"Solving for N = {N}...")

        make_plots = (N == N_values[-1])

        result = solve_hdg_poisson(
            nx=N,
            ny=N,
            tau=tau,
            make_plots=make_plots,
            output_dir=output_dir
        )

        results.append(result)

        print(
            f"  h = {result['h']:.6e}, "
            f"u error = {result['u_error']:.6e}, "
            f"q error = {result['q_error']:.6e}"
        )

    u_errors = [r["u_error"] for r in results]
    q_errors = [r["q_error"] for r in results]

    u_rates = compute_rates(u_errors)
    q_rates = compute_rates(q_errors)

    print()
    print("============================================================")
    print("Convergence table")
    print("============================================================")
    print(
        f"{'N':>6} {'h':>12} {'Trace DOFs':>12} "
        f"{'||u-u_h||':>16} {'rate':>10} "
        f"{'||q-q_h||':>16} {'rate':>10}"
    )

    lines = []
    header = (
        "N,h,trace_dofs,u_error,u_rate,q_error,q_rate,"
        "relative_u_error,relative_q_error,cond_K\n"
    )
    lines.append(header)

    for i, result in enumerate(results):
        u_rate_str = "---" if u_rates[i] is None else f"{u_rates[i]:.4f}"
        q_rate_str = "---" if q_rates[i] is None else f"{q_rates[i]:.4f}"

        print(
            f"{result['N']:6d} "
            f"{result['h']:12.6e} "
            f"{result['num_free_trace_dofs']:12d} "
            f"{result['u_error']:16.6e} "
            f"{u_rate_str:>10} "
            f"{result['q_error']:16.6e} "
            f"{q_rate_str:>10}"
        )

        csv_line = (
            f"{result['N']},"
            f"{result['h']},"
            f"{result['num_free_trace_dofs']},"
            f"{result['u_error']},"
            f"{'' if u_rates[i] is None else u_rates[i]},"
            f"{result['q_error']},"
            f"{'' if q_rates[i] is None else q_rates[i]},"
            f"{result['relative_u_error']},"
            f"{result['relative_q_error']},"
            f"{result['cond_K']}\n"
        )

        lines.append(csv_line)

    csv_file = os.path.join(output_dir, "convergence_results.csv")

    with open(csv_file, "w") as f:
        f.writelines(lines)

    print()
    print(f"Saved convergence data to: {csv_file}")

    plot_convergence(results, output_dir)

    return results


def plot_convergence(results, output_dir):
    """
    Save a log-log convergence plot for u and q errors.
    """

    h_values = np.array([r["h"] for r in results])
    u_errors = np.array([r["u_error"] for r in results])
    q_errors = np.array([r["q_error"] for r in results])

    plt.figure(figsize=(7, 5))

    plt.loglog(h_values, u_errors, marker="o", label=r"$\|u-u_h\|_{L^2}$")
    plt.loglog(h_values, q_errors, marker="s", label=r"$\|\mathbf{q}-\mathbf{q}_h\|_{L^2}$")

    ref_h = h_values
    ref_u = u_errors[-1] * (ref_h / ref_h[-1]) ** 2
    ref_q = q_errors[-1] * (ref_h / ref_h[-1]) ** 2

    plt.loglog(ref_h, ref_u, linestyle="--", label="reference slope 2")
    plt.loglog(ref_h, ref_q, linestyle=":", label="reference slope 2")

    plt.gca().invert_xaxis()
    plt.xlabel(r"Mesh size $h$")
    plt.ylabel("Error")
    plt.title("HDG Convergence Study")
    plt.legend()
    plt.grid(True, which="both")
    plt.tight_layout()

    plot_file = os.path.join(output_dir, "convergence.png")
    plt.savefig(plot_file, dpi=300)
    plt.close()

    print(f"Saved convergence plot to: {plot_file}")

def main():
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)

    tau = 1.0

    # First, run one detailed test on a coarse mesh.
    nx = 4
    ny = 4

    print()
    print("============================================================")
    print("Single mesh diagnostic run")
    print("============================================================")

    vertices, triangles = generate_unit_square_mesh(nx, ny)

    edges, elem_edges, edge_to_elements = build_edges(triangles)
    boundary_edges, interior_edges = classify_edges(edge_to_elements)

    edge_trace_dofs, is_boundary_trace_dof = assign_trace_dofs(
        edges,
        boundary_edges
    )

    print_mesh_summary(
        vertices,
        triangles,
        edges,
        elem_edges,
        boundary_edges,
        interior_edges,
        edge_trace_dofs,
        is_boundary_trace_dof
    )

    # Basic geometry check.
    print("Testing geometry on the first triangle...")
    first_tri = triangles[0]
    coords, area, J, invJ, grad_phi = triangle_geometry(vertices, first_tri)

    print(f"First triangle area: {area}")
    print("Sum of basis gradients, should be close to [0, 0]:")
    print(np.sum(grad_phi, axis=0))
    print()

    # Local matrix check.
    print("Testing local HDG matrix assembly on the first triangle...")

    A_loc, B_loc, F_loc = assemble_local_hdg_matrix(
        vertices,
        triangles,
        edges,
        elem_edges,
        elem_id=0,
        tau=tau
    )

    print(f"Local HDG matrix A shape: {A_loc.shape}")
    print(f"Local trace coupling matrix B shape: {B_loc.shape}")
    print(f"Local load vector F shape: {F_loc.shape}")
    print(f"Symmetry check ||A - A^T||: {np.linalg.norm(A_loc - A_loc.T)}")
    print(f"Condition number of local matrix A: {np.linalg.cond(A_loc)}")
    print()

    print("Solving HDG system on coarse mesh...")

    result = solve_hdg_poisson(
        nx=nx,
        ny=ny,
        tau=tau,
        make_plots=True,
        output_dir=output_dir
    )

    print("Single mesh error summary:")
    print(f"N = {result['N']}")
    print(f"h = {result['h']}")
    print(f"Free trace DOFs = {result['num_free_trace_dofs']}")
    print(f"||u - u_h||_L2 = {result['u_error']}")
    print(f"||q - q_h||_L2 = {result['q_error']}")
    print(f"Relative u error = {result['relative_u_error']}")
    print(f"Relative q error = {result['relative_q_error']}")
    print()

    N_values = [4, 8, 16, 32]

    run_convergence_study(
        N_values=N_values,
        tau=tau,
        output_dir=output_dir
    )

if __name__ == "__main__":
    main()