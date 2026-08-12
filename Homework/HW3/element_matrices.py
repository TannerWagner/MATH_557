import numpy as np

def local_element_matrices(triangle_vertices, f_value):
    
    x1, y1 = triangle_vertices[0]
    x2, y2 = triangle_vertices[1]
    x3, y3 = triangle_vertices[2]

    # Jacobian of the affine map from reference triangle to physical triangle
    J = np.array([
        [x2 - x1, x3 - x1],
        [y2 - y1, y3 - y1]
    ], dtype=float)

    detJ = np.linalg.det(J)
    abs_detJ = abs(detJ)

    # Gradients of the reference basis functions of the standard triangle
    grad_lambda = np.array([
        [-1.0, -1.0],  
        [ 1.0,  0.0],  
        [ 0.0,  1.0]
    ])

    # Gradients of physical basis functions: grad(phi_i) = J^{-T} grad(lambda_i)
    J_inv_T = np.linalg.inv(J).T
    grad_phi = np.array([J_inv_T @ grad_lambda[i] for i in range(3)])

    # Local stiffness matrix
    area = abs_detJ / 2.0

    A_loc = np.zeros((3, 3), dtype=float)
    for i in range(3):
        for j in range(3):
            A_loc[i, j] = np.dot(grad_phi[j], grad_phi[i]) * area

    # Local load vector
    b_loc = np.full(3, f_value * area / 3.0, dtype=float)

    return A_loc, b_loc
