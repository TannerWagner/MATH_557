from dolfin import *
import numpy as np
import matplotlib.pyplot as plt
import os

class ExactSolution(UserExpression):
    def eval(self, value, x):
        X = x[0]
        Y = x[1]

        Ax = X**2 * (1.0 - X)**2 * (np.exp(10.0 * X**2) - 1.0)
        Ay = Y**2 * (1.0 - Y)**2 * (np.exp(10.0 * Y**2) - 1.0)

        value[0] = 5.0 * Ax * Ay

    def value_shape(self):
        return ()


class SourceTerm(UserExpression):
    def A(self, s):
        return s**2 * (1.0 - s)**2 * (np.exp(10.0 * s**2) - 1.0)

    def App(self, s):
        P = s**2 * (1.0 - s)**2
        Pp = 2.0 * s - 6.0 * s**2 + 4.0 * s**3
        Ppp = 2.0 - 12.0 * s + 12.0 * s**2

        E = np.exp(10.0 * s**2)
        g = E - 1.0
        gp = 20.0 * s * E
        gpp = (20.0 + 400.0 * s**2) * E

        return Ppp * g + 2.0 * Pp * gp + P * gpp

    def eval(self, value, x):
        X = x[0]
        Y = x[1]

        value[0] = -5.0 * (self.App(X) * self.A(Y) + self.A(X) * self.App(Y))

    def value_shape(self):
        return ()


# QoI 

class Psi(UserExpression):
    def __init__(self, left, right, bot, top, **kwargs):
        super().__init__(**kwargs)
        self.left = left
        self.right = right
        self.bot = bot
        self.top = top

    def eval(self, value, x):
        if between(x[0], (self.left, self.right)) and between(x[1], (self.bot, self.top)):
            value[0] = 1.0
        else:
            value[0] = 0.0

    def value_shape(self):
        return ()


# Boundary condition

def boundary(x, on_boundary):
    return on_boundary


# Primal and adjoint 

def solve_primal(f, V):
    u = TrialFunction(V)
    v = TestFunction(V)

    a = inner(grad(u), grad(v)) * dx
    L = f * v * dx

    bc = DirichletBC(V, Constant(0.0), boundary)

    uh = Function(V)
    solve(a == L, uh, bc)

    return uh


def solve_adjoint(psi, V):
    phi = TrialFunction(V)
    v = TestFunction(V)

    a = inner(grad(phi), grad(v)) * dx
    L = psi * v * dx

    bc = DirichletBC(V, Constant(0.0), boundary)

    phih = Function(V)
    solve(a == L, phih, bc)

    return phih


# QoI and error

def compute_qoi(u, psi):
    return assemble(u * psi * dx)


def compute_exact_qoi():
    """
    Computes Q(u_exact) on a fine mesh.
    """
    mesh_ref = UnitSquareMesh(200, 200)
    V_ref = FunctionSpace(mesh_ref, "CG", 4)
    V0_ref = FunctionSpace(mesh_ref, "DG", 0)
    u_exact = interpolate(ExactSolution(degree=10), V_ref)
    psi_c = Psi(left=0.2, right=0.4, bot=0.2, top=0.4, degree=0)
    psi = Function(V0_ref)
    psi.interpolate(psi_c)

    return compute_qoi(u_exact, psi)


def compute_total_error_estimate(uh, phi, f):
    """
    eta = R(uh)(phi) = int f phi dx - int grad(uh) dot grad(phi) dx.
    """
    eta = assemble(f * phi * dx - inner(grad(uh), grad(phi)) * dx)
    return eta


def get_adj_based_err_indicators(uh, phi, f, mesh):
    V0 = FunctionSpace(mesh, "DG", 0)
    v0 = TestFunction(V0)

    L = (f * phi - inner(grad(uh), grad(phi))) * v0 * dx

    residuals = assemble(L)
    residuals.abs()

    dofmap = V0.dofmap()

    return residuals, dofmap


# Marking

def refine_mesh(mesh, cell_residuals, dofmap, theta=0.3):
    """
    Maximum marking strategy (Mark cell K if eta_K > theta * max_K eta_K); theta = 0.3 by default.
    """
    markers = MeshFunction("bool", mesh, mesh.topology().dim())
    markers.set_all(False)
    eta_array = cell_residuals.get_local()
    threshold = theta * max(eta_array)

    for cell in cells(mesh):
        dof = dofmap.cell_dofs(cell.index())[0]

        if cell_residuals[dof] > threshold:
            markers[cell] = True

    new_mesh = refine(mesh, markers)

    return new_mesh



def plot_mesh(mesh, level, output_dir):
    plt.figure()
    plot(mesh)
    plt.title(f"Adaptive mesh, level {level}")
    plt.savefig(f"{output_dir}/mesh_level_{level}.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_error(num_cells, true_errors, output_dir):
    plt.figure()

    plt.loglog(num_cells, true_errors, "o-", label="True QoI error")

    C = true_errors[0] * num_cells[0]
    ref = C / np.array(num_cells)
    plt.loglog(num_cells, ref, "--", label=r"$O(N^{-1})$ reference")

    plt.xlabel("Number of cells")
    plt.ylabel(r"$|Q(u)-Q(u_h)|$")
    plt.legend()
    plt.grid(True, which="both", ls="--")

    plt.savefig(f"{output_dir}/qoi_error_adaptive.png", dpi=300, bbox_inches="tight")
    plt.close()



if __name__ == "__main__":

    output_dir = "p4_output"
    os.makedirs(output_dir, exist_ok=True)

    # Initial mesh: 10 x 10 squares split into 2 triangles.
    mesh = UnitSquareMesh(10, 10)
    mesh_file = File(f"{output_dir}/adapted_meshes.pvd")
    mesh_file << mesh
    f = SourceTerm(degree=10)
    psi_c = Psi(left=0.2, right=0.4, bot=0.2, top=0.4, degree=0)
    qoi_true = compute_exact_qoi()
    num_levels = 8
    theta = 0.3
    num_cells = []
    true_errors = []
    estimates = []

    for level in range(num_levels):
        print(f"Level = {level}")

        V_primal = FunctionSpace(mesh, "CG", 1)
        V_adjoint = FunctionSpace(mesh, "CG", 4)
        V0 = FunctionSpace(mesh, "DG", 0)

        psi = Function(V0)
        psi.interpolate(psi_c)

        # Solves primal using cG(1).
        uh = solve_primal(f, V_primal)

        # Computes QoI and true error.
        qoi_h = compute_qoi(uh, psi)
        true_error = abs(qoi_true - qoi_h)

        # Solves adjoint using cG(4).
        phi = solve_adjoint(psi, V_adjoint)

        eta = abs(compute_total_error_estimate(uh, phi, f))
        cell_residuals, dofmap = get_adj_based_err_indicators(uh, phi, f, mesh)

        num_cells.append(mesh.num_cells())
        true_errors.append(true_error)
        estimates.append(eta)

        print(f"  cells        = {mesh.num_cells()}")
        print(f"  Q_h          = {qoi_h:.6e}")
        print(f"  true error   = {true_error:.6e}")
        print(f"  estimate     = {eta:.6e}")
        print(f"  effectivity  = {eta / true_error:.6e}")

        plot_mesh(mesh, level, output_dir)

        if level < num_levels - 1:
            mesh = refine_mesh(mesh, cell_residuals, dofmap, theta=theta)
            mesh_file << mesh

    plot_error(num_cells, true_errors, output_dir)

    print("\nSummary:")
    print(
        f"{'level':<8}"
        f"{'cells':<12}"
        f"{'true error':<16}"
        f"{'estimate':<16}"
        f"{'effectivity':<12}"
    )
    print("-" * 70)

    for i in range(num_levels):
        print(
            f"{i:<8d}"
            f"{num_cells[i]:<12d}"
            f"{true_errors[i]:<16.4e}"
            f"{estimates[i]:<16.4e}"
            f"{estimates[i] / true_errors[i]:<12.4f}"
        )