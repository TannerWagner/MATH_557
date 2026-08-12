from dolfin import *
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation


class UD(UserExpression):
    # g(x,y) = x(1-x) on y=0, and 0 otherwise
    def eval(self, values, x):
        val = 0.0
        if near(x[1], 0.0):
            val = x[0] * (1.0 - x[0])
        values[0] = val

    def value_shape(self):
        return ()


def boundary(x, on_boundary):
    return on_boundary


class F2(UserExpression):
    # f = 0 on subdomain 1, f = 7.5 on subdomain 2
    def __init__(self, subdomains, **kwargs):
        super().__init__(**kwargs)
        self.subdomains = subdomains

    def eval_cell(self, values, x, ufc_cell):
        values[0] = 0.0
        if self.subdomains[ufc_cell.index] == 2:
            values[0] = 7.5

    def value_shape(self):
        return ()


def save_solution_plot(mesh, u, filename, title):
    coords = mesh.coordinates()
    cells = mesh.cells()

    X = coords[:, 0]
    Y = coords[:, 1]
    Z = u.compute_vertex_values(mesh)

    triang = Triangulation(X, Y, cells)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_trisurf(triang, Z)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("u")

    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def solve_case(case_number):
    mesh = Mesh("dom.xml")
    subdomains = MeshFunction("size_t", mesh, "dom_physical_region.xml")

    V = FunctionSpace(mesh, "CG", 1)

    g = UD(degree=2)
    bc = DirichletBC(V, g, boundary)

    u = TrialFunction(V)
    v = TestFunction(V)

    a = dot(grad(u), grad(v)) * dx

    if case_number == 1:
        f = Constant(0.0)
    elif case_number == 2:
        f_c = F2(subdomains, degree=0)
        V_dg = FunctionSpace(mesh, "DG", 0)
        f = Function(V_dg)
        f.interpolate(f_c)
    else:
        raise ValueError("case_number must be 1 or 2")

    L = f * v * dx

    uh = Function(V)
    solve(a == L, uh, bc)

    filename = f"dolfin_case_{case_number}.png"
    title = f"DOLFIN FEM Solution, Case {case_number}"
    save_solution_plot(mesh, uh, filename, title)

    print(f"Saved plot: {filename}")


def main():
    solve_case(1)
    solve_case(2)


if __name__ == "__main__":
    main()