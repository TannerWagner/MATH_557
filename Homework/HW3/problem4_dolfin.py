from dolfin import *
import numpy as np


def compute_rates(errors, hs):
    rates = [None]
    for k in range(1, len(errors)):
        r = np.log(errors[k-1] / errors[k]) / np.log(hs[k-1] / hs[k])
        rates.append(r)
    return rates


class KappaExpr(UserExpression):
    def eval_cell(self, values, x, cell):
        if x[0] < 0.5:
            values[0] = 1.0
        else:
            values[0] = 10.0

    def value_shape(self):
        return ()


class FPiecewiseExpr(UserExpression):
    def eval_cell(self, values, x, cell):
        if x[0] < 0.5:
            values[0] = 8.0 * np.pi**2 * np.sin(2.0*np.pi*x[0]) * np.sin(2.0*np.pi*x[1])
        else:
            values[0] = 80.0 * np.pi**2 * np.sin(2.0*np.pi*x[0]) * np.sin(2.0*np.pi*x[1])

    def value_shape(self):
        return ()


def solve_problem_a(n):
    mesh = UnitSquareMesh(n, n)
    V = FunctionSpace(mesh, "CG", 1)

    u_exact = Expression("sin(2*pi*x[0])*sin(2*pi*x[1])", degree=6, pi=np.pi)
    f = Expression("8*pi*pi*sin(2*pi*x[0])*sin(2*pi*x[1])", degree=6, pi=np.pi)

    bc = DirichletBC(V, Constant(0.0), "on_boundary")

    u = TrialFunction(V)
    v = TestFunction(V)

    a = dot(grad(u), grad(v)) * dx
    L = f * v * dx

    uh = Function(V)
    solve(a == L, uh, bc)

    err_L2 = errornorm(u_exact, uh, norm_type="L2", degree_rise=3)
    h = mesh.hmax()

    return h, err_L2, uh


def solve_problem_b(n):
    mesh = UnitSquareMesh(n, n)
    V = FunctionSpace(mesh, "CG", 1)
    V_dg = FunctionSpace(mesh, "DG", 0)

    u_exact = Expression("sin(2*pi*x[0])*sin(2*pi*x[1])", degree=6, pi=np.pi)

    kappa_expr = KappaExpr(degree=0)
    kappa = interpolate(kappa_expr, V_dg)

    f_expr = FPiecewiseExpr(degree=6)
    f = interpolate(f_expr, V_dg)

    bc = DirichletBC(V, Constant(0.0), "on_boundary")

    u = TrialFunction(V)
    v = TestFunction(V)

    a = kappa * dot(grad(u), grad(v)) * dx
    L = f * v * dx

    uh = Function(V)
    solve(a == L, uh, bc)

    err_L2 = errornorm(u_exact, uh, norm_type="L2", degree_rise=3)
    h = mesh.hmax()

    return h, err_L2, uh


def main():
    mesh_sizes = [8, 16, 32, 64]

    print("=" * 60)
    print("Problem 4(a): kappa = 1")
    hs_a = []
    errs_a = []

    for n in mesh_sizes:
        h, err, uh = solve_problem_a(n)
        hs_a.append(h)
        errs_a.append(err)
        print(f"n = {n:2d}, h = {h:.6e}, L2 error = {err:.6e}")

    rates_a = compute_rates(errs_a, hs_a)
    print("\nEstimated L2 convergence rates for part (a):")
    for n, r in zip(mesh_sizes, rates_a):
        if r is None:
            print(f"n = {n:2d}, rate = ---")
        else:
            print(f"n = {n:2d}, rate = {r:.6f}")

    print("\n" + "=" * 60)
    print("Problem 4(b): piecewise kappa")
    hs_b = []
    errs_b = []

    for n in mesh_sizes:
        h, err, uh = solve_problem_b(n)
        hs_b.append(h)
        errs_b.append(err)
        print(f"n = {n:2d}, h = {h:.6e}, L2 error = {err:.6e}")

    rates_b = compute_rates(errs_b, hs_b)
    print("\nEstimated L2 convergence rates for part (b):")
    for n, r in zip(mesh_sizes, rates_b):
        if r is None:
            print(f"n = {n:2d}, rate = ---")
        else:
            print(f"n = {n:2d}, rate = {r:.6f}")


if __name__ == "__main__":
    main()