from dolfin import *
import numpy as np
import matplotlib.pyplot as plt


def solve_cg1_dg0(Ns=40, Nt=100, T=1.0):
    """
    Input:
    Ns : Number of spatial elements
    Nt : Number of time steps
    T : Final time

    Output:
    mesh : dolfin.Mesh
    V : dolfin.FunctionSpace
    t_mesh : array of time nodes
    U_list : FEM solutions at each time node t_n, including n=0
    """

    dt = T / Nt
    t_mesh = np.linspace(0.0, T, Nt + 1)

    # Mesh / function space:
    mesh = IntervalMesh(Ns, 0.0, 1.0)
    V = FunctionSpace(mesh, "CG", 1)

    # Boundary condition u = 0 on x = 0:
    def boundary(x, on_boundary):
        return on_boundary

    bc = DirichletBC(V, Constant(0.0), boundary)

    pi = np.pi

    # Forcing term and initial data:
    f = Expression(
        "-2*pi*sin(2*pi*x[0])*sin(2*pi*t) + "
        "4*pi*pi*sin(2*pi*x[0])*cos(2*pi*t)",
        degree=8, pi=pi, t=0.0
    )

    g = Expression("sin(2*pi*x[0])", degree=8, pi=pi)

    # Initial condition:
    U_old = interpolate(g, V)

    # Store time step solutions:
    U_list = [Function(V)]
    U_list[0].assign(U_old)

    # Variational formula for backward euler:
    U = TrialFunction(V)
    v = TestFunction(V)

    a = U * v * dx + dt * dot(grad(U), grad(v)) * dx
    A = assemble(a)
    bc.apply(A)

    # Time steps:
    for n in range(1, Nt + 1):
        t_n = t_mesh[n]
        f.t = t_n

        L = U_old * v * dx + dt * f * v * dx
        b = assemble(L)
        bc.apply(b)

        U_new = Function(V)
        solve(A, U_new.vector(), b)

        U_list.append(Function(V))
        U_list[-1].assign(U_new)

        U_old.assign(U_new)

    return mesh, V, t_mesh, U_list


def get_gauss_pts(a, b, num_gauss_pts=7):
    """
    Gaussian quadrature points and weights on [a,b].
    """
    x_s, w_s = np.polynomial.legendre.leggauss(num_gauss_pts)
    w = w_s * 0.5 * (b - a)
    x = 0.5 * (b - a) * x_s + 0.5 * (a + b)
    return x, w


def compute_spacetime_l2_error(mesh, V, U_list, t_mesh, Nt, T=1.0, quad_deg=8):
    """
    Computes ||u - U||_{L^2(0,T;L^2(Omega))}
    """
    pi = np.pi

    u_exact = Expression(
        "sin(2*pi*x[0])*cos(2*pi*t)",
        degree=quad_deg, pi=pi, t=0.0
    )

    sp_time_err_sq = 0.0

    for n in range(Nt):
        t_left = t_mesh[n]
        t_right = t_mesh[n + 1]

        # U^{n+1} on this interval for dG(0) in time:
        U_n = U_list[n + 1]

        ts, ws = get_gauss_pts(t_left, t_right, num_gauss_pts=7)

        val = 0.0
        for k in range(len(ts)):
            t_g = ts[k]
            w_g = ws[k]
            u_exact.t = t_g

            err_form = (u_exact - U_n) ** 2 * dx
            val += w_g * assemble(err_form)

        sp_time_err_sq += val

    return np.sqrt(sp_time_err_sq)


def compute_rates(hs, errs):
    """
    Computes convergence rates.
    """
    rates = []
    for i in range(1, len(errs)):
        rate = np.log(errs[i] / errs[i - 1]) / np.log(hs[i] / hs[i - 1])
        rates.append(rate)
    return rates


def run_time_convergence_study(T=1.0):
    """
    Considers Ns = 200 and Nt = [5,10,20,40].
    """
    Ns = 200
    Nts = [5, 10, 20, 40]

    dts = []
    errs = []

    print("\nTime convergence study:")
    print("Ns fixed at", Ns)

    for Nt in Nts:
        mesh, V, t_mesh, U_list = solve_cg1_dg0(Ns=Ns, Nt=Nt, T=T)
        err = compute_spacetime_l2_error(mesh, V, U_list, t_mesh, Nt, T=T)

        dt = T / Nt
        dts.append(dt)
        errs.append(err)

        print(f"Nt = {Nt:4d}, dt = {dt:.6f}, error = {err:.12e}")

    rates = compute_rates(dts, errs)
    for i in range(1, len(Nts)):
        print(f"rate from Nt={Nts[i-1]} to Nt={Nts[i]}: {rates[i-1]:.6f}")

    plt.figure()
    plt.loglog(dts, errs, marker='o')
    plt.xlabel(r'$\Delta t$')
    plt.ylabel(r'$L^2(0,T;L^2(\Omega))$ error')
    plt.title('Time Convergence Study')
    plt.grid(True, which="both")
    plt.savefig("time_convergence.png", dpi=300, bbox_inches="tight")

    return dts, errs, rates


def run_space_convergence_study(T=1.0):
    """
    Fix Nt = 4000 and vary Ns = [5,10,20,40].
    """
    Nt = 4000
    Nss = [5, 10, 20, 40]

    hs = []
    errs = []

    print("\nSpace convergence study:")
    print("Nt fixed at", Nt)

    for Ns in Nss:
        mesh, V, t_mesh, U_list = solve_cg1_dg0(Ns=Ns, Nt=Nt, T=T)
        err = compute_spacetime_l2_error(mesh, V, U_list, t_mesh, Nt, T=T)

        h = 1.0 / Ns
        hs.append(h)
        errs.append(err)

        print(f"Ns = {Ns:4d}, h = {h:.6f}, error = {err:.12e}")

    rates = compute_rates(hs, errs)
    for i in range(1, len(Nss)):
        print(f"rate from Ns={Nss[i-1]} to Ns={Nss[i]}: {rates[i-1]:.6f}")

    plt.figure()
    plt.loglog(hs, errs, marker='o')
    plt.xlabel(r'$h$')
    plt.ylabel(r'$L^2(0,T;L^2(\Omega))$ error')
    plt.title('Space Convergence Study')
    plt.grid(True, which="both")
    plt.savefig("space_convergence.png", dpi=300, bbox_inches="tight")

    return hs, errs, rates


if __name__ == "__main__":
    T = 1.0
    mesh, V, t_mesh, U_list = solve_cg1_dg0(Ns=40, Nt=100, T=T)
    print("Computed", len(U_list), "time levels.")

    dts, time_errs, time_rates = run_time_convergence_study(T=T)
    hs, space_errs, space_rates = run_space_convergence_study(T=T)

    plt.show()