import numpy as np
import matplotlib.pyplot as plt

from FEM_1D import solve_1D_Poisson, uh_eval, L2_norm_sq


def main():
    # Problem 4
    f = lambda x: 4.0 * np.pi**2 * np.cos(2.0 * np.pi * x)
    u_true = lambda x: np.cos(2.0 * np.pi * x)

    node_list = [11, 21, 41, 81, 161]

    hs = []
    errs = []

    for num_nodes in node_list:
        h = 1.0 / (num_nodes - 1)
        hs.append(h)

        # Solve FEM with non-homogeneous BCs
        u_nodes = solve_1D_Poisson(num_nodes, f, c=1.0, d=1.0)

        # error function e(x) = u(x) - u_h(x) (scalar)
        e = lambda x: u_true(x) - uh_eval(x, u_nodes)

        err_sq = L2_norm_sq(e, num_nodes, quad_n=5)
        errs.append(np.sqrt(err_sq))

    hs = np.array(hs)
    errs = np.array(errs)

    # loglog plot
    plt.figure()
    plt.loglog(hs, errs, marker="o")
    plt.gca().invert_xaxis()
    plt.xlabel("h")
    plt.ylabel(r"$\|u-u_h\|_{L^2(0,1)}$")
    plt.title("L2 Error vs h")
    plt.grid(True, which="both")
    plt.savefig("L2_convergence.png", dpi=300, bbox_inches="tight")
    # Sanity check
    C = errs[0] / (hs[0]**2)
    plt.loglog(hs, C*hs**2, "--", label=r"$O(h^2)$ reference")
    plt.legend()
    plt.show()

    # observed rate via least squares fit in log-log space
    p = np.polyfit(np.log(hs), np.log(errs), 1)
    print("Observed convergence rate (slope):", p[0])


if __name__ == "__main__":
    main()
