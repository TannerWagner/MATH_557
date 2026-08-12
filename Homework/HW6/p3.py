import math


def f(y):
    return math.sin(2.0 * math.pi * y)


def fp(y):
    return 2.0 * math.pi * math.cos(2.0 * math.pi * y)


def exact_solution(t):
    return (1.0 / math.pi) * math.atan(math.exp(2.0 * math.pi * t))


def backward_euler_primal(N, T=1.0, y0=0.25, tol=1e-14, max_iter=50):
    """
    Solves y' = sin(2*pi*y) using the dG(0) method (backward Euler)
    """
    k = T / N
    t_values = [i * k for i in range(N + 1)]
    Y = [0.0 for _ in range(N + 1)]
    Y[0] = y0

    for n in range(1, N + 1):
        yn = Y[n - 1]

        for _ in range(max_iter):
            F = yn - Y[n - 1] - k * f(yn)
            dF = 1.0 - k * fp(yn)

            update = F / dF
            yn_new = yn - update

            if abs(update) < tol:
                yn = yn_new
                break

            yn = yn_new

        Y[n] = yn

    return t_values, Y


def cg1_adjoint(N, Y, T=1.0):
    """
    Solves the adjoint equation using cG(1) (trapezoidal method)
    """
    k = T / N
    Z = [0.0 for _ in range(N + 1)]
    Z[N] = 1.0

    for n in range(N, 0, -1):
        a_n = fp(Y[n])

        numerator = 1.0 + 0.5 * k * a_n
        denominator = 1.0 - 0.5 * k * a_n

        Z[n - 1] = (numerator / denominator) * Z[n]

    return Z


def compute_error_estimate(N, Y, Z, T=1.0):
    """
    Computes e = sum f(Y_n) * k/2 * (Z_n - Z_{n-1}).
    """
    k = T / N
    e = 0.0

    for n in range(1, N + 1):
        e += f(Y[n]) * 0.5 * k * (Z[n] - Z[n - 1])

    return e


def run_experiment(N_values):
    T = 1.0
    y0 = 0.25
    y_true_T = exact_solution(T)

    print(
        f"{'N':<8}"
        f"{'Y_N':<12}"
        f"{'true error':<16}"
        f"{'e':<16}"
        f"{'effectivity':<12}"
    )
    print("-" * 64)

    for N in N_values:
        t, Y = backward_euler_primal(N, T=T, y0=y0)
        Z = cg1_adjoint(N, Y, T=T)
        e = compute_error_estimate(N, Y, Z, T=T)

        true_error = y_true_T - Y[-1]

        if abs(true_error) > 1e-15:
            effectivity = abs(e) / abs(true_error)
        else:
            effectivity = float("nan")

        print(
            f"{N:<8d}"
            f"{Y[-1]:<12.5f}"
            f"{true_error:<16.4e}"
            f"{e:<16.4e}"
            f"{effectivity:<12.4f}"
        )

if __name__ == "__main__":
    N_values = [5, 10, 20, 40]
    run_experiment(N_values)