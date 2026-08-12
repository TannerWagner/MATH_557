from dolfin import *

Ns = [16, 64, 256, 512]   # so h = 1/N
results = []

for N in Ns:
    mesh = UnitSquareMesh(N, N)
    V = FunctionSpace(mesh, "CG", 1)

    u = TrialFunction(V)
    v = TestFunction(V)
    f = Constant(1.0)

    a = dot(grad(u), grad(v)) * dx
    L = f * v * dx

    def point_bc(x, on_boundary):
        return near(x[0], 0.0) and near(x[1], 0.0)

    bc = DirichletBC(V, Constant(0.0), point_bc, method="pointwise")

    uh = Function(V)
    solve(a == L, uh, bc)

    u_vec = uh.vector().get_local()
    u_min = u_vec.min()
    u_max = u_vec.max()

    h = 1.0 / N
    results.append((h, u_min, u_max))
    print(f"one_point_BC: N={N}, h={h:g}, u_min={u_min:.16e}, u_max={u_max:.16e}")

with open("one_point_BC_minmax_table.txt", "w") as f:
    f.write("h u_min u_max\n")
    for (h, u_min, u_max) in results:
        f.write(f"{h:g} {u_min:.16e} {u_max:.16e}\n")
