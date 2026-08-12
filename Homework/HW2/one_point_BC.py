from dolfin import *

mesh = UnitSquareMesh(32, 32)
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

#part (c):
u_vec = uh.vector().get_local()
u_min = u_vec.min()
u_max = u_vec.max()
print("one_point_BC: u_min =", u_min, ", u_max =", u_max)

File("point_bc_solution.pvd") << uh
