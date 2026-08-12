from dolfin import *

mesh = UnitSquareMesh(32, 32)
V = FunctionSpace(mesh, "CG", 1)

u = TrialFunction(V)
v = TestFunction(V)
f = Constant(1.0)

a = dot(grad(u), grad(v)) * dx
L = f * v * dx

def bottom_boundary(x, on_boundary):
    return on_boundary and near(x[1], 0.0)

bc = DirichletBC(V, Constant(0.0), bottom_boundary)

uh = Function(V)
solve(a == L, uh, bc)

# part (c):
u_vec = uh.vector().get_local()
u_min = u_vec.min()
u_max = u_vec.max()
print("bot_BC: u_min =", u_min, ", u_max =", u_max)

File("bot_bc_solution.pvd") << uh
