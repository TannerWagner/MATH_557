import numpy as np

def read_mesh(vertices_file="vertices.dat", elements_file="elements.dat"):
    
    vertices = np.loadtxt(vertices_file, dtype=float)
    elements = np.loadtxt(elements_file, dtype=int)

    return vertices, elements
