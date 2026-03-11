"""
Corrected normals for square cylinder — flat face normals, not radial.
"""
import vtk
from vtk.util.numpy_support import vtk_to_numpy
import numpy as np

filename = '/home/riddhi/SU2/TestCases/unsteady/square_cylinder/surface_flow_00001.vtu'
reader = vtk.vtkXMLUnstructuredGridReader()
reader.SetFileName(filename)
reader.Update()
data = reader.GetOutput()
coords = vtk_to_numpy(data.GetPoints().GetData())
npts = len(coords)

# Square cylinder: assign normals based on which face each point is on
# Face detection: dominant coordinate determines face
normals = np.zeros((npts, 3))
for i, (x, y, z) in enumerate(coords):
    ax, ay = abs(x), abs(y)
    if ax >= ay:  # left or right face
        normals[i] = [np.sign(x), 0, 0]
    else:          # top or bottom face
        normals[i] = [0, np.sign(y), 0]

dS = np.ones(npts) * (4.0 / npts)
cn = np.column_stack([coords, normals, dS])
np.savetxt('/home/riddhi/SU2PY_FWH/CoordinatesNormals.dat', cn)
print(f"Written: {npts} panels")
print("Sample normals:")
for i in [0, 50, 100, 150]:
    print(f"  coord={coords[i,:2]} → normal={normals[i,:2]}")

observers = np.array([
    [ 0.0, 10.0, 0.0],
    [10.0,  0.0, 0.0],
    [ 0.0,-10.0, 0.0],
    [-10.0, 0.0, 0.0],
])
np.savetxt('/home/riddhi/SU2PY_FWH/Observers.dat', observers)
print("Written: Observers.dat")
