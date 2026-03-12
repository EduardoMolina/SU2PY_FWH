"""
vtu2bin.py — Convert SU2 SURFACE_PARAVIEW VTU output to FWH binary format.

Usage:
    python vtu2bin.py --vtuDir /path/to/vtu/files [--arrayName Pressure]

Fixes applied (Python 3 port):
    C1: Fixed Python 2 print syntax (lines 24, 32-35)
    C2: Fixed Python 2 print syntax (lines 32-35)
    C3: Removed hardcoded absolute path (/home/emolina/temp/Lagoon/WMLES)
    C4: Added argparse CLI so any directory can be passed without editing source
    C5: Compatible with Python 3 port of SU2_FWH_Numba (PR #3)
"""

import argparse
import glob

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

from SU2_FWH_Numba import write_binary_fwh


def ReadArrayFromVtu(file_name, array_name):
    """Read a named point data array from a VTU file."""
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(file_name)
    reader.Update()
    data = reader.GetOutput()

    n_arrays = reader.GetNumberOfPointArrays()
    array_idx = None
    for i in range(n_arrays):
        if reader.GetPointArrayName(i) == array_name:
            array_idx = i
            break

    if array_idx is None:
        available = [reader.GetPointArrayName(i) for i in range(n_arrays)]
        raise ValueError(
            f"Array '{array_name}' not found in {file_name}.\n"
            f"Available arrays: {available}"
        )

    return vtk_to_numpy(data.GetPointData().GetArray(array_idx))


def VtuToArray(vtu_dir, array_name="Pressure"):
    """Read surface pressure from all VTU files in vtu_dir and stack into array."""
    infiles = sorted(glob.glob(vtu_dir + "/surface_*.vtu"))

    if not infiles:
        raise FileNotFoundError(
            f"No surface_*.vtu files found in '{vtu_dir}'.\n"
            f"Check that OUTPUT_FILES includes SURFACE_PARAVIEW in your SU2 config."
        )

    array = None
    for cont, infile in enumerate(infiles):
        print(f"Reading: {infile}")
        pressure = ReadArrayFromVtu(infile, array_name)
        if cont == 0:
            array = np.zeros((len(infiles), len(pressure)))
        array[cont, :] = pressure

    print(f"Number of timesteps: {array.shape[0]}")
    print(f"Number of surface points: {array.shape[1]}")
    print(f"Mean pressure: {np.mean(array):.6f}")

    return {"data": array}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert SU2 SURFACE_PARAVIEW VTU output to FWH binary format."
    )
    parser.add_argument(
        "--vtuDir",
        required=True,
        help="Directory containing SU2 surface_*.vtu files",
    )
    parser.add_argument(
        "--arrayName",
        default="Pressure",
        help="Name of the point data array to extract (default: Pressure)",
    )
    args = parser.parse_args()

    data_file = VtuToArray(args.vtuDir, args.arrayName)
    write_binary_fwh(data_file)
    print("FWH binary written: fwh_bin.dat")
