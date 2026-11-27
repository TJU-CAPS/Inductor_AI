"""
FEA_data_generator.py — automated batch FEA simulation of the EC-type inductor.

Automated dataset-construction script described in the paper (Sec. II-A):
open the parametric Ansys Maxwell project `inductor_1.aedt`, import the input
sample table (the CSV written by `Inputs_generator.py`) as ONE Optimetrics
parametric sweep, and solve all samples in a single batch run.

The Maxwell project is fully parameterized by the design variables
(dc1, dc2, ht, c, lg1, Nx, Ny, i, f + the litz-wire selector `mathindex`),
including the TDK PC95 B-H curve, the litz-wire definitions and the
winding/loss/matrix setup, so no manual editing is needed.

Usage:
    python FEA_data_generator.py --input input_samples.csv --name sweep0
    python FEA_data_generator.py --input input_samples.csv --non-graphical

After solving, the results (Matrix1.L / StrandedLossAC / CoreLoss per sample)
are exported from Maxwell's result tables and merged with the inputs to form
the dataset (X, Y), as e.g. in `Dataset/L_all_train.csv`.

Requirements: Ansys Electronics Desktop 2025 R1+, PyAEDT (pip install ansys-aedt-core).
"""

import argparse
import os
import tempfile

import pandas as pd
from ansys.aedt.core import Maxwell3d

# ----------------------------- configuration -----------------------------
AEDT_VERSION = "2025.1"       # Ansys Electronics Desktop version
NUM_CORES = 4                 # solver CPU cores
PROJECT_FILE = "inductor_1.aedt"
DESIGN_NAME = "inductor1"


def prepare_sweep_csv(input_csv):
    """Convert the sampler output into the CSV format expected by Maxwell's
    parametric import: one column per variable, values with units, and the
    `mathindex` litz selector given as its 0-based array index
    (`lizt_sweep` = [copper_lizt_c_1, _1.5, ..., _4.5] -> c = 1...4.5 mm)."""
    df = pd.read_csv(input_csv)

    if df["mathindex"].dtype == object:
        df["mathindex"] = df["mathindex"].map(
            lambda s: int(round((float(str(s).replace("copper_lizt_c_", "")) - 1.0) / 0.5)))

    tmp_csv = os.path.join(tempfile.gettempdir(), "sweep_import.csv")
    df.to_csv(tmp_csv, index=False)
    return tmp_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True,
                        help="sample table CSV from Inputs_generator.py "
                             "(columns: dc1,Nx,Ny,c,f,dc2,ht,lg1,i,mathindex)")
    parser.add_argument("--name", default="sweep0", help="name of the Optimetrics setup")
    parser.add_argument("--non-graphical", action="store_true", help="run AEDT without GUI")
    args = parser.parse_args()

    # --- open the parametric Maxwell project ---
    m3d = Maxwell3d(
        project=os.path.abspath(PROJECT_FILE),
        design=DESIGN_NAME,
        solution_type="EddyCurrent",
        version=AEDT_VERSION,
        non_graphical=args.non_graphical,
        new_desktop=False,
    )
    m3d.modeler.model_units = "mm"

    # --- add the whole sample table as one parametric sweep ---
    sweep_csv = prepare_sweep_csv(args.input)
    m3d.parametrics.add_from_file(sweep_csv, name=args.name)
    print(f"Parametric setup '{args.name}' imported from: {args.input}")

    # --- solve all samples ---
    m3d.save_project()
    m3d.analyze(cores=NUM_CORES, use_auto_settings=False, blocking=True)
    print("Batch simulation finished.")

    m3d.save_project()
    m3d.release_desktop()


if __name__ == "__main__":
    main()
