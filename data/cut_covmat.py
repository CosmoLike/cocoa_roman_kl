"""Keep the leading parameters of an MCMC proposal covariance file.

A .covmat file is the parameter covariance a Cobaya MCMC run uses to
shape its proposed steps: a header line "# name1 name2 ..." and then a
square matrix whose rows and columns follow that order. This script keeps
the leading ndim x ndim block and the first ndim names, for a run that
samples only those parameters.

The default input name is dc1_3x2_roman_real.covmat, resolved in the
working directory. The cut copy goes to chains/cut_covmat/ by default.
Use --input and --output to choose other paths. To run from the folder
holding the input file:

    python cut_covmat.py
"""

import argparse
from pathlib import Path

import numpy as np

# input covariance, and the file the cut copy is written to
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--input",
    type=Path,
    default=Path("dc1_3x2_roman_real.covmat"),
    help="proposal covariance input, relative to the working directory",
)
parser.add_argument(
    "--output",
    type=Path,
    default=(Path(__file__).resolve().parent.parent / "chains/cut_covmat" /
             "dc1_3x2_roman_real_cut.covmat"),
    help="cut proposal covariance output",
)
args = parser.parse_args()
fname = args.input
output_fname = args.output

cov = np.loadtxt(fname, comments='#')
# the header line split at spaces: ["#", name1, name2, ...]
with fname.open() as input_file:
    first_line = input_file.readline().split()

# number of leading parameters kept (rows, columns and header names)
ndim = 5
cov = cov[:ndim, :ndim]
newline = ' '.join(first_line[1:ndim+1])

# np.savetxt writes the kept names back as a "# ..." header line
output_fname.parent.mkdir(parents=True, exist_ok=True)
np.savetxt(
    output_fname,
    cov,
    header=newline,
    comments='#',
)
