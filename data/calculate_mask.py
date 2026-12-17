"""Write the Fourier-space mask file of the roman_kl dataset.

A mask file has one line per data-vector entry, "index value", with
value 1.0 for an entry the likelihood uses and 0.0 for one it ignores
(chi2 sums over the 1.0 entries only). The script writes ones.mask to
chains/calculate_mask/ by default. Use --output-dir to choose another
folder. tests/frozen/data/ keeps its own pinned copy.

The layout of roman_kl_3x2.dataset has n_cl = 20 multipole bands,
log-spaced between l = 20 and 4000, 10 lens and 10 source tomographic
bins, and no per-band scale cuts. The entries are ordered shear blocks,
then galaxy-galaxy lensing (ggl) blocks, then clustering blocks, 20
bands per block. ggl_exclude drops every pair whose lens index >=
source index:

    55 shear + 45 ggl + 10 clustering = 110 blocks x 20 = 2200 entries

To run (from projects/roman_kl/data/, any Python with numpy):

    python calculate_mask.py
"""
import argparse
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path(__file__).resolve().parent.parent / "chains/calculate_mask",
    help="folder for the generated mask",
)
output_dir = parser.parse_args().output_dir
output_dir.mkdir(parents=True, exist_ok=True)

# ---- input: must equal n_cl, lens_ntomo and source_ntomo of data/*.dataset
N_CL   = 20  # Number of C_ell bins (log-spaced in [l_min, l_max])
N_LENS = 10  # Number of lens tomographic bins
N_SRC  = 10  # Number of source tomographic bins

# ---- derived sizes: the shear pairs (i, j) with i <= j number
# N_SRC (N_SRC + 1)/2
N_SHEAR = int(N_SRC * (N_SRC + 1) / 2)  # 55 shear blocks

def nblocks(ggl_exclude):
  """Count the blocks of one layout: shear, then ggl, then clustering.

  Arguments:
    ggl_exclude = the excluded [lens, source] pairs, as in the yaml key.

  Returns:
    N_SHEAR + (N_LENS*N_SRC - len(ggl_exclude)) + N_LENS, an int.
  """
  return N_SHEAR + (N_LENS * N_SRC - len(ggl_exclude)) + N_LENS

def save_mask(
    filename,  # output path
    mask,  # one zero or one per data-vector entry
):
  """Write one mask file: "index value" lines, the value printed as 1.0 or 0.0.

  np.column_stack pairs the entry indices 0, 1, 2, ... with the mask
  values as the two columns of the file.

  Arguments:
    filename = output path.
    mask     = 1D array of 0.0 and 1.0, one value per data-vector entry.

  Returns:
    nothing; the file is overwritten.
  """
  np.savetxt(
      filename,
      np.column_stack((np.arange(0, len(mask)), mask)),
      fmt='%d %1.1f',
  )

# ---- 2200 entries = 110 blocks x 20 bands
# ggl_exclude of the likelihood yamls: the list comprehension gives [i, j]
# for every lens i and every source j <= i, 1 + 2 + ... + 10 = 55 pairs
GGL_EXCLUDE = [[i, j] for i in range(N_LENS) for j in range(i + 1)]
NDATA = nblocks(GGL_EXCLUDE) * N_CL

# ones.mask: every entry of the layout kept (roman_kl_3x2.dataset)
save_mask(output_dir / "ones.mask", np.ones(NDATA))
