# Table of contents <a name="table_of_contents"></a>

1. [Running Cosmolike projects (Basic instructions)](#roman_kl_running_cosmolike_projects)
    1. [Running the examples](#running_examples)
    2. [Non-Limber galaxy clustering](#non-limber-galaxy-clustering)
2. [Baryonic feedback on EXAMPLE_EVALUATE1](#roman_kl_baryonic_feedback)
3. [Running Hybrid Cosmolike-ML emulators](#roman_kl_examples_emul2)
    1. [Hybrid example files](#emul2_example_files)
    2. [Cobaya MCMC](#emul2_mcmc)
    3. [Minimization and profiles](#emul2_min_profiles)
    4. [Nautilus](#emul2_nautilus)
    5. [MPI across nodes](#mpi_across_nodes)
4. [Unit tests](#unit_tests)
5. [Computing covariances](#computing_covariances)
6. [Exploring notebooks](#notebooks)
7. [Appendices about accuracy settings and priors](#appendix_accuracy)
    1. [FAQ: Which accuracy settings are available?](#accuracy)
    2. [FAQ: Which accuracy settings should I choose?](#accuracy_choice)
    3. [FAQ: Which prior cuts do the examples apply?](#accuracy_prior_cuts)
    4. [FAQ: Which priors does EuclidEmulator2 need?](#ee2_priors)

## Running Cosmolike projects (Basic instructions) <a name="roman_kl_running_cosmolike_projects"></a> 

The likelihood class YAMLs set `skip_unused_cb_power: false` to keep the
linear cold-matter and baryon spectrum $`P_{cb}`$ available to notebook
and direct halo calls. An optical-only sampler without HOD galaxy power
or halo-model intrinsic alignments may set `skip_unused_cb_power: true`
in its likelihood block to omit that unused table. HOD and halo-alignment
models still request $`P_{cb}`$ when they need it.

From `Cocoa/Readme` instructions:

> [!Note]
> `setup_cocoa.sh` and `compile_cocoa.sh` install the cosmolike projects that `set_installation_options.sh` selects: a commented `IGNORE_*_CODE` key enables a project, and an active key skips it. The shipped file enables roman_kl. Uncomment its `IGNORE_COSMOLIKE_ROMAN_KL_CODE=1` key to skip it.
> 
>     [Adapted from Cocoa/set_installation_options.sh shell script]
>     #export IGNORE_COSMOLIKE_LSST_Y1_CODE=1
>     #export IGNORE_COSMOLIKE_DES_3PCF_CODE=1
>     #export IGNORE_COSMOLIKE_DES_Y3_CODE=1
>     #export IGNORE_COSMOLIKE_DESXPLANCK_CODE=1
>     #export IGNORE_COSMOLIKE_ROMAN_FOURIER_CODE=1
>     #export IGNORE_COSMOLIKE_ROMAN_REAL_CODE=1
>     # WARNING: des_y6 is not production ready.
>     #export IGNORE_COSMOLIKE_DES_Y6_CODE=1
>     (...)
>     # Private CosmoLike projects
>     #export IGNORE_COSMOLIKE_LSSTY1XDESI_CODE=1
>     #export IGNORE_COSMOLIKE_ROMAN_KL_CODE=1
>     # Generic project for testing CosmoLike cluster code.
>     # DES cluster data are maintained in the DES Y6 project.
>     #export IGNORE_COSMOLIKE_DES_CLUSTER_CODE=1
>     (...)
>     export ROMAN_KL_URL="https://github.com/SBU-COSMOLIKE/cocoa_roman_kl.git"
>     export ROMAN_KL_NAME="roman_kl"
>     export ROMAN_KL_GIT_BRANCH="lowrank_fftlog"
>
> The shipped file pins each project to a branch. To select another revision, set
> only one of its `GIT_COMMIT`, `GIT_BRANCH` or `GIT_TAG` keys: a commit takes
> precedence over a branch, and a branch over a tag.

> [!NOTE]
> If users want to recompile cosmolike, there is no need to rerun the Cocoa general scripts. Instead, run the following three commands:
>
>      source start_cocoa.sh
>
> and
> 
>      source ./installation_scripts/setup_cosmolike_projects.sh
>
> and
> 
>       source ./installation_scripts/compile_all_projects.sh
> 
> or (in case users just want to compile roman_kl project)
>
>       source ./projects/roman_kl/scripts/compile_roman_kl.sh

### Running the examples <a name="running_examples"></a>

To run the example

 **Step :one:**: activate the cocoa Conda environment,  and the private Python environment 

      conda activate cocoa

and

      source start_cocoa.sh
 
 **Step :two:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux
    
        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)
    
        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

 **Step :three:**: The folder `projects/roman_kl` contains examples. So, run the `cobaya-run` on the first example following the commands below.

> [!Warning] 
> (Linux only) In some HPC nodes, `numa` can cause you problems. If that is the case,
> replace `numa` with `slot`

- **One model evaluation**:

  - Linux

        "${CONDA_PREFIX}"/bin/mpirun -n 1 --oversubscribe \
          --mca pml ob1 --mca btl vader,tcp,self \
          --bind-to core:overload-allowed --report-bindings \
          --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
          cobaya-run ./projects/roman_kl/EXAMPLE_EVALUATE1.yaml -f

  - macOS (arm)

        mpirun -n 1 --oversubscribe \
          cobaya-run ./projects/roman_kl/EXAMPLE_EVALUATE1.yaml -f

- **MCMC (Metropolis-Hastings Algorithm)**:

  - Linux

        "${CONDA_PREFIX}"/bin/mpirun -n 4 --oversubscribe \
          --mca pml ob1 --mca btl vader,tcp,self \
          --bind-to core:overload-allowed --report-bindings \
          --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
          cobaya-run ./projects/roman_kl/mcmc/EXAMPLE_MCMC1.yaml -f

  - macOS (arm)

        mpirun -n 4 --oversubscribe \
          cobaya-run ./projects/roman_kl/mcmc/EXAMPLE_MCMC1.yaml -f

`EXAMPLE_EVALUATE2.yaml` and `mcmc/EXAMPLE_MCMC2.yaml` run the 3×2pt
configuration; `EXAMPLE_EVALUATE3.yaml` and `mcmc/EXAMPLE_MCMC3.yaml` add
w0waCDM dark energy to it (`w` ($`w_0`$) in $`U[-2, -0.01]`$ and `w0pwa`
($`w_0+w_a`$) in $`U[-3, -0.4)`$).


### Non-Limber galaxy clustering <a name="non-limber-galaxy-clustering"></a>

The Roman KL forecast uses 20 clustering bands in each of ten narrow
spectroscopic lens bins. The Limber approximation can miss appreciable clustering even
at multipoles where it works well for galaxy–shear. The joint likelihood
therefore uses non-Limber projection for all measured clustering bands.
Galaxy–shear keeps its FKEM handoff at multipole 225.

FKEM projects a separable linear matter spectrum and adds the nonlinear
correction using Limber. The Roman KL clustering calculation instead uses
a singular value decomposition (SVD) of the square root of the nonlinear
galaxy power. Each term is a function of wavenumber times a function of
redshift, which can be projected with FFTLog. The two terms are computed
at each model point and add no nuisance parameters.

SVD changes the density
contribution. Redshift-space distortions and magnification retain their FKEM
treatment. Power at two different redshifts is approximated by the geometric
mean of their equal-redshift powers.

MCMC uses SVD rank 2, a clustering cap of 4000 and radial boost 4.
The highest measured band center is about 3500. Joint chain
reweighting uses boost 8 to refine both clustering and galaxy–shear.

On the same ten saved changing points after warm-up at four OpenMP threads
and one BLAS thread,
cap 4000 took 0.069% longer for the complete evaluation and 2.44% longer
for the CosmoLike component relative to cap 600, with the same galaxy–shear
controls. This measured complete-evaluation difference supports keeping all
measured clustering bands for MCMC in this workload.
[Saved cap timings](tests/data_vector/figures/nonlimber_bias/rank2_limit_timing_summary.json)
The [non-Limber checks](tests/data_vector/README.md#nonlimber_checks)
give the cap, rank and radial comparisons and their reproduction commands.

![Clustering projection and radial accuracy](tests/data_vector/figures/nonlimber_reference_summary.png)

**Figure 1.** Clustering prediction distances of FKEM at caps 225 and
4000 and of SVD rank 2 at radial boosts 4 (MCMC) and 8 (reweighting),
against SVD rank 16 at cap 4000 and radial boost 16.

In Figure 1, at 25 broad and 25 joint Fisher-focused ΛCDM and nuisance draws,
color shows the squared prediction difference weighted by the inverse survey
covariance, $`\Delta\chi^2`$, against SVD rank 16 at cap 4000 and radial boost
16. CAMB settings stay fixed in this projection comparison. The accuracy
target is below 0.2. Values above 1 share the top color.

MCMC passed all 25 focused draws and 24 of 25 broad draws. Reweighting passed all 50.
The focused draws set the MCMC accuracy floor; the broad draw above 0.2
guides postprocessing. The all-band MCMC cap is a measured robustness
choice under the saved timing comparison above.
All four panels keep galaxy–shear at cap 225. Curves enclose 68% and 95%
of the marginalized two-parameter Fisher forecast.

# Baryonic feedback on EXAMPLE_EVALUATE1 <a name="roman_kl_baryonic_feedback"></a>

`EXAMPLE_EVALUATE1.yaml` can apply an external baryonic feedback suppression to the
matter power spectrum via the `bfmt` theory block (SP(k), BCEmu, Flamingo, BACCOemu,
or BCemu2025). By default, the example runs without feedback.

**Step :one:**: ensure the lines below are commented out in `set_installation_options.sh`
before running `setup_cocoa.sh` and `compile_cocoa.sh`. *By default, these lines should
be commented out, but it is worth checking*.

      [Adapted from Cocoa/set_installation_options.sh shell script]
      #export IGNORE_PYSPK_CODE=1     # SP(k)
      #export IGNORE_BCEMU_CODE=1     # BCEmu
      #export IGNORE_FBRE_CODE=1      # FlamingoBaryonResponseEmulator
      #export IGNORE_BACCOEMU_CODE=1  # BACCOemu
      #export IGNORE_BFMT_CODE=1      # Baryon Feedback Theory Block

**Step :two:**: in `EXAMPLE_EVALUATE1.yaml`, uncomment the `bfmt` theory block and select
the model:

      theory:
        bfmt:
          baryon_model: 2 # 1 = SP(k), 2 = BCEmu, 3 = FlamingoEmulator, 4 = BACCOemu, 5 = BCemu2025

**Step :three:**: set `external_baryon_suppression: True` on the `roman_kl.cosmic_shear`
likelihood block.

**Step :four:**: uncomment the selected model's parameters in the `params` block and in
the `sampler: evaluate: override` block (the example carries a commented block for each
model).

> [!TIP]
> For the sampled parameters of each model, their validity ranges, and the `bfmt`
> options, see `Cocoa/external_modules/code/baryon_suppression/README.md`.

> [!NOTE]
> Section 5 of [EXAMPLE_EVALUATE1.ipynb](EXAMPLE_EVALUATE1.ipynb),
> **Baryonic feedback from the `bfmt` theory block**, runs six of these methods
> (the three SP(k) relations, BCEmu, Flamingo and BCemu2025) through the `bfmt`
> block at the fiducial point of `EXAMPLE_EVALUATE1.yaml`. It needs the packages
> of the first step above; see [Exploring notebooks](#notebooks).

# Running Hybrid Cosmolike-ML emulators <a name="roman_kl_examples_emul2"></a>

The examples that vary dark energy use the CPL equation of state
$`w(a)=w_0+w_a(1-a)`$, where $a$ is the scale factor, so $`w_0+w_a`$ is
its early-time value. They enforce $`w_0+w_a < -0.4`$, the recommended
upper limit for the linear matter-power emulator. Fixed $\Lambda$CDM uses
$`w_0+w_a=-1`$.

> [!NOTE]
> These hybrid examples remain experimental. The checks below verify the
> workflow; assess emulator accuracy and posterior convergence for your analysis.

The `EXAMPLE_EMUL2` examples emulate the background expansion and matter
power spectra. CosmoLike still computes the survey projections, bias and
intrinsic-alignment contributions. Changing n(z) or nuisance parameters does
not require retraining a survey data-vector network.

The shared theory networks live in `external_modules/data/emultrf`. Install
them through the main Cocoa emulator recipe (Cocoa's main README, section "Running Hybrid Cosmolike-ML emulators").
These networks assume **mnu = 0.06 eV**; do not sample neutrino mass. Their
cold-matter power approximation is not a calibrated massive-neutrino halo
model. Check their training range before widening cosmological priors.

We assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

**Step :one:**: activate Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:**: Select the number of OpenMP cores (below, we set it to 4).

  - Linux

        export OMP_NUM_THREADS=4; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=4; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :three:**: remove GPU access on Linux; these examples use the CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Step :four:**: evaluate the first hybrid example.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 1 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        cobaya-run ./projects/roman_kl/EXAMPLE_EMUL2_EVALUATE1.yaml --force

- macOS (arm)

      mpirun -n 1 --oversubscribe \
        cobaya-run ./projects/roman_kl/EXAMPLE_EMUL2_EVALUATE1.yaml --force


The YAML selects the CPU for the distance emulator. Keep BLAS at one thread
per MPI rank (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`); on macOS also
use `VECLIB_MAXIMUM_THREADS=1`. The Python sampler entry points set these
BLAS limits before importing numerical libraries.

### Hybrid example files <a name="emul2_example_files"></a>

**Table 1.** Hybrid example files of the three configurations.

| Example | Configuration 1 | Configuration 2 | Configuration 3 |
|---|---|---|---|
| Fixed evaluation | [EXAMPLE_EMUL2_EVALUATE1.yaml](EXAMPLE_EMUL2_EVALUATE1.yaml) | [EXAMPLE_EMUL2_EVALUATE2.yaml](EXAMPLE_EMUL2_EVALUATE2.yaml) | [EXAMPLE_EMUL2_EVALUATE3.yaml](EXAMPLE_EMUL2_EVALUATE3.yaml) |
| Cobaya MCMC | [EXAMPLE_EMUL2_MCMC1.yaml](mcmc/EXAMPLE_EMUL2_MCMC1.yaml) | [EXAMPLE_EMUL2_MCMC2.yaml](mcmc/EXAMPLE_EMUL2_MCMC2.yaml) | [EXAMPLE_EMUL2_MCMC3.yaml](mcmc/EXAMPLE_EMUL2_MCMC3.yaml) |
| Annealed minimization | [EXAMPLE_EMUL2_MINIMIZE1.py](min/EXAMPLE_EMUL2_MINIMIZE1.py) | [EXAMPLE_EMUL2_MINIMIZE2.py](min/EXAMPLE_EMUL2_MINIMIZE2.py) | [EXAMPLE_EMUL2_MINIMIZE3.py](min/EXAMPLE_EMUL2_MINIMIZE3.py) |
| Parameter profile | [EXAMPLE_EMUL2_PROFILE1.py](prof/EXAMPLE_EMUL2_PROFILE1.py) | [EXAMPLE_EMUL2_PROFILE2.py](prof/EXAMPLE_EMUL2_PROFILE2.py) | [EXAMPLE_EMUL2_PROFILE3.py](prof/EXAMPLE_EMUL2_PROFILE3.py) |
| Nautilus sampling | [EXAMPLE_EMUL2_NAUTILUS1.py](mcmc/EXAMPLE_EMUL2_NAUTILUS1.py) | [EXAMPLE_EMUL2_NAUTILUS2.py](mcmc/EXAMPLE_EMUL2_NAUTILUS2.py) | [EXAMPLE_EMUL2_NAUTILUS3.py](mcmc/EXAMPLE_EMUL2_NAUTILUS3.py) |
| CAMB reweighting | [EXAMPLE_POST1.yaml](post/EXAMPLE_POST1.yaml) | [EXAMPLE_POST2.yaml](post/EXAMPLE_POST2.yaml) | [EXAMPLE_POST3.yaml](post/EXAMPLE_POST3.yaml) |

Configuration **1** uses `roman_kl.cosmic_shear`, NLA, and `roman_kl_3x2.dataset`.
Configuration **2** uses `roman_kl.combo_3x2pt`, NLA, and `roman_kl_3x2.dataset`.
Configuration **3** is configuration 2 with `w` ($`w_0`$) and `w0pwa`
($`w_0+w_a`$) sampled: w0waCDM dark energy with $`w_0`$ in $`U[-2, -0.01]`$
and $`w_0+w_a`$ in $`U[-3, -0.4)`$.

The minimization, profile and Nautilus scripts live in `min/`, `prof/` and
`mcmc/` and read the corresponding `EXAMPLE_EMUL2_EVALUATE1.yaml`, `2.yaml` or
`3.yaml` at the project root; `--input` selects another evaluate YAML. A
finished Nautilus chain is reweighted with the same `post/` YAMLs as the MCMC
chains (the note under the hybrid MCMC steps).

They require `cocoa_hybrid_sampling.py` from the matching shared core
revision. They do not maintain separate embedded cosmologies. `--check` evaluates
the specified fiducial and prints the sampled parameter order without sampling.
Use an unused `--outroot` for a new run. Nautilus can continue a matching
unfinished checkpoint at the same prefix with `--resume`.

### Cobaya MCMC <a name="emul2_mcmc"></a>

With Cocoa activated in Bash from `cocoa/Cocoa/`, run the first MCMC
example. Use configuration 2 for the second likelihood listed above and
configuration 3 for its w0waCDM variant. Check chain convergence before
interpreting posterior constraints.

**Step :one:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: remove GPU access on Linux; these examples use the CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Step :three:**: start Cobaya's hybrid MCMC.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 4 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        cobaya-run ./projects/roman_kl/mcmc/EXAMPLE_EMUL2_MCMC1.yaml

- macOS (arm)

      mpirun -n 4 --oversubscribe \
        cobaya-run ./projects/roman_kl/mcmc/EXAMPLE_EMUL2_MCMC1.yaml

**Step :four:**: reweight the finished chain with CAMB.

`post/EXAMPLE_POST1.yaml` recomputes every saved sample with CAMB at the
settings of `EXAMPLE_EVALUATE1.yaml`, multiplies its weight by the
new-to-old posterior ratio, and writes the result beside the chain with
the suffix `.post.camb`. The chain must be finished, and the source
chain's priors (the emulator caps and, for configurations 2 and 3, the
amplitude cut) stay in force.

Reweight every EMUL2 chain of this project
before quoting constraints: the emulator moves the 3×2pt $`\chi^2`$ by
0.63 at the fiducial, above the $`\Delta\chi^2 < 0.2`$ accuracy rule.
Replace 1 with 2 or 3 to choose the configuration.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 1 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        cobaya-run ./projects/roman_kl/post/EXAMPLE_POST1.yaml

- macOS (arm)

      mpirun -n 1 --oversubscribe \
        cobaya-run ./projects/roman_kl/post/EXAMPLE_POST1.yaml

> [!NOTE]
> To reweight a Nautilus chain, edit the `output:` key of the post YAML to
> `./projects/roman_kl/chains/EXAMPLE_EMUL2_NAUTILUS1` (or the run's
> `--outroot`). Do not pass `--output`: it names the destination of the
> reweighted rows, not the source chain. Samples far from the fiducial can
> receive reweighted weights that round to zero; cobaya drops those rows,
> so check the post log's "Effective number of weighted samples".

### Minimization and profiles <a name="emul2_min_profiles"></a>

We assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

**Step :one:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: remove GPU access on Linux; these examples use the CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Step :three:**: check the hybrid setup before a long run.

```bash
python ./projects/roman_kl/min/EXAMPLE_EMUL2_MINIMIZE1.py --check
```

**Step :four:**: search for a minimum.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 21 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR \
        -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
        -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH -x CLIK_DATA \
        -x CLIK_PLUGIN -x CUDA_VISIBLE_DEVICES --mca mpi_yield_when_idle 1 \
        --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        python ./projects/roman_kl/min/EXAMPLE_EMUL2_MINIMIZE1.py --nstw 200 --outroot hybrid_min1

- macOS (arm)

      mpirun -n 12 --oversubscribe \
        python ./projects/roman_kl/min/EXAMPLE_EMUL2_MINIMIZE1.py --nstw 200 --outroot hybrid_min1


**Step :five:**: profile `ns` using that saved minimum.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 21 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR \
        -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
        -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH -x CLIK_DATA \
        -x CLIK_PLUGIN -x CUDA_VISIBLE_DEVICES --mca mpi_yield_when_idle 1 \
        --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        python ./projects/roman_kl/prof/EXAMPLE_EMUL2_PROFILE1.py --profile ns --nstw 200 --numpts 11 --factor 1 --minfile ./projects/roman_kl/chains/hybrid_min1.json --outroot hybrid_profile1

- macOS (arm)

      mpirun -n 12 --oversubscribe \
        python ./projects/roman_kl/prof/EXAMPLE_EMUL2_PROFILE1.py --profile ns --nstw 200 --numpts 11 --factor 1 --minfile ./projects/roman_kl/chains/hybrid_min1.json --outroot hybrid_profile1


The annealed Emcee search follows the DES × Planck template. Its objective
is **−2 log posterior**, including nuisance and cosmological priors; the
profile is therefore a penalized profile, not a pure likelihood profile.
`--nstw` sets steps per walker per temperature. More steps and independent
starts are needed to assess whether a minimum is reliable.

Pass a sampled parameter name with `--profile`, such as `--profile ns`.
`--factor` gives the half-width in proposal standard deviations, clipped to
the prior bounds. `--cov` accepts a covariance whose header lists the sampled
parameters in order; without it, the prior covariance sets the proposal.
The minimum JSON must come from the same evaluate YAML and parameter order.
Older plain-text minimum files are not accepted. Set any additional priors
in the input YAML; these scripts do not insert hidden cosmological priors.

### Nautilus <a name="emul2_nautilus"></a>

We assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

**Step :one:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: remove GPU access on Linux; these examples use the CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Step :three:**: run Nautilus as an independent sampling example.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 90 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR \
        -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
        -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH -x CLIK_DATA \
        -x CLIK_PLUGIN -x CUDA_VISIBLE_DEVICES --mca mpi_yield_when_idle 1 \
        --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        python ./projects/roman_kl/mcmc/EXAMPLE_EMUL2_NAUTILUS1.py --nlive 1000 --neff 15000 --outroot hybrid_nautilus1

- macOS (arm)

      mpirun -n 12 --oversubscribe \
        python ./projects/roman_kl/mcmc/EXAMPLE_EMUL2_NAUTILUS1.py --nlive 1000 --neff 15000 --outroot hybrid_nautilus1

> [!Warning]
> A Nautilus proposal is a candidate parameter point. Nautilus can reject
> proposals before evaluating the likelihood. These rejections can dominate
> runtime when sampling many parameters and leave the evaluation count flat.
>
> For roughly 50 or more sampled parameters (`N_dim`), the original paper
> cautions that “we do not expect the current version of nautilus to work well”.
> The paper tested version 0.7 and describes a practical limit that depends
> on the likelihood. [Original Nautilus paper, §5.3](https://arxiv.org/html/2306.16923v1#S5.SS3)
>
> - `--split-threshold 20` is an example below the default of `100`.
>   Nautilus tries more subdivisions of its proposal region, which can reduce
>   wasted draws. Tighter regions can miss parts of the posterior. Check
>   convergence and compare posterior estimates across independent runs.
> - `--parallel-sampler` lets MPI workers train proposal networks and draw
>   proposals between batches of likelihood evaluations.
>
> `--resume` inherits these options unless explicitly overridden, and
> restores saved bounds. The split threshold applies to newly built bounds.
> Both options control proposal generation. Nautilus checks that the
> likelihood and priors match the saved input on resume.

Nautilus writes weighted GetDist-compatible rows and a YAML convergence
record. Reaching `--maxfeval` is not convergence. If the budget ends before
any posterior samples are retained, only the checkpoint and a YAML record
with `converged: false` are saved. Its prior transform uses
Cobaya's one-dimensional prior distributions; external prior factors enter
once as additional log weight. Evidence with unnormalized external priors
has that normalization limitation. These examples do not certify emulator
accuracy or posterior convergence.

### MPI across nodes <a name="mpi_across_nodes"></a>

> [!NOTE]
> **Running on more than one node.**
>
> 1. **Network interface.** TCP must use an interface routable between compute
>    nodes. The tested UofA exclusion list is
>    `--mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0`; adapt it to the cluster.
>    On the tested UofA nodes this leaves `enp1s0f1np1` available.
>
>    Before launching, run `unset OMPI_MCA_btl_tcp_if_include` so an
>    inherited inclusion list cannot conflict with the explicit exclusion.
>    Keep `ib0` if routable IP-over-InfiniBand is the intended network. These
>    examples exchange parameter vectors and scalar scores, so communication
>    volume is small; actual scaling still depends on the machine.
> 2. **Environment.** Remote ranks need the same Cocoa paths and libraries:
>    `ROOTDIR`, `PATH`, `LD_LIBRARY_PATH`, `PYTHONPATH`, `CONDA_PREFIX`, OpenMP
>    and BLAS settings, and `CLIK_PATH`/`CLIK_DATA`/`CLIK_PLUGIN` when used.
>    Slurm normally exports the submitting environment (`--export=ALL`).
>    Explicit `-x` options also forward these variables with SSH launchers.
>    Activate Cocoa before launching; build/download flags do not replace
>    runtime paths. All nodes must see the same files at the same paths.
> 3. **Slurm geometry.** Keep `ntasks-per-node × cpus-per-task` within the
>    allocated physical cores per node. Set `OMP_NUM_THREADS` to
>    `SLURM_CPUS_PER_TASK` and use `--map-by numa:pe=${OMP_NUM_THREADS}`.
>    The minimization, profile and Nautilus pool reserves one MPI rank as
>    coordinator; the remaining ranks evaluate the model.

Within a Slurm allocation, first activate Cocoa in Bash on the launch node.
The following steps assume Open MPI 4 and shared installation/data paths.
Omit optional CLIK exports if those variables are not set.

**Step :one:**: match OpenMP threads to the scheduler allocation.

    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"; export OMP_PROC_BIND=close; \
    export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
    export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: launch the hybrid minimizer across the allocated ranks.

```bash
"${CONDA_PREFIX}"/bin/mpirun -n "${SLURM_NTASKS}" \
  --mca pml ob1 --mca btl vader,tcp,self \
  --mca btl_tcp_if_exclude lo,docker0,virbr0 \
  --map-by numa:pe=${OMP_NUM_THREADS} --bind-to core --report-bindings \
  -x ROOTDIR -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX \
  -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
  -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CUDA_VISIBLE_DEVICES \
  python ./projects/roman_kl/min/EXAMPLE_EMUL2_MINIMIZE1.py --nstw 200 --outroot hybrid_multinode
```

For a Planck likelihood add `-x CLIK_PATH -x CLIK_DATA -x CLIK_PLUGIN` when
those variables are defined. Follow the cluster's MPI module and Slurm
launch policy; do not oversubscribe a production allocation. Outside Slurm,
supply the hosts and slots with the cluster's `--hostfile` or `--host` recipe.

# Unit tests <a name="unit_tests"></a>

The `tests/` folder compares likelihood predictions against stored reference
values, checks for race conditions from OpenMP threading, and measures the
numerical error of the default accuracy settings. It also checks the
accuracy of the hybrid emulated pipelines.
[tests/README.md](tests/README.md) describes the checks, how to run them,
and the stored input snapshots.

> [!WARNING]
> The test references need CAMB installed with the halofit tolerance patch.
> `PATCH_CAMB_HALOFIT_TOLERANCE` is set by default in
> `set_installation_options.sh`, so a fresh installation has the patched
> CAMB. An installation made without the key, or with the key commented
> out, has stock CAMB: the galaxy clustering and
> galaxy-galaxy lensing references move by $\Delta\chi^2 = 0.76$ (3x2pt)
> and $0.75$ (2x2pt), beyond the 0.2 limit, and those tests fail; cosmic
> shear moves by only 0.009. [tests/README.md](tests/README.md) shows how
> to reinstall CAMB with the patch.

# Exploring notebooks <a name="notebooks"></a>

**Armadillo** was chosen to make a convenient Python API for notebook
exploration. This C++ library provides vectors, matrices and three-dimensional
arrays called cubes. A small interface layer connects them to NumPy through
**pybind11**, with **CARMA** handling array conversion. The notebooks expose
intermediate quantities; production calculations use the CLI interfaces.

We assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

Compile the project first; the covariance notebook also needs the optional
covariance build described [below](#computing_covariances).

**Step :one:**: activate Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :three:**: start Jupyter.

```bash
jupyter notebook --no-browser --port=8888
```

**Step :four:**: open the printed URL and choose a notebook of Table 2.

**Step :five:**: select **Kernel → Restart Kernel and Run All Cells**.

**Table 2.** Example notebooks and their contents.

| Notebook | Contents |
|---|---|
| [EXAMPLE_EVALUATE1.ipynb](EXAMPLE_EVALUATE1.ipynb) | Kinematic-lensing cosmic shear with the settings of `EXAMPLE_EVALUATE1.yaml`: the 20 band powers of each of the 55 source-bin pairs and their $`\chi^2`$ over the 1,100 cosmic-shear entries of the 2,200-entry 3×2pt layout (sections 1-4), then six `bfmt` feedback methods with a table of $`\chi^2`$, $`\Delta\chi^2`$ and the $`\chi^2`$ of each shift (section 5). |
| [EXAMPLE_EVALUATE_COVARIANCE.ipynb](EXAMPLE_EVALUATE_COVARIANCE.ipynb) | G, SSC, cNG, total, separate 1h–4h matter trispectra and matrix diagnostics. |

> [!NOTE]
> Section 5 of `EXAMPLE_EVALUATE1.ipynb` needs the `bfmt` packages of the
> [baryonic feedback section](#roman_kl_baryonic_feedback). Its figures set
> `text.usetex = True`, which needs a LaTeX installation.

The data-vector notebook reads `data/roman_kl_3x2.dataset`, the one
dataset of the project. The covariance notebook calls the survey
adapter `covariance/roman_kl_covariance.py`. Read the notebooks in this order:

```mermaid
flowchart TD
  A["EXAMPLE_EVALUATE1, sections 1-4: KL band powers"] --> B["Section 5: bfmt feedback"]
  A --> C["EXAMPLE_EVALUATE_COVARIANCE: G, SSC, cNG"]
  Y["EXAMPLE_EVALUATE1.yaml"] --> A
  S["roman_kl_covariance.py"] --> C
```

Choose the Python kernel from the activated Cocoa environment and restart it
after recompiling. The [covariance guide](covariance/README.md) explains the
forecast files, figures and refinement workflow.


# Computing covariances <a name="computing_covariances"></a>

The covariance tools compute Gaussian (G), super-sample (SSC), connected
non-Gaussian (cNG) and total matrices before scale cuts.
[covariance/README.md](covariance/README.md) explains compilation, the production
CLI, exploratory notebooks, accuracy settings and output files.

# Appendices about accuracy settings and priors <a name="appendix_accuracy"></a><a name="appendix"></a>

## FAQ: Which accuracy settings are available? <a name="accuracy"></a>

The Cosmolike Core README explains every data-vector accuracy setting,
in its FAQ "Which accuracy settings are available?". In this project they are in
the likelihood YAMLs ([`likelihood/combo_3x2pt.yaml`](likelihood/combo_3x2pt.yaml)
and the others), each with a comment. The `likelihood` block of an
example YAML overrides them.

- **Covariance.** The `covariance` block of the evaluate YAML holds
  separate settings, listed in the [covariance accuracy table](covariance/README.md#accuracy-settings).
  A data-vector setting does not refine the covariance.
- **CAMB.** `AccuracyBoost`, `k_per_logint` and `kmax` in the theory
  block refine CAMB, not CosmoLike.
- **n(z) reconstruction.** `photoz_histogram_akima` and
  `photoz_histogram_akima_factor` choose the reconstruction; they are not
  accuracy settings. The [reconstruction comparisons](tests/README.md#optional_studies)
  show their effect.

## FAQ: Which accuracy settings should I choose? <a name="accuracy_choice"></a>

The examples already use the recommended settings. The tests select
them, and each use takes its values from one place:

- **Sampling** (MCMC, Nautilus, minimization, profiles and evaluate):
  the likelihood YAMLs and the examples' `likelihood`-block overrides,
  which the
  [native integration check](tests/data_vector/README.md#native_integration_accuracy) and the
  [N-random-models check](tests/data_vector/README.md#nmodels_check) test.
- **Importance sampling of a finished chain:** the postprocessing refinement of the
  [native integration check](tests/data_vector/README.md#native_integration_results).
- **Fisher derivatives:** the Fisher setting of the
  [FoM convergence check](tests/data_vector/README.md#fom-convergence),
  with both non-Limber early exits off.
- **Covariance:** the [covariance test guide](tests/covariance/README.md#convergence)
  compares the forecast for covariances computed at more accurate
  settings.

The [data-vector test guide](tests/data_vector/README.md) defines the $`\Delta\chi^2`$ criterion behind these
choices. A larger setting is not a general claim of convergence:
the test guides state what each check verifies.

## FAQ: Which prior cuts do the examples apply? <a name="accuracy_prior_cuts"></a>

Every example keeps its priors inside the box of Table 3, which the unit tests
also use for their parameter points. The EMUL2 examples (the hybrid
emulator) add tighter limits on $`w_0`$ and $`w_0+w_a`$. The neutrino mass
is fixed at $`\Sigma m_\nu = 0.06`$ eV.

**Table 3.** Prior box of the CAMB and EMUL2 examples.

| Parameter | CAMB examples | EMUL2 examples |
| --- | --- | --- |
| $`\Omega_m`$ | $`0.2 < \Omega_m < 0.475`$ | same |
| $`A_s`$ | $`1 < 10^9 A_s \le 3.5`$ | same |
| $`H_0`$ | $`H_0 < 85`$ km/s/Mpc | same |
| $`n_s`$ | $`0.89 \le n_s \le 1.04`$ | same |
| $`\Omega_b h^2`$ | $`\Omega_b h^2 < 0.035`$ | same |
| $`w_0`$ | $`-2 < w_0 \le -0.01`$ | $`-1.35 \le w_0 \le -0.01`$ |
| $`w_0+w_a`$ | $`-3 \le w_0+w_a < -0.4`$ | $`-3 \le w_0+w_a \le -0.7`$ |

The YAML `prior` block holds the cuts that a single parameter range cannot
express:

- `emulator_omegabh2_cap`: $`\Omega_b h^2 < 0.035`$;
- `emulator_w_cap` and `emulator_w0pwa_cap`, in the EMUL2 examples: the
  $`w_0`$ and $`w_0+w_a`$ limits;
- `amplitude_cut`: $`(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2 \le 8`$ in
  every sampled lens bin, where $`A_s^{\rm fid}`$ and $`b_i^{\rm fid}`$ are
  the fiducial values written in the cut.

A case with a narrower prior keeps that restriction. The analysis cuts and
the trained emulator's support are listed separately in the
[emulator comparison guide](tests/data_vector/README.md#emulator_training_range).

## FAQ: Which priors does EuclidEmulator2 need? <a name="ee2_priors"></a>

The likelihood option `non_linear_emul` selects the nonlinear matter power
spectrum. The examples use `non_linear_emul: 2`, CAMB's HMCode2020. Option 1
multiplies the linear spectrum by the EuclidEmulator2 boost
([Euclid Collaboration: Knabenhans et al. 2021](https://arxiv.org/abs/2010.11288)).

EuclidEmulator2 accepts only the parameter box of its training simulations
(Table 4), which is much narrower than the
[example priors](#accuracy_prior_cuts). Before you set
`non_linear_emul: 1`, put every sampled prior inside the box of Table 4.

**Table 4.** Parameter box of EuclidEmulator2.

| Parameter | EuclidEmulator2 range |
| --- | --- |
| $`\Omega_m`$ | $`0.24 \le \Omega_m \le 0.40`$ |
| $`\Omega_b`$ | $`0.04 \le \Omega_b \le 0.06`$ |
| $`A_s`$ | $`1.7 \le 10^9 A_s \le 2.5`$ |
| $`n_s`$ | $`0.92 \le n_s \le 1.00`$ |
| $`h = H_0/100`$ | $`0.61 \le h \le 0.73`$ |
| $`w_0`$ | $`-1.3 \le w_0 \le -0.7`$ |
| $`w_a`$ | $`-0.7 \le w_a \le 0.5`$ |
| $`\Sigma m_\nu`$ | $`0 \le \Sigma m_\nu \le 0.15`$ eV |

> [!Warning]
> Outside this box, EuclidEmulator2 raises an error. With Cobaya's default
> `stop_at_error: False`, the point gets zero likelihood and no message
> appears at the default log level. The box then is a hidden prior that
> cuts the posterior at its edges. Keep the fiducial model well inside the
> box, so that Fisher derivatives and test draws around it stay inside too.

The paper validates percent-level accuracy for $`z \le 3`$ and
$`0.01 \le k \le 10\,h/{\rm Mpc}`$. The likelihood asks EuclidEmulator2 only
for $`z < 10`$ and $`8.73\times10^{-3} \le k \le 9.41\,h/{\rm Mpc}`$.
