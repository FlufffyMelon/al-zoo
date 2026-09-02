# al-zoo — materials_discovery branch

Active-learning loop over MPTrj: an EquiformerV3 MVE potential on GPU proposes
relaxations, its predicted force variance decides which conformations to label,
and VASP computes those labels on a CPU fleet. Redis is the task queue between
them. The molecular pipeline (psi4 worker, Hartree, `train_GOLF_mve.yaml`) is
unchanged and shares most of the code — check which one you are touching before
changing anything shared.

**Units: the materials path is eV/A throughout; the molecular path is Hartree.**
Several constants are dimensional and have bitten us — `forces_norm_limit`,
`ReplayBuffer.force_norm_threshold`, and the MVE `force_threshold_strategy`.
When touching either pipeline, check which units a number is in.

## Machines

| role | host | notes |
|---|---|---|
| GPU training + redis | `mladvanced4` (192.168.16.206) | 2x A100 80GB, shared with other jobs |
| VASP workers | `a002v96n002,003,004,005,006,009` | 96 cores, 377 GB each |
| VASP scratch/debug | `a002v96n010` | keep idle for reproductions |
| **broken** | `a002v96n007`, `a002v96n008` | see below |

`007`/`008` cannot run VASP at all: `mpiexec` fails with `pipe error` and even
serial `vasp_std` dies in `PMPI_Init`. Reproduced in every container (their own
untouched `vasp_subs`, `vasp_1`, freshly created ones), as root and as the login
user, with and without a TTY, at 4/16/48/64 ranks. The identical `docker run`
recipe works on 002. It is a host-level MPI problem and needs someone with
access to those nodes — do not spend time on it from the container side.

## VASP worker setup

Containers must be created with **32 GB shared memory**. At the default 512 MB,
48 ranks on a ~50-atom cell exhaust `/dev/shm` and the ranks are SIGKILLed after
~4 s, which surfaces downstream as "did not converge":

```bash
IMG=$(docker inspect vasp_1 --format '{{.Image}}')   # or the host's vasp image
docker run --name vasp_1 \
  -e FI_PROVIDER_PATH=/opt/intel/oneapi/mpi/2021.11/opt/mpi/libfabric/lib/prov:/usr/lib/x86_64-linux-gnu/libfabric \
  -v /home/khrabrov:/home/workspace --shm-size=32g -dt "$IMG" bash -lc "sleep infinity"
```

The worker payload lives on the **host** at `~/golf_worker`, which the container
mounts at `/home/workspace/golf_worker`, so deploying is just untarring on the
host. It needs `distributed_dft/`, plus `ase`, `numpy`, `scipy` and `redis`
copied in — the `vasp:v1` image has none of them and the hosts have no PyPI
access. PAW potentials: use `VASP_PP_PATH=/home/workspace/vasp_pp_mp`, which
holds `potpaw_PBE -> ../potpaw_new`, the release MP ran. ASE resolves
`$VASP_PP_PATH/potpaw_PBE/<element>/POTCAR`, so the variable names the *parent*
and the directory below it must be called `potpaw_PBE` whatever release it
holds. Do **not** point this at `/home/workspace` — that resolves to
`potpaw_PBE`, the PBE_54/64 set, and costs 266 meV/atom (see Oracle settings).

`deploy/deploy_workers.sh --vasp` does the whole thing, over the hosts in the
`[vasp_workers]` section of `deploy/hosts.ini`:

```bash
SSH_USER=khrabrov ./deploy/deploy_workers.sh --vasp --check   # readiness only
SSH_USER=khrabrov ./deploy/deploy_workers.sh --vasp --sync-potentials
SSH_USER=khrabrov ./deploy/deploy_workers.sh --vasp           # sync code + start
SSH_USER=khrabrov ./deploy/deploy_workers.sh --vasp --status  # / --stop / --logs
```

It syncs `distributed_dft/`, then **verifies the PAW release through
`check_potcar_set()` and refuses to start if it is wrong** — the failure it
exists to prevent is invisible in any VASP output and costs 266 meV/atom.
`--sync-potentials` copies `potpaw_new` from `a002v96n010` host-to-host over the
internal network (the hosts cannot resolve each other by name, so it takes the
source IP from the local ssh config) and creates the relative
`vasp_pp_mp/potpaw_PBE` symlink.

It starts **exactly one worker per host**, deriving the client id from the
hostname so it is stable across runs. Duplicates oversubscribe the cores and
degrade throughput ~3x, so the deploy stops any existing worker first. `pkill -f
dft_client` from a shell whose own command line contains that string kills itself
instead — use `pkill -f '[d]istributed_dft/dft_client'`, which is what `--stop`
does, along with reaping orphaned `mpiexec` groups.

Redis: `docker run -d --name golf_redis -p 6380:6379 redis:7-alpine redis-server
--save "" --appendonly no --protected-mode no` on mladvanced4. Flush it
(`redis-cli flushall`) whenever the oracle settings change, or stale labels
computed at the old level of theory get mixed into the buffer.

## Launching training

```bash
cd scripts/training && WANDB_MODE=offline GOLF_NCCL_TIMEOUT_SEC=86400 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  setsid nohup ./run.sh 0,1 train_GOLF_equiformer_v3_mve.yaml \
    model.direct_prediction=true use_amp=true \
    load_baseline=<...>/full_cp_epoch_70_nnp \
    redis_host=192.168.16.206 redis_port=6380 \
    batch_size=2 eval_batch_size=2 grad_accumulation_steps=32 \
    policy.policy.optimizer.lr=0.1 policy.eval_policy.optimizer.lr=0.1 \
    wrapper.eval_env.timelimit=30 wrapper.env.timelimit=30 \
    > logs/golf_mve_vasp.log 2>&1 < /dev/null &
```

Why each override is not optional:

- `model.direct_prediction=true` — the pretrained checkpoint has a `force_block`
  and no `stress_block`, so it only loads in direct mode. It is also what makes
  `use_amp` legal (AMP is refused with gradient forces).
- `policy lr=0.1` — L-BFGS takes full quasi-Newton steps with no line search.
  Fine for a conservative field; with the non-conservative forces a direct head
  produces it pulls structures apart until no atom has a neighbour inside the
  cutoff.
- `batch_size=2` / `grad_accumulation_steps=32` — batch 4+ OOMs in the training
  update once large MPTrj cells enter the buffer. Effective batch stays 128.
- `WANDB_MODE=offline` — wandb currently returns 403 on run creation.

## Stress: pretraining a `stress_block`

`configs/train_baseline_equiformer_v3_mve_stress.yaml` is the stress variant of
the MPTrj pretraining run. Same data, optimizer and energy/force losses as
`train_baseline_equiformer_v3_mve.yaml`; the model gains a stress head and the
trainer a stress term. Forces also become direct rather than autograd, which
`stress_block` requires, so the two runs are not a controlled comparison --
`trainer.stress_loss_coef=0` on this config is.

```bash
cd scripts/training && WANDB_MODE=offline \
  ./run.sh 0,1,2,3 train_baseline_equiformer_v3_mve_stress.yaml \
    load_baseline=<...>/full_cp_epoch_70_nnp
```

Why it exists: ASE's cell filters differentiate against the cell and call
`get_stress()`, so without one the model relaxes positions but not the cell, and
`GOLF/utils/ase_calculator.py` refuses outright. Until now the only way to get a
head was `scripts/utils/merge_stress_block.py`, which grafts one from an
upstream checkpoint; this trains it instead. Warm-starting from the stress-free
baseline loads 435/445 tensors and leaves exactly the 10 `stress_block` ones at
their initialisation.

- **Direct, not gradient.** `stress_block` only exists when
  `direct_prediction=true` (`equiformer_v3.py`); in gradient mode stress is
  `dE/de` by autograd and has no parameters, so a checkpoint from that mode
  carries no head. `configs/model/equiformer_v3_mve_stress.yaml` therefore sets
  both flags, and inherits every architecture hyperparameter from
  `equiformer_v3_mve.yaml` rather than copying it.
- **Labels come from the aselmdb itself.** MPTrj rows store a 3x3 stress in
  eV/A^3 and `AseLmdbDataset` now picks it up (auto-detected from the first row,
  `load_stress=False` to suppress), emitting [1, 9] so batching gives
  [batch_size, 9] -- the shape the model predicts. Element references are
  per-element constants and do not touch it.
- **Sign convention matches.** The labels follow ASE's convention, the same one
  the model's `dE/de` produces: running the pretrained baseline in gradient mode
  against the labels gives r = +0.31 over 24 frames with per-example signs
  agreeing (`scratchpad/check_stress_sign.py`). The magnitude is 5x too large,
  which is the point of training on it. A flipped convention here would train
  the model backwards and nothing downstream would say so.
- **`stress_loss_coef: 1e4` is measured, not chosen.** The energy term sits at
  ~0.14 (MSE, warm-started) and a converged stress is ~1e-6..1e-5 (MSE), so 1e4
  puts stress at 7-70% of energy where the run spends its time
  (`scratchpad/check_loss_balance.py`). Checked over 1400 real steps against
  the same config at `stress_loss_coef=0`:

  | | stress MAE | energy MAE | grad_norm |
  |---|---|---|---|
  | coef 1e4 | 0.040 -> 0.0067 | 0.21 -> 0.27 | 5824 -> 658 |
  | coef 0 | 0.046 -> 0.062 | 0.21 -> 0.285 | 81 -> 125 |

  The term is what trains the head -- without it the stress error *grows*, the
  head drifting with the trunk -- at no measurable cost to energy or forces.
  What it does cost is gradient norm: the early steps sit well above
  `clip_value` (100), so the clip rescales the energy and force gradients too.
  That is the transient of a fresh head predicting ~0.11 eV/A^3 against labels
  of ~0.02, and it decays. Retune after any change to `element_references`, the
  dataset or `energy_loss`.
- **Where the GOLF stage gets its stress.** The head is trained here, on MPTrj
  labels, and carried into the AL loop. The oracle now labels stress too (see
  "Stress from the oracle" below), so a `stress_loss` in `train_GOLF_*` has
  something to train against -- but no GOLF config turns one on yet, and
  `stress_loss_coef` was balanced against *this* run's losses, so it would need
  re-measuring there.

`GOLFTrainer` takes `stress_loss`/`stress_loss_coef`, both optional and off by
default, so the molecular configs are untouched. It refuses a stress loss on a
model that does not regress stress, and names a batch that arrives without
labels. `ActorMVE` reads a stress model through `predict()` rather than the
4-tuple `forward` contract, which has no room for a fifth output.
Verification: `torchrun --nproc_per_node=1 scripts/test_stress_training.py
--db-path <mptrj>`.

## Oracle settings

`distributed_dft/vasp_worker.py` follows MPRelaxSet, because MPTrj came from MP
relaxations and labels at a different level of theory are not comparable with
what the model was pretrained on. ENCUT 520, MP's own k-mesh (KSPACING 0.30 is
the fallback), ISPIN=2 with MP initial moments, Hubbard U for
Co/Cr/Fe/Mn/Mo/Ni/V/W in O- or F-containing cells. Measured costs of getting these wrong: ~17 eV from missing k-points,
1.08 eV/atom from missing U on an oxide, 0.15 eV/atom from ISPIN=1.

The way to check this is not to read the code but to generate the inputs and
diff them against pymatgen's, which is what MP actually ran:
`MPRelaxSet(structure).incar` / `.potcar_symbols` / `.kpoints` (pymatgen is
installed in the `equiformer3` env on mladvanced4). Six settings were wrong that
way and are now fixed:

- **POTCARs.** ASE's `setups="minimal"` picks the fewest-electron potential for
  41 elements where MP picks a semicore one (`Fe_pv`, `Li_sv`, `Ge_d`, ...).
  `MP_POTCARS` now pins MP's table. Two POTCARs for one element define
  different total energies, so this is not a convergence knob.
- **LASPH.** MP sets it, VASP defaults it off; worth ~30 meV/atom on the Ce and
  Fe/Ni systems measured here.
- **LMAXMIX.** MP's rule is by atomic number (`Z>56` -> 6, `Z>20` -> 4), not by
  block, and it applies to every structure rather than only the +U ones. The
  block-based version got every 5d element wrong.
- **Which energy.** MPTrj stores `ionic_step["e_fr_energy"]`, i.e. VASP's free
  energy TOTEN (see `~/chgnet/examples/QueryMPtrj.md` on mladvanced4), so the
  worker returns `get_potential_energy(force_consistent=True)`. Small here
  (~1 meV/atom) but it is the label's definition.
- **MAGMOM.** MP's table, not "5 on every transition metal": Co starts at 0.6,
  Ce at 5, Eu at 10, and Cd/Hf/Ti/Zn at 0.6.
- **k-points.** MP builds a mesh from `reciprocal_density=64`, which a KSPACING
  value only approximates; `mp_kpoint_mesh` reproduces the mesh pymatgen writes
  (checked against `MPRelaxSet(...).kpoints` for 25 cells, all matching in both
  divisions and Gamma/Monkhorst centring). Worth 61 meV/atom on a carbon cell
  and 23 on aluminium. `VASP_MP_KPOINTS=0` restores the KSPACING behaviour.

Measured effect of all of the above plus the PAW release below, over 9 MPTrj
compounds and 6 elemental cells: on the 11 cells whose potentials are all
MP-verified, mean |E - label| went from 125 to **4.4 meV/atom** (worst 13.2),
forces improved, and two structures that used to fail SCF (Dy2S4, AcAu2Eu) now
converge. Per cell, meV/atom: Ni +0.5, Si 0.0, Cu -1.3, Mg3Mo -1.0, CSc -1.6,
FeNi3 -2.1, Dy2S4 +2.6, Cd2Hf2 -5.3, Al +8.4, Fe -12.4, C +13.2.
The four cells still outside that band each contain one of the unverified
potentials: Ge4Sc2 +67.5 (Ge_d), Ce2MnN3 -34.4 (Ce), AcAu2Eu -18.9 (Eu),
Ce2Cl2Te2 -14.3 (Ce).

**Which PAW release, not just which POTCAR.** MP ran the original PBE set (VASP
5.2 era). The later releases reissue some potentials under an unchanged header --
`Ni_pv` is dated 06Sep2000 in both, but the files differ and even `ENMAX` moves
(367.945 vs 367.986) -- and the total energy moves with them. On FeNi3, with
INCAR, POSCAR and KPOINTS byte-identical to MP's own, the two sets differ by
**266 meV/atom**; with MP's set the run reproduces MP's static energy to
1.3 ueV/atom. This was the whole of the offset that used to be the first open
issue here.

So `VASP_PP_PATH` must point at the PBE set: on the workers that is
`~/potpaw_new`, exposed to ASE (which insists on a `potpaw_PBE` directory name)
through `~/vasp_pp_mp/potpaw_PBE -> ../potpaw_new`, a *relative* symlink so it
resolves both on the host and under the container's `/home/workspace` mount.
`~/potpaw_PBE` is the PBE_54/64 set and must not be used. Because that set has
`W_pv`, `MP_POTCARS` now carries MP's actual `W_pv` rather than a `W_sv`
substitution.

`potpaw_new` is not uniformly that release. Auditing the 100 potentials the
oracle can select (`scratchpad/audit_potcars.py`, which fingerprints file
*content* through pymatgen) puts 90 in `PBE` and leaves 10 matching no known
release: `Ce Eu Gd Ge_d Li_sv Na_pv Pd Sm_3 Tm`, listed in the code as
`UNVERIFIED_POTCARS`. Cells containing them keep an offset of tens of meV/atom.
Mg_pv was an eleventh until `POTCAR_DIR_OVERRIDES` picked up the `Mg_pv.old`
directory the set ships alongside it — MP's 06Sep2000 file — which took Mg3Mo
from +67 to -1.9 meV/atom. `.old` copies exist for no other element, so closing
the remaining nine needs the original PBE release. Re-audit after any change to
the installed potentials.

`check_potcar_set()` runs on every task and warns if the wrong release is
installed, keyed on Fe_pv's date and the presence of `W_pv`. Nothing in a VASP
output identifies the PAW release, so without that check this failure is silent.
`PotcarSingle.identify_potcar(mode="file")` is the way to confirm by hand: MP's
set returns `['PBE']`, the wrong one returns `['PBE_52_W_HASH', 'PBE_54_W_HASH',
'PBE_64']`. Note that "valid" is not the same as "MP's" -- both sets pass
`is_valid`.

### Stress from the oracle

The worker returns a stress as a fifth element of the result tuple: a 3x3 in
eV/A^3 with ASE's sign convention, i.e. the same convention and units as the
`stress` field `AseLmdbDataset` reads out of the aselmdb and as the model's
stress head. `DFTOracle` attaches it to the observation as `obs.stress`, shaped
[1, 9] so PyG batching gives [batch_size, 9]. Two things to know:

- **ISIF decides whether VASP computes a stress at all.** It was 0, which skips
  it and leaves no `in kB` line in OUTCAR; it is now 2. Nothing relaxes either
  way (IBRION=-1, NSW=0), so energies and forces are unchanged -- MP's own runs
  used ISIF=3, which computes the same stress and moves the cell as well.
  `VASP_STRESS=0` goes back to the stress-free run.
- **The conversion is the trap.** VASP prints kBar with the opposite sign, so
  its raw numbers are off by ~1600x *and* by a sign; ASE's OUTCAR reader does
  both conversions and `read_stress()` takes what it produces.
  `scratchpad/check_stress_plumbing.py` pins this without needing VASP, and
  `scripts/test_vasp_worker.py` checks it against real output: Si at a=5.43 A is
  ~0.7% below the PBE lattice constant, so it must come back at about
  -0.012 eV/A^3 per diagonal component (+1.9 GPa of pressure). A flipped sign
  would train the model backwards and nothing downstream would say so.

Verified on a002v96n004 against real VASP (`scripts/test_vasp_worker.py`, plus
the `scratchpad/check_stress_*.py` scripts):

- **The number is dE/de.** Straining the Si cell by +-0.5% and differencing the
  oracle's own energies gives P = +1.9962 GPa; the stress tensor it returns for
  the unstrained cell gives +1.9920. 0.004 GPa apart, which settles sign,
  magnitude and units at once (`check_stress_finite_difference.py`). The ideal
  cell's stress is hydrostatic to 2.5e-8 eV/A^3 and displacing one atom by
  0.3 A puts 7.9e-2 eV/A^3 into the deviatoric part.
- **ISIF=2 costs nothing.** Same cell, `VASP_STRESS=0` vs on: energy and forces
  come back *bit-identical* (dE = 0, max|dF| = 0), so raising it does not
  invalidate anything already in a replay buffer
  (`check_isif_equivalence.py`). It is not free in wall-clock, but the label
  does not move.
- **Against MPTrj's own stress, agreement is loose, and the gap is the
  label's.** Four MPTrj frames redone through the oracle
  (`check_oracle_stress_vs_labels.py`): energies land within 0.6-8.9 meV/atom
  and forces within 0.11 eV/A, but the stress differs by 0.1-1.3 GPa
  (0.001-0.008 eV/A^3), r = +0.75, slope 1.5 -- convention and units right,
  per-frame agreement not. It is not our convergence: the oracle's stress moves
  0.06 GPa between ENCUT 520 and 900, and 0.13 GPa between reciprocal density 64
  and 500, and both move *away* from the label. What is measured is that the gap
  is not on our side; the likeliest reading of the rest is that MPTrj stores what
  VASP printed inside an ISIF=3 relaxation, where the basis and k-mesh stay those
  of the trajectory's starting cell while the cell moves, whereas a fresh static
  run rebuilds both for the frame's own cell. That was not confirmed here -- it
  would need the original trajectories. **Before enabling a stress loss in the AL loop,
  weigh this:** 0.001-0.008 eV/A^3 is the same size as the stress MAE the
  pretrained head reaches (0.0067), so oracle stress labels and MPTrj ones are
  not interchangeable at that accuracy.

The result tuple now has two arities in circulation -- the psi4 worker returns
four elements, so does `dft_client` when a calculation dies before writing a
result -- so nothing may unpack one by arity. `distributed_dft.utils.unpack_result`
pads; every consumer goes through it. During a partial rollout some workers
return stress and some do not; `DFTOracle` says so rather than letting the
mixture surface later as a shape error inside the stress loss.

`ISMEAR=-5` (tetrahedron), MP's setting, is now used wherever the mesh carries
at least 8 points; below that tetrahedron fails outright, which is the case
large cells fall into, and those get Gaussian. Setting `VASP_ISMEAR` pins a
value and disables the rule. This is system dependent rather than uniformly
small: under 1 meV/atom on FeNi3 and CSc, but 27 meV/atom on the carbon cell.

Failed calculations keep their inputs and outputs under `/tmp/vasp_failed`
inside the container (text only, last 40), tagged `_timeout_` or `_no_energy_`.
Without them, the worker log calls everything `FAIL_SCF` and segfaults, killed
ranks and genuine non-convergence are indistinguishable.

## Known-good verification

`scripts/test_equiformer_v3_mve.py`, `test_ase_calculator.py`,
`test_configs_equiformer_v3.py --db-path <mptrj>`, and
`torchrun --nproc_per_node=1 scripts/test_grad_accumulation.py` all run on
mladvanced4 in the `equiformer3` conda env. `scripts/test_vasp_worker.py` needs
a VASP host and runs real calculations.

Syncing to mladvanced4: use `--exclude='/data'`, **not** `--exclude='data'` —
the unanchored form silently excludes `GOLF/data/` too, and changes there stop
reaching the machine.

## `final_energy`: how far down the optimisation could get

`eval/pct_successes` and the `*_optimal_*` metrics need the energy of each
frame's *relaxed* structure, which MPTrj does not store per frame. It can be
derived, and `scripts/utils/add_final_energies.py` does so, writing it onto the
row as `final_energy` (eV, whole cell, uncorrected — the scale the oracle works
on). `AseLmdbMixin.get_molecule` passes it through as `optimal_energy`, which is
the same slot the molecular LMDBs fill, so everything downstream already
understood it. A dataset without the field leaves `env.optimal_energy` as None
and those metrics stay unreported, exactly as before.

Augmented copy, with the sidecar map beside it so a rebuild needs no second
12 GB scan:
`~/equiformer_v3/mptrj/aselmdb_uncorrected_total_energy_aug` (145748/145748 rows,
285 MB, same as the source). Use `--rebuild-into`, not `--write-db`: updating
rows in place strands the old LMDB pages and doubles the file.

Two traps that the derivation walked into, both now handled in the script:
`e_per_atom_relaxed` is the MP2020-**corrected** energy (that is the whole of the
~100 meV/atom it sits below the uncorrected frames), and a material entry pools
frames from several tasks whose cells differ in size, so the relaxed energy has
to be worked out per frame rather than per material.

Success is thresholded **per atom**, because a crystal's cell is an arbitrary
choice and a per-system bar holds a big cell to a stricter standard than a small
one — two cells here relaxed to an identical 2.8 meV/atom and a per-system bar
passed the 4-atom one while failing the 28-atom one. Two bars are reported, and
they answer different questions:

- `eval/pct_successes` — 1 meV/atom, the Delta-gauge scale, i.e. where
  independent DFT codes agree on the same solid. "Found the minimum." Expect 0%
  for a long time; on six sample frames it reads 0.0%.
- `eval/pct_successes_thermal` — 25 meV/atom, kT at 300 K, which is also roughly
  where observed inorganic polymorphs sit (median ~15 meV/atom above the hull).
  "Close enough that room temperature washes out the difference." This is the
  one that shows early progress: 83.3% on the same six frames.

Both thresholds live in `GOLF/utils/evaluation_utils.py` as
`EV_PER_ATOM_{SUCCESS,THERMAL}_THRESHOLD`, so the two places that score success
agree: `evaluate.py` (the eval loop, reporting `eval/pct_successes` and
`eval/pct_successes_thermal`) and `ConformationOptimizationStats` (the per-
conformation training stats, emitting `success` and `success_thermal`, which
`pipelines.py` aggregates into `success_pct` and `success_thermal_pct`).

`ConformationOptimizationStats` cannot sniff which pipeline it is in, so
`pipelines.py` passes `natoms` and `energy_unit="ev"/"hartree"` explicitly at
both construction sites. Without `natoms` a materials conformation gets *no*
success key rather than one scored in the wrong units, which is why the
aggregation reads it with `.get`.

The molecular path keeps 1 kcal/mol per system and gets no thermal counterpart —
per-atom is not how its accuracy is quoted, and the atom count is fixed there
anyway.

## Open issues

- **Oracle-vs-label offsets were the PAW release, and are resolved.** This entry
  used to describe a 40-350 meV/atom element-dependent gap between oracle
  energies and MPTrj labels. It was `potpaw_PBE` (PBE_54/64) where MP ran the
  original PBE set; see "Which PAW release" above. Kept here only as a warning:
  the gap was invisible in every VASP output, survived every INCAR knob, and the
  per-element pattern it produced looked convincingly like a PAW reference
  energy -- which it was, just not one that needed calibrating. If oracle
  energies ever drift from the labels again, check the PAW release first.

- **The divergence criterion was not like-for-like; it is now, but only just.**
  `evaluate.py` compares the oracle's energy for the *final* geometry against the
  MPTrj *label* for the initial one, which is sound only while the two are the
  same level of theory. They were not: the PAW release above put them up to
  0.35 eV/atom apart, so `eval/pct_diverged` largely measured that. With the
  right release the two agree to a few meV/atom, so the comparison stands as
  written. It is still worth knowing that the four unverified potentials leave
  their cells tens of meV/atom out, and that anything which changes the oracle's
  level of theory breaks this metric silently.
- **Large cells are unaffordable, not broken.** After the stack-limit fix they
  run rather than segfault, but a 336-atom cell needs ~170 s per SCF step —
  hours to converge. Either cap `natoms` on what is sent to DFT (MPTrj median is
  22) or give them a dedicated long-timeout worker.
- Small-cell `NELM` exhaustion is genuine non-convergence and is the case worth
  attacking with mixing/`ALGO` settings.
- `num_eval_episodes: 50` gates the first training epoch behind ~50 DFT
  calculations; a cycle can take hours before any gradient step.
