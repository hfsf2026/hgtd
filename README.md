# Enhancing HGTD–Track Time Association with Transformers

Starter material for the Hadronic Final State Forum 2026 (HFSF2026) project
[Enhancing HGTD–Track Time Association with Transformers](https://hfsf2026.github.io/projects/hgtd-transformers/).
The project aims to identify ITk tracks whose High-Granularity Timing Detector (HGTD) time is unreliable (hadronic
showers in the material in front of HGTD, wrong hit-to-track associations) and to recover their time with a
transformer that looks at the HGTD hits around each track. The inputs foreseen by the project (HGTD hits, track
extrapolations to the HGTD layers, single-pion samples with and without hadronic interactions) are **not** in the
workshop ntuples: these contain only the reconstructed track time (`Track_time`, `Track_timeRes`,
`Track_hasValidTime`, for |η| ≳ 2.38) and truth information for hard-scatter particles. The notebooks in this
repository therefore study the reconstructed track times against the truth and train a classifier that flags
unreliable times from reconstruction-level information, which gives a baseline and evaluation tools for the
hit-level work.

## Quickstart

1. Get an [S3DF account](https://s3df.slac.stanford.edu/) with ATLAS access (contact the workshop organisers if you do
   not have access).
2. Set up the shared environment: `source /sdf/data/atlas/g/HFSWorkshop/setup.sh`
3. Install the Jupyter kernel "HFSF2026 (shared env)" (needed only once):
   `bash /sdf/data/atlas/g/HFSWorkshop/install_kernel.sh`
4. Clone the repository and install the notebook output stripper (the repository is public and notebook outputs must
   not be committed):
   ```bash
   git clone https://github.com/hfsf2026/hgtd.git && cd hgtd
   nbstripout --install
   ```
5. Open the notebooks in `notebooks/` with the **"HFSF2026 (shared env)"** kernel and run them top to bottom.

On [S3DF OnDemand](https://s3df.slac.stanford.edu/ondemand), start a *Jupyter* instance with
"Custom Conda Environment..." and the command `source /sdf/data/atlas/g/HFSWorkshop/setup.sh`. The notebooks run on
CPUs; for GPU work (e.g. a hit-level transformer) request a GPU SLURM partition such as `ampere`.

To execute a notebook in batch mode, e.g. on a `milano` node, run the command below from the repository root (`-A` is
your SLURM account). `/tmp` on the batch nodes is local to each node, so write the executed notebooks to a shared file
system such as `$SCRATCH`:
```bash
srun -p milano -A atlas:default -c 8 --mem=32G -t 01:00:00 bash -c 'source /sdf/data/atlas/g/HFSWorkshop/setup.sh && \
  cd notebooks && export HFSF_THREADS=8 && \
  jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1800 \
    --output-dir $SCRATCH/hgtd_executed 01_track_times.ipynb'
```
Each notebook takes a few minutes at most with the default number of events.

Environment variables: `HFSF_SAMPLE` (`ttbar`, default, or `vbf`), `N_EVENTS` (number of events),
`HFSF_PLOT_DIR` (where plots go, default `plots/` in the working directory, i.e. `notebooks/plots/`, ignored by git)
and `HFSF_THREADS` (CPU threads for XGBoost and PyTorch).

## Data

| Sample | Path on S3DF | Use |
|---|---|---|
| tt̄ SuperNtuple (HL-LHC, ITk + HGTD, ⟨μ⟩ = 200), one file with about 14k events | `/sdf/data/atlas/g/HFSWorkshop/data/superntuple/ttbar/*.root` | default (notebook 01 reads 5000 events, notebook 02 10000) |
| VBF H→ZZ→4ν SuperNtuple, 100 events | `/sdf/data/atlas/g/HFSWorkshop/data/superntuple/vbf/ntuple.VBF.test.root` | quick tests (`HFSF_SAMPLE=vbf`) |

Branches used: `Track_*` (kinematics, impact parameters, hit content, `time`/`timeRes`/`hasValidTime`, truth link),
`TruthPart_*`, `TruthVtx_*` (the hard-scatter vertex only), `RecoVtx_*` (incl. `time`) and `eventNumber`;
see `hgtd_utils.BRANCHES`. Full documentation of the ntuples: [hfsf2026/datasets](https://github.com/hfsf2026/datasets)
(`docs/superntuple.md`).

## Notebooks

| Notebook | Content |
|---|---|
| [`notebooks/01_track_times.ipynb`](notebooks/01_track_times.ipynb) | HGTD acceptance, time resolution and number of hits, which truth time `Track_time` estimates, Gaussian core and tails of the time residual of prompt hard-scatter tracks (vs p<sub>T</sub>, \|η\|, hits, particle species), PV0 time vs truth |
| [`notebooks/02_bad_time_classifier.ipynb`](notebooks/02_bad_time_classifier.ipynb) | label "bad" times (\|t − t<sub>HS</sub>\| > 3σ<sub>t</sub>), reconstruction-level features (track quality, hits, local track density, PV0-time compatibility), the self-bias of the PV0 time, XGBoost BDTs with and without the PV0 features + optional MLP, ROC, feature importance, bad-time fraction at a working point, behaviour in events where PV0 is not the hard-scatter vertex |

Helpers: `hgtd_utils.py` (loading, flat track table, selections and labels, neighbour features, fit helpers) and
`common.py` (shared by all HFSF2026 repositories: please improve it in the `datasets` repository, not here).

## Conventions & pitfalls

* **Units: GeV, mm, ps.** Invalid track and vertex times are -999 in the ntuple (NaN in the `hgtd_utils` tables).
  Track times exist only inside the HGTD acceptance (2.4 ≲ |η| ≲ 4.0), and not for every track there. The tt̄
  production stores only tracks with p<sub>T</sub> > 0.5 GeV.
* **`Track_time` is the collision time at the beam line**, not the time at the particle's production vertex: the hit
  times are corrected for a straight-line flight from the track perigee at the speed of light. Compare it with the
  hard-scatter vertex time `TruthVtx_time`. Slow heavy hadrons (β < 1) arrive late.
* **`Track_timeRes` = σ<sub>hit</sub>/√n**: the reconstruction assigns the same resolution (35 ps) to every hit, so
  the number of HGTD hits n (1 to 4) can be recovered from it (`hgtd_utils.n_hgtd_hits`). Whether it describes the
  actual resolution is a separate question (pull, notebook 01). Single-hit times are accepted by the reconstruction
  without any consistency check.
* **Truth exists only for hard-scatter particles.** `Track_truthPart_idx >= 0` only for HS tracks, so pile-up
  tracks cannot be labelled. **-1 is not a pile-up label**: many genuine HS tracks have no link, because particles
  that interact in the detector are replaced by their secondaries in `TruthPart`; showering tracks may therefore be
  under-represented among the matched ones.
* **PV0 is not always the hard-scatter vertex** (`common.pv0_is_hs`). `RecoVtx_time` is computed only for PV0 (and
  not in every event), as the weighted mean of a time cluster of the same HGTD track times: features built from it
  are partly circular, and features using PV0 (time or position) fail when PV0 is a pile-up vertex (notebook 02).
* **Truth only for labels.** Every truth-derived column in the track table contains `truth` in its name; call
  `common.assert_no_truth(features)` before training and split by event (`common.split_by_event_number`).

## Next steps / ideas

* Once **single-pion samples with HGTD hits** (with and without hadronic interactions) are available, label showering
  tracks from the Geant4 truth and measure the efficiency and purity of showering-track identification.
* Build a **hit-level transformer**: for each track, the candidate HGTD hits on all layers (position relative to the
  extrapolation, time, layer) plus neighbouring tracks; classify the hits as belonging to the track and regress a
  corrected track time. Compare with the standard algorithm (`TrackTimeDefAndQualityAlg`).
* Measure the performance with the metrics defined on the project page: efficiency of correct time reconstruction,
  mis-association rate, resolution and non-Gaussian tails, versus p<sub>T</sub>, η, hit multiplicity, interaction
  location and pile-up density.
* **Vertex time reconstruction** with reliability-weighted track times, compared with `RecoVtx_time` (use a
  reliability score that does not itself depend on the PV0 time).
* **Forward pile-up jet rejection** with track times of forward jets, and the impact on missing transverse momentum.

## Reference outputs (executed examples)

Executed copies of the notebooks, with all printed outputs and figures, are on S3DF in
`/sdf/data/atlas/g/HFSWorkshop/examples/hgtd/`: open the `.ipynb` files (read-only) in Jupyter, or the `.html` files in a browser.
The individual figures are in `/sdf/data/atlas/g/HFSWorkshop/plots/hgtd/`.
Both were produced with the default settings of the notebooks.
They are **ATLAS internal**: look at them on S3DF, do not post them publicly, and never commit plots, data or
notebook outputs to this public repository (`nbstripout --install` takes care of the outputs).
