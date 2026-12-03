# VASP helper API

*httk-workflow-vasp* ships the VASP helpers that native workflow runners are built
on, in two languages: the dependency-free Python package {py:mod}`httk.codes.vasp`
and the Bash VASP API, whose `httk_vasp_*` functions call the same code through the
*httk-workflow* shell bridge. The ready-made workflows built on them — among them
`vasp.static`, `vasp.relax-ions`, `vasp.relax`, `vasp.relax-bash`,
`vasp.relax-static`, `vasp.band-structure`, `vasp.dos`, `vasp.dielectric`,
`vasp.elastic`, `vasp.eos` and `vasp.phonons` — are published in
[workflows-vasp](https://github.com/httk/workflows-vasp); copy one of their runners
as the starting point of your own.

## Install

```console
python -m pip install httk-workflow-vasp
```

or, together with the rest of *httk₂*, through the metapackage's `vasp` extra:

```console
python -m pip install "httk2[vasp]"
```

The distribution depends on *httk-core* and *httk-workflow*. Installing it
registers the `vasp` code through the `httk.registry.codes.vasp` registration
package, which is what makes the `vasp-*` bridge commands and the Bash API
available to every job the manager starts; nothing needs to be configured. The
result collectors additionally need the file readers of *httk-atomistic*.

## Python

A Python VASP runner is an ordinary {py:class}`~httk.workflow.Runner` whose steps
call the helpers directly:

```python
from httk.codes.vasp import (
    assemble_potcar,
    automatic_kpoint_grid,
    update_incar,
    write_automatic_kpoints,
)

grid = automatic_kpoint_grid(40, poscar="POSCAR")
write_automatic_kpoints(grid, "KPOINTS")
update_incar({"ENCUT": 520, "ISPIN": 2}, "INCAR")
assembled = assemble_potcar("/data/vasp/potpaw_PBE", poscar="POSCAR", output="POTCAR")
print([(item.species, item.variant, item.source) for item in assembled.choices])
```

The package covers:

- **Preparation** — {py:func}`~httk.codes.vasp.prepare_vasp_inputs` driven by
  {py:class}`~httk.codes.vasp.VaspPreparationOptions`, k-point grids
  ({py:func}`~httk.codes.vasp.automatic_kpoint_grid`,
  {py:func}`~httk.codes.vasp.write_automatic_kpoints`), POTCAR assembly
  ({py:func}`~httk.codes.vasp.assemble_potcar`), INCAR reading and updating,
  {py:func}`~httk.codes.vasp.calculate_nbands`, POSCAR normalization, scaling and
  rattling, and {py:func}`~httk.codes.vasp.contcar_to_poscar`.
- **Execution and diagnosis** — {py:func}`~httk.codes.vasp.run_vasp` supervises
  one VASP process and returns a classified
  {py:class}`~httk.codes.vasp.VaspRunReport`, removing a stale `OUTCAR` and
  `OSZICAR` first so an earlier run's errors cannot stop the new one, and a
  `STOPCAR` before and after every run so it cannot stop the next one
  (see [Soft stop](#soft-stop));
  {py:func}`~httk.codes.vasp.diagnose_vasp_files` reads VASP 5 and 6 output into
  structured diagnostics without changing inputs;
  {py:func}`~httk.codes.vasp.validate_vasp_workdir` checks VASP's conservative
  240-byte workdir-path limit.

- **Extraction and cleanup** — the final energy, volume, POTIM and plane-wave
  count, and {py:func}`~httk.codes.vasp.clean_vasp_outputs` for explicit pre-run
  cleanup.

`run_vasp` takes a command that names only the program, `["vasp_std"]` (the
`httk_vasp_run -- vasp_std` of Bash). The attempt's launch prefix, the parallel
start the workflow manager sets in `HTTK_WORKFLOW_LAUNCH` from the
`manager.launch_template` setting (or the built-in Slurm prefix), is prepended
to it; `launch=False` (`--no-launch`) runs the command as given. By default the
command starts through the launch wrapper {py:mod}`httk.codes.vasp.launch`
({doc}`details`), which selects the non-collinear (`vasp.ncl_command`) or
Gamma-only (`vasp.gamma_command`) binary when the inputs need one and the
setting is configured (otherwise the given command runs), writes
planned `KPAR`/`NCORE` into the `INCAR` unless it sets them already, rounds
`NBANDS` to the band-group count (`vasp.nbands_rounding = off` opts out), and applies
the prefix itself; `dispatch=False` (`--no-dispatch`) runs the command directly
behind the prefix, as before. The run report's `process.argv` is then the
wrapper's command line, not the VASP program's, and the configured variant
commands are refused like the main one when they start with a launcher. A command that
already starts with a launcher such as `mpirun` or `srun` is refused when a
prefix applies. A leftover launcher (for example `vasp.command = "srun -n 32 vasp_std"`) is refused by `run_vasp` with a `ValueError` when a prefix applies; the Python VASP workflows catch only `OSError`, so the attempt ends as a runner error whose message explains the fix, and the Bash runner reports "could not run VASP at all (status 2)" with the explanation on stderr.

A few behaviors make a run reproducible and a retry meaningful ({doc}`details`
states them in full):

- **One k-point default.** {py:func}`~httk.codes.vasp.write_automatic_kpoints`,
  {py:class}`~httk.codes.vasp.VaspPreparationOptions` and the Bash API all start
  at `DEFAULT_KPOINT_CENTERING`, which is `Monkhorst-Pack`, because the remedy
  ladder promotes `Gamma` as the fix for two k-point failure classes.
- **Explicit tags win.** `VaspPreparationOptions.incar_tags` is written before
  anything is derived, and no derived value overwrites a tag the caller set. A
  `None` (JSON `null`) value removes the tag and leaves it to VASP's own default,
  as `update_incar({"TAG": None})` and `httk_vasp_unset_tag TAG` do.
- **A rattle needs entropy.** {py:func}`~httk.codes.vasp.rattle_poscar` requires
  an explicit `seed` or an `entropy` string, normally attempt-derived, because two
  retries that rattle identically are two identical calculations.
- **Cleanup keeps its own evidence.** {py:func}`~httk.codes.vasp.clean_vasp_outputs`
  preserves `CONTCAR` and `vasp-run-report.json` unless they are named in
  `also_remove`.
- **Provenance is recorded.** {py:func}`~httk.codes.vasp.assemble_potcar` returns a
  {py:class}`~httk.codes.vasp.PotcarAssembly` naming the variant, source, digest and
  `TITEL` of every chosen potential and writes the same record as
  `POTCAR.provenance.json`.
- **A species can be pinned to one variant.** `assemble_potcar(..., variants={"Hf": "Hf_pv"})`
  and {py:class}`~httk.codes.vasp.VaspPreparationOptions` `potcar_variants` override the
  suffix policy for the named species; a named variant missing from the library is an
  error, never a fallback, and the provenance marks that choice `override`. The Bash
  form is `httk_vasp_prepare_potcar LIBRARY --variants "Hf=Hf_pv Zr=Zr_sv"`, and the workspace
  setting `vasp.potcar_variants` takes the same string (the runners in *workflows-vasp*
  read it).

## Bash

A Bash runner sources the *httk-workflow* Bash API first and the VASP API second;
the manager exports both paths into every attempt:

```bash
source "$HTTK_WORKFLOW_BASH_API"
source "$HTTK_WORKFLOW_VASP_BASH_API"
httk_workflow_runner example.vasp prepare run

step_prepare() {
    httk_vasp_prepare_kpoints 40
    httk_vasp_set_tag ENCUT 520
    httk_workflow_advance run
}
```

The `httk_vasp_*` functions correspond directly to the Python helpers: `prepare`,
`prepare_kpoints`, `prepare_potcar`, `get_tag`, `set_tag`, `unset_tag` (which
removes a tag so VASP uses its default, and succeeds when it is absent) and
`nbands` (the optional conservative estimate of `calculate_nbands`, which
preparation no longer applies; without an INCAR `MAGMOM` it reads the POSCAR
comment's `[MAGMOM=...]`, else VASP's 1 per ion); `run`,
`diagnose` and `report_problems` (which prints the distinct non-warning diagnostic
codes of a run report, one per line); `soft_stop_mintime` (which prints the
`mintime` to resume a soft-stopped run with, see [Soft stop](#soft-stop)); `remedy_plan`, `remedy_apply` and
`remedy_reapply` (which prints the replayed changes as JSON); `finalize` (see
[Finalizing outputs](#finalizing-outputs)); `preclean`,
`clean_outcar` (in place), `normalize_poscar`,
`scale_poscar`, `rattle_poscar`, `promote_contcar`, and the energy, volume, POTIM,
plane-wave and POTCAR-summary extractors. Each is one `vasp-*` bridge command, and
every option of that command is available because arguments pass through
untouched. A legitimately absent answer, such as an INCAR tag that is not set,
exits `1`; a refused call exits `2` with the reason on stderr. `httk_vasp_run` and
`httk_vasp_diagnose` exit `20` on a structured diagnostic stop, `httk_vasp_run`
exits `21` when the calculation completed without converging, `22` on a process
failure, `23` when a `STOPCAR` stopped it (`stopped`) and `124` on a timeout, and
`httk_vasp_remedy_plan` exits `3` when the policy has no safe action left. A
complete Bash VASP runner is `vasp.relax-bash` of workflows-vasp.

## Remedy ladder

Remedies are never automatic: they are planned from diagnostics, then applied
explicitly.

```python
from httk.codes.vasp import apply_vasp_remedy, job_remedy_history_path, plan_vasp_remedy, run_vasp

report = run_vasp(["vasp_std"], directory=workdir)
history = job_remedy_history_path(payload)
decision = plan_vasp_remedy(report.diagnostics, directory=workdir, history_path=history)
if not decision.give_up:
    apply_vasp_remedy(decision, directory=workdir, history_path=history)
```

{py:func}`~httk.codes.vasp.plan_vasp_remedy` validates every rung of the ladder
against the calculation directory and skips one it cannot execute (k-point
remedies need a Gamma or Monkhorst-Pack automatic-mesh KPOINTS, so line-mode and
explicit files are protected) or one containing an operation named in its `excluded_operations` argument, so
{py:func}`~httk.codes.vasp.apply_vasp_remedy` never receives a remedy it would have
to refuse. Applying a decision uses a replayable workdir batch and records the
before and after input digests. The escalation history belongs beside the job
state ({py:func}`~httk.codes.vasp.job_remedy_history_path`), so a job with an
isolated workdir keeps climbing the ladder instead of silently restarting it.

A staged workflow that re-prepares INCAR and KPOINTS from a new template at each
stage calls {py:func}`~httk.codes.vasp.reapply_vasp_remedies` right after
{py:func}`~httk.codes.vasp.prepare_vasp_inputs`: it replays the INCAR and k-point
edits of every recorded remedy onto the fresh inputs (k-point edits only onto an
automatic mesh), as *httk* v1's remedies did,
skips the one-time structure edits, and leaves the history untouched.

Policies are a registry: {py:func}`~httk.codes.vasp.register_remedy_policy` adds
one, {py:func}`~httk.codes.vasp.remedy_policy_names` lists them, and an unknown
name is refused with the alternatives named. `reviewed-v1` is registered by the
package itself and is the default. A group whose practice differs registers its own
policy rather than editing the package. {doc}`details` documents the reviewed
ladder, including its ZHEGV recovery, in full.

## Supervision

{py:func}`~httk.codes.vasp.run_vasp` supervises VASP live, as *httk* v1's checkers
did. Every OUTCAR, OSZICAR, stdout and stderr line passes the built-in checks of
{py:data}`~httk.codes.vasp.VASP_CHECKS`: each
{py:class}`~httk.codes.vasp.VaspCheck` names a diagnostic `code`, the `pattern` it
matches, a `severity`, and whether a match should `stop` the run. Beside the
table, `realspace_allocation_too_large` stops a run whose real-space projection
needs more than 500000 KBytes. A stopped run is classified `diagnosed_stop`, and
the remedy planner chooses its remedy by the diagnostic code.

A per-code policy changes what a built-in check does: `stop` ends the run,
`continue` keeps the diagnostic but lets the run go on, and `ignore` drops it
entirely, so neither the report nor the remedy planner sees it. An unknown code is
refused. The policy governs the live checks only: the post-run diagnosis of an
incomplete or nonconverged calculation cannot be waived.

Extra supervision is added beside the built-in checks: in-process `monitors`, or
v1-style executable `checkers` in any language, given as
{py:class}`~httk.workflow.codes.CheckerSpec` (in Bash, a
`httk-workflow-checker-spec` JSON file per `--checker`). A checker reads the
supervision events as JSON lines on stdin and answers with diagnostics that may
request a stop; the protocol is section 8 of the *httk-workflow*
{doc}`httk-workflow:details/httk_v1_migration_guide`. A checker that emits a
built-in code, say `edddav_zhegv`, gets that code's remedy. Swapping a built-in
check for your own is `ignore` on its code plus your checker.

```python
from httk.codes.vasp import run_vasp
from httk.workflow.codes import CheckerSpec

report = run_vasp(
    ["vasp_std"],
    directory=workdir,
    policy={"lreal_false": "continue", "brmix": "stop"},
    checkers=(CheckerSpec(("/opt/checks/my_checker.py",)),),
)
```

The Bash form takes the policy as a string:
`httk_vasp_run --policy "lreal_false=continue brmix=stop" --checker my-checker.json -- vasp_std`.
A checker's command runs from the caller's working directory, so name it by an
absolute path when that is not the workdir. Inside the run directory a checker
may follow only VASP's own output files (`OUTCAR`, `OSZICAR`, `vasp.out`,
`vasp.err`, `REPORT`, `XDATCAR`, `PCDAT`, `EIGENVAL`, `DOSCAR`, `PROCAR`,
`IBZKPT`, `vasprun.xml`, `ML_LOGFILE`), and they are removed before each run;
files outside the run directory are followed and never touched. The built-in
checks read only VASP's own output, not the checkers' sources.
{py:func}`~httk.codes.vasp.read_checker_specs` reads checkers shipped as job files:
it loads each named spec file, and turns an `argv` element starting with `./`
(`./brmix.awk` next to `files/brmix-checker.json`) into the absolute path of that
file beside the spec, so the checker runs from any workdir; other elements are
kept as written; `--checker` reads its files the same way.
The VASP workflow runners take the policy from the job parameter
`diagnostic_policy`, else from the workspace setting `vasp.diagnostic_policy` in
its string form; those parameters are documented in *workflows-vasp*.

## Soft stop

A workflow manager stops a running attempt shortly before its allocation ends,
and the attempt then restarts from its inputs; a VASP relaxation loses every
ionic step it made. With `soft_stop` set, {py:func}`~httk.codes.vasp.run_vasp`
writes a `STOPCAR` a little earlier instead, so VASP ends cleanly and the
workflow can continue from what it wrote:

- `soft_stop="ionic"` writes `LSTOP = .TRUE.`: VASP stops after the current ionic
  step. Use it for relaxations, which resume from the `CONTCAR`.
- `soft_stop="electronic"` writes `LABORT = .TRUE.`: VASP stops after the current
  electronic step. Use it for a long SCF that writes a `WAVECAR`, which resumes
  with `ISTART = 1`.

The times come from the attempt. `stop_warning` defaults to
`HTTK_WORKFLOW_STOP_WARNING`, which the manager sets from the step's `warntime`
resource (for example `[workflow.steps.run.resources] warntime = "5:00"`) as that
long before the deadline, and `deadline` defaults to `HTTK_WORKFLOW_DEADLINE`.
The `STOPCAR` is written once, when the clock reaches the earlier of
`stop_warning` and, once a step has completed, the deadline less three average
steps (ionic steps for `ionic`, electronic steps for `electronic`, read from
`OSZICAR` as it grows). This is custodian's `WalltimeHandler` rule with the
declared `warntime` as the floor. **Without a known stop warning or deadline,
nothing is ever written**, so a run outside a workflow attempt, or in an attempt
with neither `maxtime` nor a known allocation end, is not affected.

A run that VASP's `OUTCAR` or captured `vasp.out` reports as stopped by a
`STOPCAR`, whoever wrote it, is classified `stopped`:

- `hard stop encountered` (`LABORT`) is always `stopped`;
- `soft stop encountered` (`LSTOP`) is `stopped` only when `NSW` exceeds 1, fewer
  than `NSW` ionic steps completed and `reached required accuracy` is absent;
  otherwise the run finished anyway and keeps its classification;
- a timeout, a stop diagnostic or a nonzero exit status keeps its own
  classification; `stopped` takes precedence over `nonconverged` and over a missing
  `OUTCAR` footer.

The report member `soft_stop` records `mode`, `requested_at` (the epoch second the
`STOPCAR` was written), `lead_seconds` (the deadline less `requested_at`) and
`acknowledged` (`soft` or `hard`). {py:func}`~httk.codes.vasp.soft_stop_mintime`
turns a `stopped` report into a `mintime` for the activation that resumes: twice
the lead, at least one minute, as `H:MM:SS`, so a manager about to drain does not
pick the job up again only to stop it at once.

```python
from httk.codes.vasp import contcar_to_poscar, run_vasp, soft_stop_mintime

report = run_vasp(["vasp_std"], directory=workdir, soft_stop="ionic")
if report.classification == "stopped":
    contcar_to_poscar(workdir / "CONTCAR", reference=workdir / "POSCAR", output=workdir / "POSCAR")
    mintime = soft_stop_mintime(report)
```

{py:func}`~httk.codes.vasp.contcar_to_poscar` replaces its output atomically, so
an attempt stopped while promoting leaves either structure, never half of one.
In Bash the option is `httk_vasp_run --soft-stop ionic -- vasp_std`, exit status
`23` means `stopped`, and `httk_vasp_soft_stop_mintime [REPORT]` prints the
duration or exits `1` with no output when there is none.

## Finalizing outputs

A succeeded VASP job finalizes its outputs before it publishes them and
succeeds, as *httk* v1 did at the end of a job:

```python
from httk.codes.vasp import finalize_job, find_output


@run.step
def finish(a):
    finalize_job(a)
    for name in ("CONTCAR", "OUTCAR", "vasprun.xml"):
        if (path := find_output(a.workdir, name)) is not None:
            a.put(path, path.name)
    a.succeed()
```

{py:func}`~httk.codes.vasp.finalize_job` runs
{py:func}`~httk.codes.vasp.finalize_outputs` on the workdir and the payload's
`files/`:

1. every `OUTCAR` in the workdir is cleaned in place by {py:func}`~httk.codes.vasp.clean_outcar`,
   which removes the per-k-point eigenvalue/occupation blocks and the k-point
   listings byte-for-byte as *httk* v1's `VASP_CLEAN_OUTCAR` did (marker lines
   included); energies, structures, forces, stresses, magnetization and the
   completion footer stay, so `OutcarFile` reads the same values;
2. every `POTCAR` in either, a copyrighted file that must not be sealed or redistributed,
   is replaced by {py:func}`~httk.codes.vasp.summarize_potcar` with
   `POTCAR.summary` (its headers) and `POTCAR.sha256` (`sha256sum` format, so
   `sha256sum -c POTCAR.sha256` verifies a reassembled POTCAR); a compressed
   `POTCAR.gz` (or other suffix) is summarized and checksummed by its
   decompressed bytes, and a `POTCAR` symlink by the file it points to, of
   which only the link is removed. In the workdir the summary and checksum are
   then compressed with everything else, so decompress them before checking
   (`zstd -d POTCAR.sha256.zst`). A succeeded job therefore needs a POTCAR
   again (library assembly or restaging) to be rerun;
3. every other regular file in the workdir, WAVECAR, CHGCAR and CHG included, is
   compressed, by default with Zstandard level 3 (`OUTCAR.zst`), with as many
   workers as {py:func}`~httk.codes.vasp.default_compress_workers` finds in the
   attempt's allocation on this host. An older compressed copy of a file being
   compressed (an `OUTCAR.gz` beside a fresh `OUTCAR`) is removed, so readers
   never find a stale one. Nothing in `files/` other than the POTCAR changes.
   Dot files, symlinks and already compressed files are left alone. Each
   directory with files compressed also gets a plain `uncompressed.sha256`
   holding the SHA-256 of each file's uncompressed content (`sha256sum` format,
   so `sha256sum -c uncompressed.sha256` checks the directory after
   decompression); it is a payload file like any other, so the job seal covers it.

Every step is atomic and idempotent, so a finalization interrupted at any point
completes when it runs again; the partial temporaries it left are removed
then, and no other dot file is touched. Five settings, read through `Attempt.setting` (a
job parameter, an `HTTK_VASP_*` variable, or a workspace setting), configure it:

| Setting | Values | Default |
|---|---|---|
| `vasp.compress` | `zst`, `bz2`, `gz`, `xz`, `none` | `zst` |
| `vasp.compress_level` | integer | the codec's (zst 3, bz2 9, gz 9, xz 6) |
| `vasp.compress_workers` | positive integer | from the allocation |
| `vasp.clean_outcar` | boolean (`true`/`false`, `yes`/`no`, `1`/`0`) | `true` |
| `vasp.summarize_potcar` | boolean | `true` |

A JSON `null`, or the string `null`, for any of them means unset, so the
default applies.

A Bash runner calls `httk_vasp_finalize`, which reads the same settings with
`httk_workflow_setting` and produces the same files. It is the bridge command
`vasp-finalize [--compress M] [--level N] [--workers N] [--no-clean-outcar]
[--keep-potcar] [--compress-root DIR]... ROOT...` on the workdir and
`$HTTK_WORKFLOW_JOB_DIR/files`. Since Bash API 6, `httk_vasp_clean_outcar
[--path OUTCAR]` cleans in place, as `clean_outcar` does; its former
`--output` option (which wrote `OUTCAR.cleaned`) was removed.

Readers of a finalized job find files whether or not they were compressed:
{py:func}`~httk.codes.vasp.find_output` returns `OUTCAR` or `OUTCAR.zst`,
{py:func}`~httk.codes.vasp.read_output_bytes` and
{py:func}`~httk.codes.vasp.read_output_text` decompress, and
{py:func}`~httk.codes.vasp.copy_output` writes a plain copy (a WAVECAR seed for a
follow-up calculation, say). The plain-text extractors
(`last_oszicar_energy`, `last_vasprun_volume`, `outcar_potim`,
`outcar_plane_wave_count`) and `contcar_to_poscar` read a compressed copy when
the plain file is missing, and every *httk₂* reader (`httk.core.load`,
`VASPOutputs`, collection) decompresses `.zst` transparently.

## Collect

{py:mod}`httk.codes.vasp.collect` holds the building blocks of a VASP
workflow's collect hook. The hook itself decides which files hold its outputs,
since that is what distinguishes one workflow from another; the helpers read
them:

* {py:func}`~httk.codes.vasp.collect.read_structure` reads a CONTCAR (or any
  other VASP structure file) as a structure, at the coordinate `precision` (Å)
  it is given, else the one the reader infers from the digits written;
* {py:func}`~httk.codes.vasp.collect.structure_precision` derives that
  precision from the calculation's own convergence settings as its OUTCAR
  echoes them: the magnitude of `EDIFFG` for a relaxation, else of `EDIFF`,
  and 0.001 Å without a usable OUTCAR;
* {py:func}`~httk.codes.vasp.collect.read_total_energy` reads the final energy
  (`energy(sigma->0)`) of an OUTCAR as a `total_energy` property record, and
  refuses an OUTCAR without VASP's completion footer, so an unfinished run is
  never collected as converged.

All of them need *httk-atomistic* for the VASP file readers, and all read
compressed files (`OUTCAR.zst`) as well.

A hook locates a file with `record.result_file` and reads a parameter with
`record.parameter`, both on `httk.workflow.collecting.JobRecord`: a job with
transactional data is read from its committed data (below `data_prefix`, and
under another name when the runner published it under one), any other job from
its persistent workdir.

The collect hook of the relax-then-static workflow of workflows-vasp shows
them; its relaxation is archived under `relax/` in the workdir while the static
stage runs in the workdir itself, and `publish` puts the stages under `relax/`
and `static/`:

```python
from httk.codes.vasp.collect import read_structure, read_total_energy


def collect(record):
    prefix = record.parameter("data_prefix", "") or ""
    return {
        "relaxed_structure": read_structure(record.result_file("relax/CONTCAR", data_prefix=prefix)),
        # Not relax/OUTCAR: the energy is the single point's, of the relaxed cell.
        "total_energy": read_total_energy(record.result_file("OUTCAR", data_prefix=prefix, published="static/OUTCAR")),
    }
```

### Recognized calculations

Two collectors, `vasp.calculation.relax` and `vasp.calculation.static`, let
`httk.workflow.collect_tree(root)` collect finished free-standing VASP runs: a
directory holding an OUTCAR and a POSCAR is classified by
{py:func}`~httk.codes.vasp.collect.classify_vasp_calculation` from the echoed
`NSW` and `IBRION`. A relaxation (`NSW > 0`, `IBRION` 1-3) yields the initial
and relaxed structures and the total energy; a static run (`NSW = 0` or
`IBRION = -1`) yields the initial structure and the energy. Molecular dynamics
and other `IBRION` values are reported as unclaimed. The identity is a digest
of INCAR, POSCAR, KPOINTS and POTCAR, so moving a directory keeps it.
