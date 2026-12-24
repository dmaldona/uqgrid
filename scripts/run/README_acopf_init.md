# ACOPF-Initialized Scenario Generator

`generate_scenarios_acopf_init.py` builds ProbML-compatible transient
stability datasets from UQGrid operating-point candidates. Production rows can
use either ExaJuGO ACOPF initialization or direct UQGrid PF initialization before
dynamic replay.

This generator is separate from `generate_scenarios.py`. The original generator
does not import ExaJuGO and its behavior is unchanged.

## Workflow

Production mode runs this ACOPF pipeline for each accepted operating point:

1. Generate a PF-screened UQGrid operating-point candidate using the same
   target-mode candidate logic as `generate_scenarios.py`.
2. Patch an ExaJuGO RAW case with the candidate loads.
3. Run ExaJuGO ACOPF to convergence with the patched RAW and base ROP.
4. Import the selected iteration into a fresh UQGrid system.
5. Solve PF, redistribute excess slack Pg within the cap and validate in UQGrid.
6. Replay every configured fault in parallel.
7. Compute final and minimum TSI during replay.
8. Append one row to final and min ProbML NPZ files only after all faults pass.

With `--acopf-probability 0.0`, production skips ExaJuGO and uses the direct
UQGrid path instead:

```text
UQGrid PF-screened candidate -> UQGrid dynamic replay -> TSI
```

For values between `0.0` and `1.0`, the source is sampled once per operating
point. All faults for that operating point use the same source.

Dense dynamic histories are discarded by default.

## Sampling ACOPF iterations

Production places one final solution in a randomly chosen slot of every five
**accepted ACOPF rows**. This gives 20% finals in each complete block. A
partial block can contain zero or one final. Direct-PF rows and failed
attempts do not advance the slot. All faults share one draw and one dispatch.

For the other four slots, the Julia driver samples uniformly from Ipopt
iterations 1 through N−1. The callback holds the previous iterate and a
reservoir sample. An iterate enters the reservoir only when the next index
arrives. This excludes iteration zero and keeps the final iteration N out of
intermediate draws. The optimizer completes its usual objective and must
report a solved status and feasible primal point before export. A solve
without the requested kind of iterate is rejected. A failed PF or replay
also rejects the proposal. Production tries a new candidate for that slot.

The source seed and accepted ACOPF count determine the final slot. The source
seed and sample index separately seed the intermediate draw. Standalone
smokes and the handoff validator use the requested sample index for both
positions. Each runs one draw, which can fail the cap or a PF check.
With the default source seed 1234, index 1 requests a final solution and
index 7 requests an intermediate iteration.

### Slack Pg redistribution

Set `acopf_initialization.slack_redistribution_cap_mw` in JSON or pass
`--slack-redistribution-cap-mw` on the CLI. The default is **3 MW**.
The cap bounds the total non-slack Pg increase from the original schedule,
including loss corrections. Zero rejects excess that needs redistribution.
Values must be finite and nonnegative.

When solved slack Pg exceeds its upper bound by more than the configured
generator tolerance, share the excess in proportion to available non-slack
headroom. Rerun AC PF with the same Q-limit settings and adjust the total
increase for changed losses. Keep load, voltage controls, shunts, original
slack setpoint and Q schedules fixed. Each trial starts from the original
dispatch. Reject unresolved excess after eight passes, insufficient headroom,
or a binding cap that leaves excess. Redistribution currently requires one
electrical island and one slack generator. Direct UQGrid rows are unchanged.

The cap and validation tolerance are independent. For example, with a
3 MW generator tolerance, a 2 MW excess needs no correction. At the cap,
a remaining excess is acceptable only within the configured tolerance.

**Follow-up** — adopt ExaJuGO's unrelaxed line and transformer limits in a
future validation change. Evaluate each line terminal against
`RATEA × terminal_voltage_pu` and transformers against their MVA ratings.
For now, keep the configured UQGrid checks. A corrected slack Pg can coexist
with an overloaded radial feeder under the ExaJuGO definition.

## Final Power-Flow Contract

Both initialization sources use the same final UQGrid power flow immediately
before dynamic device initialization. Configure it under `integration`:

```json
"integration": {
  "method": "cn",
  "steps": -1,
  "petsc": false,
  "enforce_q_limits": true,
  "q_limit_tolerance": 1e-8,
  "max_q_limit_iterations": null,
  "enforce_dynamic_limits": true,
  "dynamic_limit_tolerance": 1e-8,
  "dynamic_limit_release_tolerance": 1e-10,
  "max_dynamic_limit_iterations": 20,
  "power_flow_validation": {
    "enabled": true,
    "residual_tolerance": 1e-8,
    "generator_limit_tolerance": 1e-6,
    "voltage_min": 0.9,
    "voltage_max": 1.1,
    "branch_loading_max": 1.0,
    "branch_limit_tolerance": 1e-5,
    "active_set_voltage_tolerance": 1e-6
  }
}
```

`enforce_q_limits` defaults to `true`, `q_limit_tolerance` defaults to `1e-8`,
and `max_q_limit_iterations` defaults to `null`. Set
`enforce_q_limits=false` only when an unconstrained legacy operating point is
required. Final validation remains disabled unless
`power_flow_validation.enabled=true` because voltage and branch thresholds are
model-specific.

Both initialization sources default to native Crank-Nicolson (`method="cn"`,
`petsc=false`) with `steps=-1`. Set `petsc=false` in existing configurations
that explicitly enable PETSc to use the native solver. The normalized time grid
includes the initialized sample at `t=0` and exact off-grid fault transitions.

Hard dynamic limits default to enabled. Valid parsed SEXS `EMIN`/`EMAX` bounds
are enforced by native and PETSc backward Euler and Crank-Nicolson, HERK2,
and HERK4. `dynamic_limit_tolerance` defaults to `1e-8`,
`dynamic_limit_release_tolerance` defaults to `1e-10`, and
`max_dynamic_limit_iterations` defaults to `20`. Set
`enforce_dynamic_limits=false` to recover legacy unconstrained behavior.
Models without enabled bounded states continue through the legacy backend path
and report zero enabled limiter states.

This final contract applies identically to ExaJuGO-initialized and direct
UQGrid-PF rows. It is separate from:

- `operating_point.q_limit_mitigation`, which screens the candidate before
  source selection;
- the ACOPF-only post-ExaJuGO PF handshake check, which verifies solution
  import, ordering, convergence, and residual before fault replay.

A final validation failure rejects the operating point before dynamics with
`reject_reason="power_flow_validation_failed"`. The structured validator
result is stored as `power_flow_validation` in
`acopf_init_diagnostics.jsonl`; successful accepted-fault diagnostics are also
retained in `simulation_log.json`.

Dynamic-limit failures use
`reject_reason="dynamic_limit_initialization_failed"` when the initialized
state is invalid and `reject_reason="dynamic_limit_runtime_failed"` for
active-set or projection failures during replay. Their structured
`dynamic_limit_diagnostics` are retained in the diagnostics JSONL, and
successful limiter diagnostics are retained in `simulation_log.json`.

## PF-To-Replay Handoff Validation

`validate_acopf_init_handoff.py` is a validation utility for checking both
initialization paths with the configured PF and dynamic-limit contract. It does
not modify the scenario generator.

The ACTIVSg500 C8 commands and array dimensions below are concrete examples,
not model requirements. The generator and validator resolve model files,
device counts, fault axes, and feature widths from the supplied configuration
and UQGrid model. Models without SEXS exciters remain supported; the Efd
initialization check is reported as not applicable for those models. When SEXS
models are present, their initialized Efd values are checked against the parsed
`EMIN`/`EMAX` bounds, and their dynamic trajectories can differ from otherwise
equivalent models without SEXS.

The utility requires a config with the final PF contract enabled:

```json
{
  "integration": {
    "enforce_q_limits": true,
    "q_limit_tolerance": 1e-8,
    "max_q_limit_iterations": null,
    "enforce_dynamic_limits": true,
    "dynamic_limit_tolerance": 1e-8,
    "dynamic_limit_release_tolerance": 1e-10,
    "max_dynamic_limit_iterations": 20,
    "power_flow_validation": {
      "enabled": true,
      "residual_tolerance": 1e-8,
      "generator_limit_tolerance": 1e-6,
      "voltage_min": 0.9,
      "voltage_max": 1.1,
      "branch_loading_max": 1.0,
      "branch_limit_tolerance": 1e-5,
      "active_set_voltage_tolerance": 1e-6
    }
  }
}
```

Derive the validation config from the exact production config. Preserve the
existing perturbation, `dt`, `ton`, and `toff` values.

Check the ACOPF handoff with five undisturbed native Crank-Nicolson steps.

```bash
python scripts/run/validate_acopf_init_handoff.py operating-point \
  /path/to/scenario_config.json \
  --source acopf --sample-idx 7 \
  --output-dir /scratch/$USER/handoff/acopf_native_cn \
  --no-petsc \
  --method cn \
  --julia "$JULIA" \
  --exajugo-root "$EXAJUGO_ROOT" \
  --exajugo-base-raw "$EXAJUGO_BASE_RAW" \
  --exajugo-base-rop "$EXAJUGO_BASE_ROP" \
  --uqgrid-root "$UQGRID_ROOT"
```

Check the direct UQGrid PF handoff with the same solver.

```bash
python scripts/run/validate_acopf_init_handoff.py operating-point \
  /path/to/scenario_config.json \
  --source uqgrid_pf \
  --output-dir /scratch/$USER/handoff/uqgrid_native_cn \
  --no-petsc \
  --method cn \
  --uqgrid-root "$UQGRID_ROOT"
```

When no method or backend override is supplied, the validator uses the exact
`integration.method` and `integration.petsc` settings from the config. Each
command checks the final PF diagnostics, initialized DAE
residual, parsed SEXS `EMIN`/`EMAX` bounds when SEXS models are present, and
no-disturbance trajectory drift. The flat-trajectory check runs with no
registered fault.

Validate a generated final/min dataset and its restart files:

```bash
python scripts/run/validate_acopf_init_handoff.py dataset \
  --output-dir /scratch/$USER/handoff/mixed \
  --probml-basename tsi_probml_fullinputs_<model> \
  --expected-sources acopf,uqgrid_pf \
  --expected-fault-count 2
```

The operating-point and dataset commands write JSON reports in their output
directories, print checkmarks to stderr, print the complete JSON report to
stdout, and exit nonzero when any gate fails. Dense histories are not written.

The Q-limit and `power_flow_validation` settings constrain the initialization
operating point only; they do not impose post-fault generator reactive-power
capability limits. Hard dynamic-state settings are separate: when
`enforce_dynamic_limits=true`, enabled SEXS `EMIN`/`EMAX` limits remain active
throughout the post-fault trajectory.

## Required Inputs

- A standard UQGrid scenario JSON config with model RAW/DYR paths.
- A Python environment that can import UQGrid and run the existing scenario
  generator helpers.
- A Julia executable, an ExaJuGO checkout, and ExaJuGO base RAW/ROP files when
  running smoke modes or production with `--acopf-probability > 0`.

The generator does not assume a fixed network size. Model paths, bus count,
device counts, feature width, and fault axes come from the scenario config and
loaded UQGrid model. The ExaJuGO base RAW/ROP pair must describe the same
network as the UQGrid RAW/DYR inputs, with compatible load and active-generator
ordering. The current ACOPF handshake patches loads in the RAW file and lets
ExaJuGO recompute generator dispatch.

Model RAW/DYR paths are resolved from the config path, current directory,
`--uqgrid-root`, `UQGRID_ROOT`, the installed UQGrid package root, then the
script repository root.

ACOPF path settings use this precedence:

1. CLI flags.
2. `acopf_initialization` config section.
3. Environment variables.
4. Built-in defaults where available.

The ACOPF settings are:

| Setting | CLI | Config key | Environment |
| --- | --- | --- | --- |
| Julia executable | `--julia` | `julia` | `JULIA` |
| ExaJuGO root | `--exajugo-root` | `exajugo_root` | `EXAJUGO_ROOT` |
| Base RAW | `--exajugo-base-raw` | `base_raw` | `EXAJUGO_BASE_RAW` |
| Base ROP | `--exajugo-base-rop` | `base_rop` | `EXAJUGO_BASE_ROP` |
| ACOPF timeout | `--acopf-timeout-s` | `acopf_timeout_s` | none |
| ACOPF probability | `--acopf-probability` | `acopf_probability` | none |
| Total redistribution cap (MW) | `--slack-redistribution-cap-mw` | `slack_redistribution_cap_mw` | none |
| Source seed | `--source-seed` | `source_seed` | none |

The timeout defaults to `300` seconds.
`acopf_probability` defaults to `1.0`, preserving ACOPF-only behavior.
`source_seed` defaults to `1234` and makes mixed-source row selection
deterministic by `sample_idx`.
Add `--use-source-seed-for-samples` to use that seed for load and generator
perturbations too, in both production and smoke modes. Without this flag,
perturbations keep the historical seed `1234`. For independent parallel
experiments, use different seeds and separate output directories.

## Startup Preflight

Generation commands run a lightweight startup preflight before creating output
state or starting PF, ExaJuGO, or dynamic replay work. The report is written to
stderr so stdout remains the final JSON progress payload.

Successful checks are marked with `✓`, skipped checks with `-`, and failed checks
with `✗`. The preflight validates the config was loaded, UQGrid RAW/DYR files can
be resolved, `generate_scenarios.py` is available, required Python imports are
available, PETSc is importable when `integration.petsc=true`, and ExaJuGO paths
are present when ACOPF initialization can be used. Direct-only production with
`--acopf-probability 0.0` skips ExaJuGO checks.

This is intentionally a cheap check. It does not run Julia, instantiate packages,
import ExaJuGO Julia dependencies, run ACOPF, or run UQGrid simulations.

## ExaJuGO Dependency Check

Run this once on a new local machine or cluster environment:

```bash
cd "$EXAJUGO_ROOT"
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
julia --project=. -e 'using Ipopt, JuMP; include("modules/SCACOPFSubproblems.jl"); using .SCACOPFSubproblems'
```

Keep `sample_acopf.jl` alongside the Python generator. It calls ExaJuGO's
`solve_basecase` and installs a JuMP optimization hook and Ipopt callback.
Use an Ipopt build with `GetIpoptCurrentIterate` support. The tested versions
are Julia 1.10.11, JuMP 1.14, Ipopt.jl 1.14.3 and Ipopt 3.14.19.

The case directory contains the following files before cleanup.

- `acopf_system/Basecase_solution.txt` and the optional flow and slack files
  describe the converged endpoint only.
- `acopf_solution/selected.txt` contains the sampled solution.
  `acopf_solution/iteration.txt` records k and N. Intermediate handoff
  reports omit the endpoint flow and slack comparisons.
- If Pg changed, the handoff writes `replay.txt` next to the imported
  solution. Fault workers and the dataset writer read that adjusted schedule.
  Otherwise both use the original selected schedule. The persistent handoff
  summary records `acopf_iteration` and `slack_redistribution`. Its full report
  retains the original sampled dispatch, adjusted Pg when applicable and
  PF-solved dispatch.

## ACTIVSg500 Local Development Example

These commands document the model used for local development and regression
testing. ACTIVSg500 paths, dimensions, fault buses, and C8 settings are examples
only and are not runtime defaults or model requirements.

### ACOPF Smoke

Runs one PF-screened candidate through ExaJuGO and post-ACOPF UQGrid PF
validation. It does not run dynamic replay or write ProbML rows.

```bash
/Users/emconsta/venvs/cnf-uqgrid-py313/bin/python \
  /Users/emconsta/Research/REPO/uqgrid-feature-acopf-init/scripts/run/generate_scenarios_acopf_init.py \
  /Users/emconsta/Research/REPO/base-surrogates-power-grid/CNF/838_tsi/config_ACTIVSg500_L1_04_C8.json \
  --smoke-acopf --sample-idx-start 7 \
  --output-dir /private/tmp/uqgrid_acopf_smoke \
  --julia /Users/emconsta/.juliaup/bin/julia \
  --exajugo-root /Users/emconsta/Research/REPO/exajugo \
  --exajugo-base-raw /Users/emconsta/Research/REPO/tsSLOPE/example/ACTIVSg500/case.raw \
  --exajugo-base-rop /Users/emconsta/Research/REPO/tsSLOPE/example/ACTIVSg500/case.rop \
  --target-accepted-scenarios 1 \
  --uqgrid-root /Users/emconsta/Research/REPO/uqgrid
```

### Replay Smoke

Runs one ACOPF-initialized operating point, two fault buses, and one impedance.
It writes one-row final and min NPZ files.

```bash
/Users/emconsta/venvs/cnf-uqgrid-py313/bin/python \
  /Users/emconsta/Research/REPO/uqgrid-feature-acopf-init/scripts/run/generate_scenarios_acopf_init.py \
  /Users/emconsta/Research/REPO/base-surrogates-power-grid/CNF/838_tsi/config_ACTIVSg500_L1_04_C8.json \
  --smoke-replay --sample-idx-start 7 \
  --output-dir /private/tmp/uqgrid_acopf_replay_smoke \
  --julia /Users/emconsta/.juliaup/bin/julia \
  --exajugo-root /Users/emconsta/Research/REPO/exajugo \
  --exajugo-base-raw /Users/emconsta/Research/REPO/tsSLOPE/example/ACTIVSg500/case.raw \
  --exajugo-base-rop /Users/emconsta/Research/REPO/tsSLOPE/example/ACTIVSg500/case.rop \
  --target-accepted-scenarios 1 \
  --fault-locations 142,143 \
  --n-jobs 2 \
  --uqgrid-root /Users/emconsta/Research/REPO/uqgrid
```

Expected smoke NPZ shapes for ACTIVSg500 with two fault buses and one
impedance:

```text
X       (1, 2, 262)
X_flat  (1, 524)
Y       (1, 2, 1)
```

### One-OP All-Bus Validation

This command runs one accepted operating point over all 500 ACTIVSg500 fault
buses with six parallel replay workers.

```bash
/Users/emconsta/venvs/cnf-uqgrid-py313/bin/python \
  /Users/emconsta/Research/REPO/uqgrid-feature-acopf-init/scripts/run/generate_scenarios_acopf_init.py \
  /Users/emconsta/Research/REPO/base-surrogates-power-grid/CNF/838_tsi/config_ACTIVSg500_L1_04_C8.json \
  --output-dir /private/tmp/uqgrid_acopf_allbus_one_op_njobs6 \
  --julia /Users/emconsta/.juliaup/bin/julia \
  --exajugo-root /Users/emconsta/Research/REPO/exajugo \
  --exajugo-base-raw /Users/emconsta/Research/REPO/tsSLOPE/example/ACTIVSg500/case.raw \
  --exajugo-base-rop /Users/emconsta/Research/REPO/tsSLOPE/example/ACTIVSg500/case.rop \
  --target-accepted-scenarios 1 \
  --fault-locations all \
  --n-jobs 6 \
  --uqgrid-root /Users/emconsta/Research/REPO/uqgrid
```

The completed validation produced:

```text
X       (1, 2, 262)
X_flat  (1, 524)
Y       (1, 500, 1)
sample_idx [0]
```

## Production / Cluster Run

On a cluster, prefer environment variables for machine-specific paths and put
outputs on scratch storage.

```bash
export JULIA=/path/to/julia
export EXAJUGO_ROOT=/path/to/exajugo
export EXAJUGO_BASE_RAW=/path/to/model/case.raw
export EXAJUGO_BASE_ROP=/path/to/model/case.rop
export UQGRID_ROOT=/path/to/uqgrid

python scripts/run/generate_scenarios_acopf_init.py \
  /path/to/scenario_config.json \
  --output-dir /scratch/$USER/uqgrid_acopf_init \
  --fault-locations all \
  --n-jobs 64
```

The accepted-row target, fault locations, fault impedances, parallelism, and
output basename are read from the supplied config unless overridden on the CLI.
Use `--target-accepted-scenarios 1` for a one-row validation run.

### Mixed-Source Production

Use `--acopf-probability` to mix ACOPF-initialized rows with direct UQGrid PF
rows:

```bash
python scripts/run/generate_scenarios_acopf_init.py \
  /path/to/scenario_config.json \
  --output-dir /scratch/$USER/uqgrid_mixed_init \
  --fault-locations all \
  --n-jobs 64 \
  --acopf-probability 0.5 \
  --source-seed 1234
```

This is approximate Bernoulli sampling per operating point, not an exact quota.
The chosen source is saved per row in the NPZ files.

## Restart and Status

Resume a production output directory after interruption:

```bash
python scripts/run/generate_scenarios_acopf_init.py \
  /path/to/scenario_config.json \
  --output-dir /scratch/$USER/uqgrid_acopf_init \
  --continue
```

`--continue` validates that final/min NPZ files, progress, scenario metadata,
simulation logs, fault axes, and the resolved integration contract agree before
appending rows. The contract includes the normalized time-grid version, method,
backend, `dt`, `steps`/`tend`, `ton`, and `toff`. Use a new output directory
or basename for runs that used ARKIMEX or predate the normalized time-grid
contract. It also includes Q-limit enforcement,
Q-limit tolerances, the complete final PF-validation policy, and all four
dynamic-limit settings. Changing any of these requires a new output or an
exactly matching resume configuration. Contracts without PF fields are
interpreted as Q-limit enforcement enabled with final validation disabled.
Contracts without dynamic-limit fields are interpreted as
`enforce_dynamic_limits=false` with default tolerances. Existing ML readers
remain compatible because the established NPZ arrays and shapes are unchanged.

Corrected transformer-rating import, switched-shunt handling, and the shared
early replay PF gate require fresh production outputs. Progress records
`handoff_correctness_version=2`;
`--continue` rejects older or different versions, while existing NPZ files and
read-only `--status` remain supported. Use the generator and the installed
`uqgrid` package from this same feature checkout so shunt provenance is available.

Keep `--source-seed` and `--use-source-seed-for-samples` unchanged on restart.
When ACOPF can run, progress also records the iteration policy and MW cap
in `sampling_config`. Use a fresh output directory for older ACOPF campaigns
or when changing these settings. A resume reconstructs the block position
from the saved source labels and checks any trailing rejected attempts against
the diagnostics. Legacy direct-only runs without sampling settings still check
the logged seed and warn about the unverifiable sampling flag.

Read status without running ACOPF, candidate generation, or replay:

```bash
python scripts/run/generate_scenarios_acopf_init.py \
  --status \
  --output-dir /scratch/$USER/uqgrid_acopf_init \
  --probml-basename tsi_probml_fullinputs_<model>
```

## Outputs

Production writes these files under `--output-dir`:

| File | Purpose |
| --- | --- |
| `<basename>_final.npz` | Final-time TSI ProbML dataset. |
| `<basename>_min.npz` | Minimum-over-time TSI ProbML dataset. |
| `acopf_init_progress.json` | Accepted count, next sample index, target, latest status. |
| `acopf_init_diagnostics.jsonl` | Per-step diagnostics and rejection records. |
| `acopf_init_diagnostics_summary.json` | Compact rejection and progress summary. |
| `scenario_metadata.json` | Per-fault scenario metadata with explicit TSI fields. |
| `simulation_log.json` | Per-fault replay log with `file: null` in normal mode. |
| `state_metadata.json` | UQGrid state metadata used to select generator angle states. |
| `handoff_diagnostics/op_<sample_idx>.json` | One atomic before/after PF report per prepared operating point, including rejected imports/PF checks. |

### Handoff Reports

Both initialization sources run an early PF check using replay's effective
`enforce_q_limits`, `q_limit_tolerance`, `max_q_limit_iterations`, and
`integration.power_flow_validation` policy. Baseline convergence/residual checks
remain active; the report explicitly says when full limit validation is disabled.
The standalone handoff validator also exposes `handoff_report_path` and
`handoff_summary` in its report.

Each report includes complete imported and PF-solved generator P/Q dispatch,
voltage and wrapped-angle changes, nodal P/Q mismatches, and terminal branch
P/Q, apparent power, and loading comparisons. Ranked lists are limited to ten
entries. Branch records include external bus IDs, circuit ID, element type,
transformer winding where applicable, and limiting terminal. Unrated and
uncomputable branch counts are explicit. The pre-PF flows are **UQGrid evaluated
at imported voltages**, not measured ExaJuGO flows. UQGrid uses fixed MVA ratings:
`max(abs(S_from), abs(S_to)) / RATEA` for lines and two-winding transformers, and
`abs(S_physical_terminal) / RATEA` for three-winding legs. The artificial
star-terminal power is not used for winding loading.

Optional `Basecase_slacks.txt` summaries separate P balance (MW), Q balance
(MVAr), line thermal, and transformer thermal (MVA-equivalent, despite the
source writer's MW header). Raw signed extrema, nonnegative sums/maxima, and
top entries are retained. ExaJuGO line allowances use
`RATEA * terminal_voltage_pu + thermal_slack`; transformer allowances use
`RATEA + thermal_slack`. Positive slack alone does not imply a material
violation, and these summaries introduce no rejection thresholds or penalty
changes. Acceptance still follows the configured UQGrid PF policy.

`Basecase_power_flow.txt`, when present, supplies terminal P only; source Q/S
remain unavailable. Circuit association requires matching active RAW section
counts and endpoint sequences before using RAW order, including parallel
circuits. Unsupported three-winding representations or mismatches leave the
association unavailable while retaining aggregate slack information. Missing,
malformed, or nonfinite optional sections are explicitly unavailable/partial,
never interpreted as zero. Direct-UQGrid rows mark ExaJuGO data not applicable.

Reports retain available imported/source diagnostics after PF failure. They live
outside removable ACOPF case directories; JSONL records and per-fault logs
reference the report and a compact summary rather than repeating dispatch
vectors. Workers do not recompute comparisons. A report-write failure stops the
run before NPZ append. NPZ keys, shapes, metadata, and source-setpoint feature
semantics are unchanged: PF-solved dispatch is diagnostic-only.

Both NPZ files contain these keys:

```text
X
X_flat
Y
sample_idx
fault_locations
fault_impedances
scenario_ids
initialization_source
acopf_feasible
meta
```

For `N` accepted operating points, `Ngen` active generators, `Nload`
loads, `Nfault` fault locations, and `Nimpedance` fault impedances:

```text
X       (N, 2, Ngen + Nload)
X_flat  (N, 2 * (Ngen + Nload))
Y       (N, Nfault, Nimpedance)
```

`X[i]` stores:

```text
[[pg_replay_nonzero, pl_acopf],
 [qg_acopf_nonzero, ql_acopf_uqgrid_sign]]
```

The final and min NPZ files intentionally store different scalar TSI targets.

`initialization_source` has shape `(N,)` and stores `"acopf"` or
`"uqgrid_pf"` for each operating-point row. `acopf_feasible` has shape `(N,)`
and is `True` when the parent ACOPF converged. The selected intermediate
iterate can have balance or other residuals before PF. For
UQGrid-direct rows, it is `False` because ExaJuGO was intentionally skipped.
The `meta` dictionary stores the normalized `integration_contract` used for
resume compatibility checks; existing readers that access only the established
arrays do not need to consume it.

## Stability Interpretation

TSI is computed from the spread in generator rotor angles:

```text
TSI = (2*pi - delta_max) / (2*pi + delta_max) * 100
```

- Stable fault: `TSI > 0`.
- Unstable fault: `TSI <= 0`.
- Stable operating point/scenario: all tested faults are stable.
- Unstable operating point/scenario: at least one tested fault is unstable.

## Disk and Debug Behavior

- Dense histories are discarded by default.
- Final and minimum TSI are computed immediately during replay.
- `simulation_log.json` uses `file: null` in normal mode.
- Accepted ACOPF case directories are deleted by default in production after a
  successful row write.
- Failed ACOPF case directories are kept by default for debugging.
- UQGrid-direct rows do not create ACOPF case directories.

Useful flags:

| Flag | Effect |
| --- | --- |
| `--keep-intermediate-acopf-cases` | Keep accepted ACOPF case directories. |
| `--keep-failed-acopf-cases` / `--no-keep-failed-acopf-cases` | Control failed case retention. |
| `--keep-fault-histories` | Write dense per-fault histories for debugging. |
| `--debug-tracebacks` | Include dynamic replay tracebacks in worker diagnostics. |

## Common Failure Modes

- ExaJuGO fails to converge, times out or has no eligible iteration.
- `slack_redistribution_cap_exceeded` means the bounded adjustment could
  not bring the slack generator within tolerance.
- The post-ACOPF UQGrid PF validation fails or exceeds the configured residual
  tolerance.
- Load or generator ordering does not match between ExaJuGO output and UQGrid.
- Load Q sign conventions are inconsistent.
- Shunt compensation or bus voltage initialization is missing.
- Dynamic-limit initialization or runtime active-set enforcement fails; inspect
  `dynamic_limit_diagnostics` for device, bound, event, and solver context.
- A dynamic fault replay fails; in production, any failed fault rejects the
  whole operating point and no NPZ row is appended.

Use `acopf_init_diagnostics.jsonl`, retained failed ACOPF case directories, and
the captured `acopf_stdout.txt` / `acopf_stderr.txt` files to debug rejected
candidates.
