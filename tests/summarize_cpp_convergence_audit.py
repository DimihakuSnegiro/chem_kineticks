"""Reproducible analysis of C++ results only; no solver or model reimplementation."""
import argparse
from pathlib import Path, PurePosixPath
import sys
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from chemar_dataset.analysis import values, trajectory_path, compare_trajectories
from chemar_dataset.pipeline import read_plan
from chemar_dataset.storage import atomic_json, read_json, sha256
from chemar_research.paths import archive_path

PROJECT = Path(__file__).resolve().parents[1]
ARCHIVE = PROJECT / "datasets/raw/dataset_convergence_audit"
PILOT = PROJECT / "datasets/raw/dataset_pilot_42"
PILOT_PLAN = PROJECT / "datasets/splits/dataset_pilot_42/plan.jsonl"
NAMES = ["H2", "OH", "H2O", "O2", "H2O2", "HO2", "H", "O"]


def recorded_input(name: str) -> Path:
    """Translate a provenance filename recorded on the original workstation."""
    path = PurePosixPath(name.replace("\\", "/"))
    start = next(i for i, part in enumerate(path.parts)
                 if part in {"src", "include", "data", "build-cpp17", "build"})
    return archive_path(PurePosixPath(*path.parts[start:]))


def summarize(output: Path, source: Path = ARCHIVE):
    ROOT = source
    plan = {e["experiment_id"]: e for e in read_plan(PILOT, plan_path=PILOT_PLAN)}
    report = dict(reference="existing unchanged C++ solver; all chemistry trajectories produced by C++",
                  acceptance_uses_physical_time=True, main_pilot_modified=False,
                  old_pairs=[], ladders=[], nonlinear_isolation=[], step_isolation=[], strict_cap_isolation=[], old_timeouts=[])
    for i in [100,39,72,57,29]:
        e = plan[i]
        original = values(trajectory_path(PILOT,e))
        old_fine = values(trajectory_path(PILOT/"convergence/factor_0.1",e))
        old = compare_trajectories(original,old_fine,NAMES)
        coarse_grid_error = float(np.max(np.abs(original["temperature_K"]-np.interp(original["time_s"],old_fine["time_s"],old_fine["temperature_K"]))))
        report["old_pairs"].append(dict(experiment_id=i, **old, old_one_sided_max_error_K=coarse_grid_error))
        curves = [values(trajectory_path(ROOT/"ladder"/f"rtol_{r:g}_nl_0.001",e)) for r in (1e-6,1e-7,1e-8,1e-9)]
        fine = curves[-1]
        comparisons = [dict(rtol=r,**compare_trajectories(v,fine,NAMES)) for r,v in zip((1e-6,1e-7,1e-8),curves[:-1])]
        adjacent = [compare_trajectories(curves[j],curves[j+1],NAMES) for j in range(3)]
        ratios = [adjacent[j]["max_temperature_error_K"]/adjacent[j+1]["max_temperature_error_K"] for j in range(2)]
        report["ladders"].append(dict(experiment_id=i, to_finest=comparisons, adjacent=adjacent,
                                      adjacent_temperature_reduction_ratios=ratios,
                                      original_vs_fixed_nonlinear_same_rtol=compare_trajectories(original,curves[0],NAMES)))
        failed=PILOT/"convergence/factor_0.01/runs"/f"{i:08d}"
        m=read_json(failed/"metadata.json"); raw=PILOT/"convergence/factor_0.01"/m["attempt_directory"]/"trajectory.csv"
        with raw.open("rb") as f:
            f.seek(max(0,raw.stat().st_size-256000)); chunk=f.read()
        lines=chunk.splitlines()[1:]
        if not chunk.endswith(b"\n"): lines=lines[:-1]
        tail=[]
        for line in lines:
            fields=line.split(b",")
            if len(fields)==89:
                tail.append((float(fields[0]),float(fields[1])))
        report["old_timeouts"].append(dict(experiment_id=i,error=m.get("error"),seconds=m["solver_seconds"],
                    partial_csv_bytes=raw.stat().st_size,last_complete_time_s=tail[-1][0],
                    last_temperature_K=tail[-1][1],median_last_saved_dt_s=float(np.median(np.diff([x[0] for x in tail])))))
    for i in [39,100]:
        e=plan[i];v=values(trajectory_path(ROOT/"ladder/rtol_1e-08_nl_0.001",e))
        for label in ["rtol_1e-8_nl_0.0001","rtol_1e-8_nl_1e-05"]:
            report["nonlinear_isolation"].append(dict(experiment_id=i,case=label,
                **compare_trajectories(v,values(trajectory_path(ROOT/"nonlinear"/label,e)),NAMES)))
        a=values(trajectory_path(ROOT/"step/rtol_1e-7_maxstep_1e-06",e))
        b=values(trajectory_path(ROOT/"step/rtol_1e-7_maxstep_1e-07",e))
        report["step_isolation"].append(dict(experiment_id=i,**compare_trajectories(a,b,NAMES)))
        tight_cap=values(trajectory_path(ROOT/"strict_cap/rtol_1e-8_nl_0.001_cap_1e-7",e))
        report["strict_cap_isolation"].append(dict(experiment_id=i,**compare_trajectories(v,tight_cap,NAMES)))
    report["run_manifests"]={}
    for suite in ["ladder","nonlinear","step","strict_cap"]:
        runs=read_json(ROOT/f"{suite}_runs.json")
        report["run_manifests"][suite]=dict(report_sha256=sha256(ROOT/f"{suite}_runs.json"),
            cases=[dict(case=r["case"],settings=r["settings"],status_counts=r["summary"]["status_counts"],
                        wall_seconds=r["summary"]["last_session"]["wall_seconds"],
                        rows=r["summary"]["successful_rows"]) for r in runs["runs"]])
        assert all(sha256(recorded_input(p))==digest for p,digest in runs["immutable_sha256"].items())
    original_metadata=read_json(PILOT/"metadata.json")
    assert all(sha256(PILOT/n)==original_metadata["files"][n]["sha256"] for n in ["experiments.parquet","trajectories.parquet"])
    report["immutable_inputs_solver_and_pilot_verified"]=True
    worst_old=max(report["old_pairs"],key=lambda r:r["max_temperature_error_K"])
    report["conclusions"]=dict(
        convergence_observed_on_tested_subset=all(all(r>1 for r in row["adjacent_temperature_reduction_ratios"]) for row in report["ladders"]),
        original_baseline_within_5K_of_finest=False,
        old_same_physical_time_difference_is_real=True,
        worst_old_experiment_id=worst_old["experiment_id"],
        old_max_temperature_difference_K=worst_old["max_temperature_error_K"],
        old_ignition_shift_s=worst_old["ignition_shift_s"],
        old_phase_aligned_temperature_difference_K=worst_old["phase_aligned_max_temperature_error_K"],
        timeout_cause="Excessively tightened normalized Newton criterion; verified by existing C++ implicit_step and controlled full runs",
        corrected_newton_tolerance=1e-3,
        tested_rtol_range=[1e-9,1e-6],
        exact_solution_error_certified=False,
        completed_cpp_full_runs=30)
    report["newton_probe_output"]=(PROJECT/"notebooks/archive/convergence_newton_probe_39.txt").read_text(encoding="utf-8")
    report["analysis_sha256"]={p.name:sha256(p) for p in [Path(__file__),PROJECT/"chemar_dataset/analysis.py",PROJECT/"tests/cpp_newton_probe.cpp"]}
    atomic_json(output/"audit_report.json",report)
    figures=output/"figures";figures.mkdir(parents=True,exist_ok=True)
    e=plan[39];a=values(trajectory_path(PILOT,e));b=values(trajectory_path(PILOT/"convergence/factor_0.1",e));old=next(r for r in report["old_pairs"] if r["experiment_id"]==39)
    shift=old["ignition_shift_s"];grid=np.union1d(a["time_s"],b["time_s"])
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    axes[0].plot(a["time_s"]*1e6,a["temperature_K"],label="pilot rtol=1e-6")
    axes[0].plot(b["time_s"]*1e6,b["temperature_K"],label="old rtol=1e-7")
    axes[0].set(xlim=(37.1,37.5),xlabel="Time [μs]",ylabel="T [K]",title="ID39: front timing");axes[0].legend(fontsize=8)
    c=np.interp(grid,a["time_s"],a["temperature_K"]);f=np.interp(grid,b["time_s"],b["temperature_K"])
    valid=(grid-shift>=b["time_s"][0])&(grid-shift<=b["time_s"][-1])
    axes[1].plot(grid*1e6,c-f,label="same physical time")
    axes[1].plot(grid[valid]*1e6,c[valid]-np.interp(grid[valid]-shift,b["time_s"],b["temperature_K"]),label="phase aligned (diagnostic)")
    axes[1].set(xlim=(37.1,37.5),xlabel="Time [μs]",ylabel="ΔT [K]",title="12.6 ns phase shift");axes[1].legend(fontsize=8)
    for r in report["ladders"]:
        adjacent=r["adjacent"]
        axes[2].loglog([1e-6,1e-7,1e-8],[m["max_temperature_error_K"] for m in adjacent],marker="o",label=f"ID{r['experiment_id']}")
    axes[2].set(xlabel="Coarser rtol",ylabel="Adjacent-level max |ΔT| [K]",title="Fixed Newton tolerance and step cap");axes[2].legend(fontsize=8)
    fig.tight_layout();fig.savefig(figures/"convergence_diagnosis.png",dpi=160);plt.close(fig)
    print(json.dumps(dict(completed_cpp_runs=30,immutable=True,report=str(output/"audit_report.json"))))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=PROJECT / "output/convergence_summary")
    args = parser.parse_args()
    summarize(args.output, args.source)
