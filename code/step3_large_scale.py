"""Run the paired medium-scale unguided-BRKGA versus GCN-BRKGA experiment.

The default design uses 30 independent Euclidean graphs at each of
N = 30, 40, and 50.  Both methods receive the same graph and the same BRKGA
random seed.  No MILP is solved.  Raw rows and solution details are written
after every paired run, so an interrupted experiment can be resumed safely by
running the same command again.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from step3_main_ai import (
    BRKGAConfig,
    DEFAULT_MODEL,
    DISTANCE_SCALE,
    GNNPredictor,
    GraphGenerator,
    MinPMSTBRKGA,
)


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RUN_DIR = SCRIPT_DIR.parent / "experiment_results" / "large_paired_30_40_50"
DEFAULT_SIZES = (30, 40, 50)
RAW_FIELDS = (
    "N",
    "Rep",
    "Graph_Seed",
    "BRKGA_Seed",
    "Pure_Obj",
    "GCN_Obj",
    "Improvement_Percent",
    "Pure_Time",
    "GCN_Time",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=30, help="independent graph instances per size")
    parser.add_argument("--sizes", type=int, nargs="+", default=list(DEFAULT_SIZES))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--master-seed", type=int, default=20260901)
    parser.add_argument("--population-size", type=int, default=100)
    parser.add_argument("--generations", type=int, default=80)
    parser.add_argument("--elite-fraction", type=float, default=0.30)
    parser.add_argument("--mutant-probability", type=float, default=0.20)
    parser.add_argument("--elite-inheritance", type=float, default=0.70)
    parser.add_argument("--prior-noise-ratio", type=float, default=0.30)
    parser.add_argument("--decoder-bias", type=float, default=2.0)
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="rebuild summaries and plots from an existing large_raw.csv",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.reps <= 0:
        raise ValueError("--reps must be positive.")
    if any(size <= 0 or size % 2 for size in args.sizes):
        raise ValueError("Every graph size must be a positive even integer.")
    for name in ("elite_fraction", "mutant_probability", "elite_inheritance", "prior_noise_ratio"):
        value = float(getattr(args, name))
        if not 0.0 < value < 1.0:
            raise ValueError(f"--{name.replace('_', '-')} must lie in (0, 1).")


def append_row(path: Path, row: dict[str, object]) -> None:
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()


def save_solution_details(
    path: Path,
    *,
    n_nodes: int,
    replicate: int,
    graph_seed: int,
    brkga_seed: int,
    positions: dict[int, tuple[float, float]],
    pure: MinPMSTBRKGA,
    gcn: MinPMSTBRKGA,
) -> None:
    payload = {
        "N": n_nodes,
        "Rep": replicate,
        "Graph_Seed": graph_seed,
        "BRKGA_Seed": brkga_seed,
        "positions": {str(node): [float(x), float(y)] for node, (x, y) in positions.items()},
        "Pure": {
            "objective": float(pure.best_fitness),
            "matching_edges": [list(edge) for edge in pure.matching_edges],
            "tree_edges": [list(edge) for edge in pure.tree_edges],
        },
        "GCN": {
            "objective": float(gcn.best_fitness),
            "matching_edges": [list(edge) for edge in gcn.matching_edges],
            "tree_edges": [list(edge) for edge in gcn.tree_edges],
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_summary(frame: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for n_nodes, group in frame.groupby("N", sort=True):
        delta = group["Pure_Obj"] - group["GCN_Obj"]
        improvement = group["Improvement_Percent"]
        rows.append(
            {
                "N": int(n_nodes),
                "Replicates": int(len(group)),
                "Pure_Mean": group["Pure_Obj"].mean(),
                "Pure_SD": group["Pure_Obj"].std(ddof=1),
                "Pure_Median": group["Pure_Obj"].median(),
                "Pure_Min": group["Pure_Obj"].min(),
                "Pure_Max": group["Pure_Obj"].max(),
                "GCN_Mean": group["GCN_Obj"].mean(),
                "GCN_SD": group["GCN_Obj"].std(ddof=1),
                "GCN_Median": group["GCN_Obj"].median(),
                "GCN_Min": group["GCN_Obj"].min(),
                "GCN_Max": group["GCN_Obj"].max(),
                "GCN_Better": int((delta > 0).sum()),
                "Tie": int((delta == 0).sum()),
                "GCN_Worse": int((delta < 0).sum()),
                "Mean_Improvement_Percent": improvement.mean(),
                "Median_Improvement_Percent": improvement.median(),
                "Pure_Time_Mean": group["Pure_Time"].mean(),
                "GCN_Time_Mean": group["GCN_Time"].mean(),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(output_path, index=False)
    return summary


def grouped_boxplot(
    frame: pd.DataFrame,
    *,
    columns: tuple[str, str],
    ylabel: str,
    output_stem: Path,
    log_scale: bool = False,
) -> None:
    sizes = sorted(int(value) for value in frame["N"].unique())
    colors = ("#4C78A8", "#E45756")
    labels = ("Unguided BRKGA", "GCN-BRKGA")
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    width = 0.28
    centers = np.arange(len(sizes), dtype=float)
    for method_index, (column, color, label) in enumerate(zip(columns, colors, labels)):
        offset = (method_index - 0.5) * width
        data = [frame.loc[frame["N"] == size, column].to_numpy() for size in sizes]
        box = ax.boxplot(
            data,
            positions=centers + offset,
            widths=width * 0.82,
            patch_artist=True,
            manage_ticks=False,
            showfliers=True,
        )
        for patch in box["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.72)
        for median in box["medians"]:
            median.set_color("black")
        ax.plot([], [], color=color, linewidth=8, alpha=0.72, label=label)
    ax.set_xticks(centers, [str(size) for size in sizes])
    ax.set_xlabel("Number of vertices, N")
    ax.set_ylabel(ylabel)
    if log_scale:
        ax.set_yscale("log")
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.7, alpha=0.8)
    ax.legend(frameon=False, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def combined_boxplots(frame: pd.DataFrame, output_stem: Path) -> None:
    """Create boxplots styled consistently with the small-scale figure."""
    sizes = sorted(int(value) for value in frame["N"].unique())
    colors = ("#4C78A8", "#F28E2B")
    labels = ("Unguided BRKGA", "GCN-BRKGA")
    centers = np.arange(len(sizes), dtype=float)
    offsets = (-0.16, 0.16)
    width = 0.26
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
    panels = (
        (("Pure_Obj", "GCN_Obj"), "Total tree weight", False, "(a) Objective-value distribution"),
        (("Pure_Time", "GCN_Time"), "Runtime (seconds; log scale)", True, "(b) Runtime distribution"),
    )
    for ax, (columns, ylabel, log_scale, title) in zip(axes, panels):
        for column, color, label, offset in zip(columns, colors, labels, offsets):
            data = [frame.loc[frame["N"] == size, column].to_numpy() for size in sizes]
            ax.boxplot(
                data,
                positions=centers + offset,
                widths=width,
                patch_artist=True,
                manage_ticks=False,
                showfliers=True,
                medianprops={"color": "white", "linewidth": 1.4},
                boxprops={"facecolor": color, "edgecolor": color, "alpha": 0.78},
                whiskerprops={"color": color},
                capprops={"color": color},
                flierprops={
                    "marker": ".",
                    "markersize": 2.5,
                    "markeredgecolor": color,
                    "alpha": 0.45,
                },
            )
            ax.plot([], [], color=color, linewidth=8, alpha=0.78, label=label)
        ax.set_xticks(centers, [str(size) for size in sizes])
        ax.set_xlabel("Number of vertices, N")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if log_scale:
            ax.set_yscale("log")
        ax.grid(axis="y", linestyle=":", alpha=0.35)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, frameon=False, ncol=2, loc="upper center")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def representative_solution_comparison(
    run_dir: Path,
    *,
    n_nodes: int = 50,
    replicate: int = 20,
) -> None:
    """Draw K_n and one explicitly selected paired solution on a common circle."""
    solution_path = run_dir / "solutions" / f"N{n_nodes}_rep{replicate:02d}.json"
    if not solution_path.exists():
        return
    payload = json.loads(solution_path.read_text(encoding="utf-8"))
    nodes = sorted(int(node) for node in payload["positions"])
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, len(nodes), endpoint=False)
    positions = {
        node: (float(np.cos(angle)), float(np.sin(angle)))
        for node, angle in zip(nodes, angles)
    }

    pure_edges = {tuple(sorted(edge)) for edge in payload["Pure"]["tree_edges"]}
    gcn_edges = {tuple(sorted(edge)) for edge in payload["GCN"]["tree_edges"]}
    common_edges = pure_edges & gcn_edges

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 5.3), sharex=True, sharey=True)

    # The complete input graph is intentionally faint: K_50 contains 1,225
    # edges, and drawing them more strongly would obscure the circular layout.
    for index, u in enumerate(nodes):
        for v in nodes[index + 1 :]:
            axes[0].plot(
                [positions[u][0], positions[v][0]],
                [positions[u][1], positions[v][1]],
                color="#A9A9A9",
                linewidth=0.18,
                alpha=0.12,
                zorder=1,
            )
    axes[0].scatter(
        [positions[node][0] for node in nodes],
        [positions[node][1] for node in nodes],
        s=17,
        facecolors="white",
        edgecolors="#333333",
        linewidths=0.55,
        zorder=3,
    )
    axes[0].set_title(f"(a) Complete graph $K_{{{n_nodes}}}$", fontsize=18)

    for ax, method, method_edges, other_edges in (
        (axes[1], "Pure", pure_edges, gcn_edges),
        (axes[2], "GCN", gcn_edges, pure_edges),
    ):
        matching = {tuple(sorted(edge)) for edge in payload[method]["matching_edges"]}
        shared_matching = common_edges & matching
        shared_completion = common_edges - matching
        unique_edges = method_edges - other_edges
        unique_matching = unique_edges & matching
        unique_completion = unique_edges - matching

        for edge_set, color, width_value, alpha in (
            (shared_completion, "#9DB7D5", 1.15, 0.78),
            (shared_matching, "#E2A6A6", 1.35, 0.82),
            (unique_completion, "#4C78A8", 2.15, 1.00),
            (unique_matching, "#B64E4E", 2.45, 1.00),
        ):
            for u, v in edge_set:
                ax.plot(
                    [positions[u][0], positions[v][0]],
                    [positions[u][1], positions[v][1]],
                    color=color,
                    linewidth=width_value,
                    alpha=alpha,
                    zorder=2,
                )
        xs = [positions[node][0] for node in nodes]
        ys = [positions[node][1] for node in nodes]
        ax.scatter(xs, ys, s=17, facecolors="white", edgecolors="#333333", linewidths=0.55, zorder=3)
        label = "Unguided BRKGA" if method == "Pure" else "GCN-BRKGA"
        panel = "(b)" if method == "Pure" else "(c)"
        ax.set_title(f"{panel} {label}: $z={payload[method]['objective']:.0f}$", fontsize=18)

    for ax in axes:
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-1.12, 1.12)
        ax.set_ylim(-1.12, 1.12)
        ax.axis("off")

    legend_handles = (
        Line2D([0], [0], color="#E2A6A6", linewidth=2.0, label="Shared tree edge (matching here)"),
        Line2D([0], [0], color="#9DB7D5", linewidth=2.0, label="Shared tree edge (completion here)"),
        Line2D([0], [0], color="#B64E4E", linewidth=2.6, label="Method-specific matching edge"),
        Line2D([0], [0], color="#4C78A8", linewidth=2.4, label="Method-specific completion edge"),
    )
    fig.legend(
        handles=legend_handles,
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        fontsize=14,
    )
    fig.tight_layout(rect=(0.0, 0.15, 1.0, 1.0), w_pad=1.05)
    output_stem = run_dir / f"paired_solution_N{n_nodes}_rep{replicate:02d}"
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def rebuild_outputs(raw_path: Path, run_dir: Path) -> None:
    if not raw_path.exists():
        return
    frame = pd.read_csv(raw_path).sort_values(["N", "Rep"]).reset_index(drop=True)
    summary = build_summary(frame, run_dir / "large_summary.csv")
    grouped_boxplot(
        frame,
        columns=("Pure_Obj", "GCN_Obj"),
        ylabel="Total tree weight",
        output_stem=run_dir / "large_objective_boxplot",
    )
    grouped_boxplot(
        frame,
        columns=("Pure_Time", "GCN_Time"),
        ylabel="Runtime (seconds; log scale)",
        output_stem=run_dir / "large_runtime_boxplot",
        log_scale=True,
    )
    combined_boxplots(frame, run_dir / "large_paired_boxplots")
    representative_solution_comparison(run_dir)
    print("\nCurrent summary:")
    print(summary.to_string(index=False))


def main() -> None:
    args = parse_args()
    validate_args(args)
    run_dir = args.run_dir.expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    solution_dir = run_dir / "solutions"
    solution_dir.mkdir(exist_ok=True)
    raw_path = run_dir / "large_raw.csv"
    config_path = run_dir / "run_config.json"

    if args.summarize_only:
        if not raw_path.exists():
            raise FileNotFoundError(f"No raw result file found: {raw_path}")
        rebuild_outputs(raw_path, run_dir)
        return

    predictor = GNNPredictor(args.model)
    brkga_config = BRKGAConfig(
        population_size=args.population_size,
        generations=args.generations,
        elite_fraction=args.elite_fraction,
        mutant_probability=args.mutant_probability,
        elite_inheritance_probability=args.elite_inheritance,
        prior_noise_ratio=args.prior_noise_ratio,
        decoder_bias=args.decoder_bias,
    )
    run_config = {
        "experiment": "paired medium-scale unguided-BRKGA versus GCN-BRKGA",
        "sizes": list(args.sizes),
        "replicates_per_size": args.reps,
        "master_seed": args.master_seed,
        "distance_scale": DISTANCE_SCALE,
        "model_path": str(predictor.checkpoint_path),
        "model_sha256": predictor.checkpoint_sha256,
        "milp": "not run",
        "paired_design": "same graph and same BRKGA seed for both methods",
        "brkga": brkga_config.__dict__,
    }
    if config_path.exists():
        existing_config = json.loads(config_path.read_text(encoding="utf-8"))
        if existing_config != run_config:
            raise RuntimeError(
                f"The existing run directory has a different configuration: {run_dir}\n"
                "Use a new --run-dir or restore the original arguments."
            )
    else:
        config_path.write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    completed: set[tuple[int, int]] = set()
    if raw_path.exists():
        existing = pd.read_csv(raw_path)
        completed = {(int(row.N), int(row.Rep)) for row in existing.itertuples()}
        print(f"Resume enabled: {len(completed)} completed paired runs found.")

    total = len(args.sizes) * args.reps
    interrupted = False
    print(
        f"Starting paired experiment: sizes={list(args.sizes)}, "
        f"replicates={args.reps}, total paired runs={total}.",
        flush=True,
    )
    try:
        for n_nodes in args.sizes:
            for replicate in range(1, args.reps + 1):
                if (n_nodes, replicate) in completed:
                    continue
                print(
                    f"Running N={n_nodes}, rep={replicate:02d} "
                    f"({len(completed) + 1}/{total}) ...",
                    flush=True,
                )
                graph_seed = args.master_seed + n_nodes * 100_000 + replicate
                brkga_seed = args.master_seed + n_nodes * 200_000 + replicate
                graph, positions = GraphGenerator.generate_graph(n_nodes, graph_seed)

                pure = MinPMSTBRKGA(graph, config=brkga_config, seed=brkga_seed, predictor=None)
                start = time.perf_counter()
                pure.evolve()
                pure_time = time.perf_counter() - start

                gcn = MinPMSTBRKGA(graph, config=brkga_config, seed=brkga_seed, predictor=predictor)
                start = time.perf_counter()
                gcn.evolve()
                gcn_time = time.perf_counter() - start

                improvement = (pure.best_fitness - gcn.best_fitness) / pure.best_fitness * 100.0
                row = {
                    "N": n_nodes,
                    "Rep": replicate,
                    "Graph_Seed": graph_seed,
                    "BRKGA_Seed": brkga_seed,
                    "Pure_Obj": pure.best_fitness,
                    "GCN_Obj": gcn.best_fitness,
                    "Improvement_Percent": improvement,
                    "Pure_Time": pure_time,
                    "GCN_Time": gcn_time,
                }
                save_solution_details(
                    solution_dir / f"N{n_nodes}_rep{replicate:02d}.json",
                    n_nodes=n_nodes,
                    replicate=replicate,
                    graph_seed=graph_seed,
                    brkga_seed=brkga_seed,
                    positions=positions,
                    pure=pure,
                    gcn=gcn,
                )
                append_row(raw_path, row)
                completed.add((n_nodes, replicate))
                print(
                    f"[{len(completed):3d}/{total}] N={n_nodes}, rep={replicate:02d}: "
                    f"Pure={pure.best_fitness:.0f}, GCN={gcn.best_fitness:.0f}, "
                    f"improvement={improvement:+.4f}%",
                    flush=True,
                )
    except KeyboardInterrupt:
        interrupted = True
        print("Interrupted by user. Completed rows are preserved; rerun the same command to resume.")
    finally:
        rebuild_outputs(raw_path, run_dir)

    if not interrupted:
        print(f"\nExperiment complete. Results: {run_dir}")


if __name__ == "__main__":
    main()
