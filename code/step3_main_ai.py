"""Run reproducible MinPMST experiments.

The default command runs only the small-scale experiment. It stores every raw
replicate, supports safe resume, creates descriptive summaries and boxplots,
and draws one readable representative K10 instance. Large-scale experiments
are intentionally outside this runner's default workflow.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

try:
    import gurobipy as gp
    from gurobipy import GRB
except ImportError:  # pragma: no cover - environment-specific
    gp = None
    GRB = None

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import GCNConv
except ImportError as exc:  # pragma: no cover - environment-specific
    raise RuntimeError("PyTorch and PyTorch Geometric are required for GCN-BRKGA.") from exc


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = SCRIPT_DIR.parent / "artifacts" / "gnn_model.pth"
DEFAULT_RUN_DIR = SCRIPT_DIR.parent / "experiment_results" / "small_300"
DEFAULT_SIZES = (10, 12, 14, 16, 18, 20)
DISTANCE_SCALE = 10
DISTANCE_NORMALIZER = 1500.0


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class GraphGenerator:
    @staticmethod
    def generate_graph(n_nodes: int, seed: int) -> tuple[nx.Graph, dict[int, tuple[float, float]]]:
        if n_nodes % 2:
            raise ValueError("All MinPMST benchmark sizes must be even.")
        rng = random.Random(seed)
        graph = nx.complete_graph(n_nodes)
        positions = {
            node: (rng.uniform(0.0, 100.0), rng.uniform(0.0, 100.0))
            for node in graph.nodes()
        }
        nx.set_node_attributes(graph, positions, "pos")
        for u, v in graph.edges():
            x_u, y_u = positions[u]
            x_v, y_v = positions[v]
            graph[u][v]["weight"] = int(math.hypot(x_u - x_v, y_u - y_v) * DISTANCE_SCALE)
        return graph, positions


class MinPMSTExact:
    def __init__(self, graph: nx.Graph):
        self.graph = graph
        self.objective: float | None = None
        self.runtime = 0.0
        self.mip_gap: float | None = None
        self.status = "NOT_RUN"
        self.tree_edges: list[tuple[int, int]] = []
        self.matching_edges: list[tuple[int, int]] = []

    def solve(self, *, time_limit: float, solver_seed: int) -> None:
        if gp is None or GRB is None:
            raise RuntimeError("Gurobi is required only when the exact MILP benchmark is requested.")
        model = gp.Model("MinPMST_small_benchmark")
        model.Params.OutputFlag = 0
        model.Params.TimeLimit = time_limit
        model.Params.LazyConstraints = 1
        model.Params.MIPGap = 0.0
        model.Params.Seed = solver_seed

        edges = [tuple(sorted((u, v))) for u, v in self.graph.edges()]
        x = {
            edge: model.addVar(
                vtype=GRB.BINARY,
                obj=self.graph.edges[edge]["weight"],
                name=f"x_{edge[0]}_{edge[1]}",
            )
            for edge in edges
        }
        y = {
            edge: model.addVar(vtype=GRB.BINARY, name=f"y_{edge[0]}_{edge[1]}")
            for edge in edges
        }
        model.ModelSense = GRB.MINIMIZE
        model.addConstr(gp.quicksum(x.values()) == self.graph.number_of_nodes() - 1)
        for node in self.graph.nodes():
            model.addConstr(
                gp.quicksum(y[tuple(sorted((node, nbr)))] for nbr in self.graph.neighbors(node)) == 1
            )
        for edge in edges:
            model.addConstr(y[edge] <= x[edge])

        def connectivity_callback(cb_model: gp.Model, where: int) -> None:
            if where != GRB.Callback.MIPSOL:
                return
            values = cb_model.cbGetSolution(x)
            selected = [edge for edge, value in values.items() if value > 0.5]
            candidate = nx.Graph()
            candidate.add_nodes_from(self.graph.nodes())
            candidate.add_edges_from(selected)
            if nx.is_connected(candidate):
                return
            for component in nx.connected_components(candidate):
                if len(component) == self.graph.number_of_nodes():
                    continue
                internal = [edge for edge in edges if edge[0] in component and edge[1] in component]
                cb_model.cbLazy(gp.quicksum(x[edge] for edge in internal) <= len(component) - 1)

        model.optimize(connectivity_callback)
        self.runtime = float(model.Runtime)
        status_names = {
            GRB.OPTIMAL: "OPTIMAL",
            GRB.TIME_LIMIT: "TIME_LIMIT",
            GRB.INFEASIBLE: "INFEASIBLE",
        }
        self.status = status_names.get(model.Status, f"STATUS_{model.Status}")
        if model.SolCount:
            self.objective = float(model.ObjVal)
            self.mip_gap = float(model.MIPGap)
            self.tree_edges = [edge for edge, variable in x.items() if variable.X > 0.5]
            self.matching_edges = [edge for edge, variable in y.items() if variable.X > 0.5]
        if model.Status != GRB.OPTIMAL:
            raise RuntimeError(
                f"Exact benchmark was not certified optimal (status={self.status}, "
                f"gap={self.mip_gap}). Increase --milp-time-limit before accepting this replicate."
            )


class EdgeScoreGNN(torch.nn.Module):
    def __init__(self, in_channels: int = 1, hidden_channels: int = 64):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_channels * 2 + 3, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        edge_weight = 1.0 - edge_attr[:, 0]
        x = F.relu(self.conv1(x, edge_index, edge_weight))
        x = self.conv2(x, edge_index, edge_weight)
        row, col = edge_index
        return self.edge_mlp(torch.cat([x[row], x[col], edge_attr], dim=1)).view(-1)


class GNNPredictor:
    def __init__(self, checkpoint_path: Path):
        checkpoint_path = checkpoint_path.expanduser().resolve()
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"GCN checkpoint not found: {checkpoint_path}\n"
                "Run step1_gen_data.py and step2_train_gnn.py first."
            )
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
            raise RuntimeError("The checkpoint uses the old unverified format. Rerun step2_train_gnn.py.")
        config = checkpoint.get("model_config", {})
        self.model = EdgeScoreGNN(
            in_channels=int(config.get("in_channels", 1)),
            hidden_channels=int(config.get("hidden_channels", 64)),
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.checkpoint_path = checkpoint_path
        self.checkpoint_sha256 = file_sha256(checkpoint_path)

    def predict(self, graph: nx.Graph) -> np.ndarray:
        edge_index: list[list[int]] = []
        edge_attr: list[list[float]] = []
        degree = dict(graph.degree())
        n_nodes = graph.number_of_nodes()
        for u, v, data in graph.edges(data=True):
            features = [
                data["weight"] / DISTANCE_NORMALIZER,
                degree[u] / float(n_nodes),
                degree[v] / float(n_nodes),
            ]
            edge_index.extend(([u, v], [v, u]))
            edge_attr.extend((features, features))

        x = torch.ones((n_nodes, 1), dtype=torch.float32)
        edge_index_tensor = torch.tensor(edge_index, dtype=torch.long).T.contiguous()
        edge_attr_tensor = torch.tensor(edge_attr, dtype=torch.float32)
        with torch.no_grad():
            directed_scores = self.model(x, edge_index_tensor, edge_attr_tensor).cpu().numpy()
        # One BRKGA gene represents one undirected edge; average its two directions.
        return directed_scores.reshape(-1, 2).mean(axis=1)


@dataclass(frozen=True)
class BRKGAConfig:
    population_size: int = 100
    generations: int = 80
    elite_fraction: float = 0.30
    mutant_probability: float = 0.20
    elite_inheritance_probability: float = 0.70
    prior_noise_ratio: float = 0.30
    decoder_bias: float = 2.0


class MinPMSTBRKGA:
    def __init__(
        self,
        graph: nx.Graph,
        *,
        config: BRKGAConfig,
        seed: int,
        predictor: GNNPredictor | None,
    ):
        self.graph = graph
        self.config = config
        self.predictor = predictor
        self.py_rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.edges = list(graph.edges(data=True))
        self.best_fitness = float("inf")
        self.tree_edges: list[tuple[int, int]] = []
        self.matching_edges: list[tuple[int, int]] = []

    def decode(self, chromosome: np.ndarray) -> tuple[float, list[tuple[int, int]], list[tuple[int, int]]]:
        matching_graph = nx.Graph()
        for index, priority in enumerate(chromosome):
            u, v, data = self.edges[index]
            biased_weight = data["weight"] * (1.0 + self.config.decoder_bias * (1.0 - priority))
            matching_graph.add_edge(u, v, weight=-biased_weight)

        matching = nx.max_weight_matching(matching_graph, maxcardinality=True)
        if len(matching) * 2 != self.graph.number_of_nodes():
            return float("inf"), [], []
        matching_edges = sorted(tuple(sorted(edge)) for edge in matching)
        supervertex = {node: index for index, pair in enumerate(matching_edges) for node in pair}

        contraction = nx.Graph()
        contraction.add_nodes_from(range(len(matching_edges)))
        for u, v, data in self.edges:
            super_u, super_v = supervertex[u], supervertex[v]
            if super_u == super_v:
                continue
            weight = data["weight"]
            if not contraction.has_edge(super_u, super_v) or weight < contraction[super_u][super_v]["weight"]:
                contraction.add_edge(super_u, super_v, weight=weight, original_edge=(u, v))

        if contraction.number_of_nodes() > 1 and not nx.is_connected(contraction):
            return float("inf"), [], []
        tree_edges = list(matching_edges)
        if contraction.number_of_nodes() > 1:
            tree_edges.extend(
                tuple(sorted(data["original_edge"]))
                for _, _, data in nx.minimum_spanning_edges(contraction, data=True)
            )
        objective = float(sum(self.graph[u][v]["weight"] for u, v in tree_edges))
        return objective, tree_edges, matching_edges

    def evolve(self) -> None:
        if self.predictor is None:
            population = [self.np_rng.random(len(self.edges)) for _ in range(self.config.population_size)]
        else:
            prior = self.predictor.predict(self.graph)
            beta = self.config.prior_noise_ratio
            population = [
                (1.0 - beta) * prior + beta * self.np_rng.random(len(self.edges))
                for _ in range(self.config.population_size)
            ]

        elite_count = max(1, int(self.config.population_size * self.config.elite_fraction))
        for generation in range(self.config.generations):
            evaluated = []
            for chromosome in population:
                objective, tree, matching = self.decode(chromosome)
                evaluated.append((objective, chromosome, tree, matching))
            evaluated.sort(key=lambda item: item[0])
            if evaluated[0][0] < self.best_fitness:
                self.best_fitness = evaluated[0][0]
                self.tree_edges = evaluated[0][2]
                self.matching_edges = evaluated[0][3]

            # Do not construct an unused population after the last evaluated generation.
            if generation == self.config.generations - 1:
                break

            population = [item[1] for item in evaluated[:elite_count]]
            while len(population) < self.config.population_size:
                if self.py_rng.random() < self.config.mutant_probability:
                    population.append(self.np_rng.random(len(self.edges)))
                    continue
                elite_parent = evaluated[self.py_rng.randrange(elite_count)][1]
                other_parent = evaluated[self.py_rng.randrange(len(evaluated))][1]
                inherit_elite = (
                    self.np_rng.random(len(self.edges)) < self.config.elite_inheritance_probability
                )
                population.append(np.where(inherit_elite, elite_parent, other_parent))


RAW_FIELDS = [
    "N",
    "Rep",
    "Graph_Seed",
    "Pure_Seed",
    "GCN_Seed",
    "MILP_Status",
    "MILP_MIPGap",
    "MILP_Obj",
    "Pure_Obj",
    "GCN_Obj",
    "Pure_Gap_Percent",
    "GCN_Gap_Percent",
    "MILP_Time",
    "Pure_Time",
    "GCN_Time",
]


def append_row(path: Path, row: dict[str, object]) -> None:
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()


def prepare_analysis_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize solver tolerances before computing benchmark statistics."""
    analysis = frame.copy()
    if not analysis["MILP_Status"].eq("OPTIMAL").all():
        counts = analysis["MILP_Status"].value_counts().to_dict()
        raise RuntimeError(f"All exact references must have OPTIMAL status; found {counts}.")

    # Every implemented edge weight is integral, so every exact objective is
    # integral. Gurobi may nevertheless report residuals of order 1e-4.
    rounded_exact = analysis["MILP_Obj"].astype(float).round()
    residual = (analysis["MILP_Obj"].astype(float) - rounded_exact).abs().max()
    if residual > 1e-3:
        raise RuntimeError(f"Unexpected nonintegral exact objective residual: {residual}.")
    analysis["MILP_Obj"] = rounded_exact
    analysis["Pure_Gap_Percent"] = (
        (analysis["Pure_Obj"].astype(float) - rounded_exact) / rounded_exact * 100.0
    )
    analysis["GCN_Gap_Percent"] = (
        (analysis["GCN_Obj"].astype(float) - rounded_exact) / rounded_exact * 100.0
    )
    return analysis


def descriptive_summary(frame: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    records: list[dict[str, float | int | str]] = []
    method_columns: dict[str, tuple[tuple[str, str], ...]] = {
        "MILP": (("objective", "MILP_Obj"), ("runtime_seconds", "MILP_Time")),
        "Unguided BRKGA": (
            ("objective", "Pure_Obj"),
            ("runtime_seconds", "Pure_Time"),
            ("optimality_gap_percent", "Pure_Gap_Percent"),
        ),
        "GCN-BRKGA": (
            ("objective", "GCN_Obj"),
            ("runtime_seconds", "GCN_Time"),
            ("optimality_gap_percent", "GCN_Gap_Percent"),
        ),
    }
    for n_nodes in sorted(frame["N"].unique()):
        subset = frame[frame["N"] == n_nodes]
        for method, metrics in method_columns.items():
            for metric, column in metrics:
                values = subset[column].astype(float)
                records.append(
                    {
                        "N": int(n_nodes),
                        "method": method,
                        "metric": metric,
                        "runs": int(values.count()),
                        "mean": values.mean(),
                        "std": values.std(ddof=1),
                        "min": values.min(),
                        "q1": values.quantile(0.25),
                        "median": values.median(),
                        "q3": values.quantile(0.75),
                        "max": values.max(),
                    }
                )
            if method != "MILP":
                objective_column = "Pure_Obj" if method == "Unguided BRKGA" else "GCN_Obj"
                recovered = np.isclose(
                    subset[objective_column].astype(float),
                    subset["MILP_Obj"].astype(float),
                    rtol=0.0,
                    atol=1e-9,
                ).astype(float) * 100.0
                records.append(
                    {
                        "N": int(n_nodes),
                        "method": method,
                        "metric": "exact_recovery_indicator_percent",
                        "runs": int(recovered.size),
                        "mean": recovered.mean(),
                        "std": recovered.std(ddof=1),
                        "min": recovered.min(),
                        "q1": np.quantile(recovered, 0.25),
                        "median": np.median(recovered),
                        "q3": np.quantile(recovered, 0.75),
                        "max": recovered.max(),
                    }
                )
    summary = pd.DataFrame(records)
    summary.to_csv(output_path, index=False)
    return summary


def paired_summary(frame: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Store the exact-recovery and direct paired comparisons cited in the paper."""
    records: list[dict[str, float | int | str]] = []
    groups: list[tuple[str, pd.DataFrame]] = [
        (str(int(n_nodes)), frame[frame["N"] == n_nodes])
        for n_nodes in sorted(frame["N"].unique())
    ]
    groups.append(("overall", frame))
    for scope, subset in groups:
        exact = subset["MILP_Obj"].astype(float)
        pure = subset["Pure_Obj"].astype(float)
        gcn = subset["GCN_Obj"].astype(float)
        pure_time = subset["Pure_Time"].astype(float)
        gcn_time = subset["GCN_Time"].astype(float)
        records.append(
            {
                "N": scope,
                "runs": int(len(subset)),
                "pure_exact_count": int((pure == exact).sum()),
                "gcn_exact_count": int((gcn == exact).sum()),
                "pure_exact_percent": float((pure == exact).mean() * 100.0),
                "gcn_exact_percent": float((gcn == exact).mean() * 100.0),
                "gcn_better_than_pure": int((gcn < pure).sum()),
                "gcn_equal_to_pure": int((gcn == pure).sum()),
                "gcn_worse_than_pure": int((gcn > pure).sum()),
                "pure_mean_gap_percent": float(((pure - exact) / exact * 100.0).mean()),
                "gcn_mean_gap_percent": float(((gcn - exact) / exact * 100.0).mean()),
                "pure_max_gap_percent": float(((pure - exact) / exact * 100.0).max()),
                "gcn_max_gap_percent": float(((gcn - exact) / exact * 100.0).max()),
                "pure_mean_time_seconds": float(pure_time.mean()),
                "gcn_mean_time_seconds": float(gcn_time.mean()),
                "gcn_time_change_percent": float((gcn_time.mean() / pure_time.mean() - 1.0) * 100.0),
            }
        )
    summary = pd.DataFrame(records)
    summary.to_csv(output_path, index=False)
    return summary


def draw_grouped_boxplot(
    ax: plt.Axes,
    frame: pd.DataFrame,
    *,
    columns: tuple[str, str, str],
    ylabel: str,
    log_scale: bool = False,
) -> None:
    sizes = sorted(frame["N"].unique())
    colors = ("#5A5A5A", "#4C78A8", "#F28E2B")
    labels = ("Exact ILP", "Unguided BRKGA", "GCN-BRKGA")
    offsets = (-0.26, 0.0, 0.26)
    for column, color, label, offset in zip(columns, colors, labels, offsets):
        values = [frame.loc[frame["N"] == n_nodes, column].astype(float).to_numpy() for n_nodes in sizes]
        positions = np.arange(len(sizes), dtype=float) + offset
        boxes = ax.boxplot(
            values,
            positions=positions,
            widths=0.22,
            patch_artist=True,
            manage_ticks=False,
            showfliers=True,
            medianprops={"color": "white", "linewidth": 1.4},
            boxprops={"facecolor": color, "edgecolor": color, "alpha": 0.78},
            whiskerprops={"color": color},
            capprops={"color": color},
            flierprops={"marker": ".", "markersize": 2.5, "markeredgecolor": color, "alpha": 0.45},
        )
        boxes["boxes"][0].set_label(label)
    ax.set_xticks(np.arange(len(sizes)))
    ax.set_xticklabels([str(value) for value in sizes])
    ax.set_xlabel("Number of vertices, $N$")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    if log_scale:
        ax.set_yscale("log")


def grouped_boxplot(
    frame: pd.DataFrame,
    *,
    columns: tuple[str, str, str],
    ylabel: str,
    output_stem: Path,
    log_scale: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    draw_grouped_boxplot(
        ax,
        frame,
        columns=columns,
        ylabel=ylabel,
        log_scale=log_scale,
    )
    ax.legend(frameon=False, ncol=3, loc="best")
    fig.tight_layout()
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def combined_benchmark_boxplots(frame: pd.DataFrame, output_stem: Path) -> None:
    """Create the publication figure used in the small-scale section."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
    draw_grouped_boxplot(
        axes[0],
        frame,
        columns=("MILP_Obj", "Pure_Obj", "GCN_Obj"),
        ylabel="Total tree weight",
    )
    axes[0].set_title("(a) Objective-value distribution")
    draw_grouped_boxplot(
        axes[1],
        frame,
        columns=("MILP_Time", "Pure_Time", "GCN_Time"),
        ylabel="Runtime (seconds; log scale)",
        log_scale=True,
    )
    axes[1].set_title("(b) Runtime distribution")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_solution_panel(
    ax: plt.Axes,
    graph: nx.Graph,
    positions: dict[int, tuple[float, float]],
    tree_edges: list[tuple[int, int]],
    matching_edges: list[tuple[int, int]],
    title: str,
    objective: float,
) -> None:
    matching_set = {tuple(sorted(edge)) for edge in matching_edges}
    nonmatching = [edge for edge in tree_edges if tuple(sorted(edge)) not in matching_set]
    nx.draw_networkx_edges(graph, positions, ax=ax, edgelist=nonmatching, edge_color="#4C78A8", width=2.2)
    nx.draw_networkx_edges(graph, positions, ax=ax, edgelist=matching_edges, edge_color="#B64E4E", width=3.0)
    nx.draw_networkx_nodes(
        graph,
        positions,
        ax=ax,
        node_size=390,
        node_color="white",
        edgecolors="#333333",
        linewidths=1.0,
    )
    nx.draw_networkx_labels(graph, positions, ax=ax, font_size=17)
    selected_labels = {tuple(sorted(edge)): str(graph.edges[tuple(sorted(edge))]["weight"]) for edge in tree_edges}
    nx.draw_networkx_edge_labels(
        graph,
        positions,
        ax=ax,
        edge_labels=selected_labels,
        font_size=14,
        rotate=False,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 0.45},
    )
    ax.set_title(f"{title}\n$z={objective:.0f}$", fontsize=18)
    ax.margins(0.13)
    ax.axis("off")


def draw_complete_graph_panel(
    ax: plt.Axes,
    graph: nx.Graph,
    positions: dict[int, tuple[float, float]],
) -> None:
    """Draw the common K10 input without crowding it with all 45 weights."""
    nx.draw_networkx_edges(graph, positions, ax=ax, edge_color="#A9A9A9", width=0.65, alpha=0.62)
    nx.draw_networkx_nodes(
        graph,
        positions,
        ax=ax,
        node_size=390,
        node_color="white",
        edgecolors="#333333",
        linewidths=1.0,
    )
    nx.draw_networkx_labels(graph, positions, ax=ax, font_size=17)
    ax.set_title("Complete graph $K_{10}$", fontsize=18)
    ax.margins(0.13)
    ax.axis("off")


def save_representative_figure(
    run_dir: Path,
    graph: nx.Graph,
    positions: dict[int, tuple[float, float]],
    exact: MinPMSTExact,
    pure: MinPMSTBRKGA,
    gcn: MinPMSTBRKGA,
) -> None:
    circular_positions = {
        node: tuple(value)
        for node, value in nx.circular_layout(graph, scale=1.0).items()
    }
    fig, axes = plt.subplots(1, 4, figsize=(15.8, 5.0))
    draw_complete_graph_panel(axes[0], graph, circular_positions)
    draw_solution_panel(
        axes[1], graph, circular_positions, exact.tree_edges, exact.matching_edges, "Exact ILP", exact.objective or 0.0
    )
    draw_solution_panel(
        axes[2], graph, circular_positions, pure.tree_edges, pure.matching_edges, "Unguided BRKGA", pure.best_fitness
    )
    draw_solution_panel(
        axes[3], graph, circular_positions, gcn.tree_edges, gcn.matching_edges, "GCN-BRKGA", gcn.best_fitness
    )
    fig.text(
        0.5,
        0.01,
        "Red edges: perfect matching; blue edges: MST completion. Edge labels give the selected weights.",
        ha="center",
        fontsize=19,
    )
    fig.tight_layout(rect=(0.0, 0.09, 1.0, 1.0), w_pad=1.0)
    fig.savefig(run_dir / "representative_K10.pdf", bbox_inches="tight")
    fig.savefig(run_dir / "representative_K10.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=300, help="replicates per graph size")
    parser.add_argument("--sizes", type=int, nargs="+", default=list(DEFAULT_SIZES))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--master-seed", type=int, default=20260831)
    parser.add_argument("--milp-time-limit", type=float, default=120.0)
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
        help="rebuild summaries and plots from an existing small_raw.csv without rerunning instances",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.reps <= 0:
        raise ValueError("--reps must be positive.")
    if any(size <= 0 or size % 2 for size in args.sizes):
        raise ValueError("All --sizes values must be positive and even.")
    for name in ("elite_fraction", "mutant_probability", "elite_inheritance", "prior_noise_ratio"):
        value = float(getattr(args, name))
        if not 0.0 < value < 1.0:
            raise ValueError(f"--{name.replace('_', '-')} must lie in (0, 1).")


def main() -> None:
    args = parse_args()
    validate_args(args)
    run_dir = args.run_dir.expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_path = run_dir / "small_raw.csv"
    config_path = run_dir / "run_config.json"

    if args.summarize_only:
        if not raw_path.exists():
            raise FileNotFoundError(f"No raw result file found: {raw_path}")
        frame = prepare_analysis_frame(pd.read_csv(raw_path))
        descriptive_summary(frame, run_dir / "small_summary.csv")
        paired_summary(frame, run_dir / "small_pairwise_summary.csv")
        grouped_boxplot(
            frame,
            columns=("MILP_Obj", "Pure_Obj", "GCN_Obj"),
            ylabel="Total tree weight",
            output_stem=run_dir / "small_objective_boxplot",
        )
        grouped_boxplot(
            frame,
            columns=("MILP_Time", "Pure_Time", "GCN_Time"),
            ylabel="Runtime (seconds; log scale)",
            output_stem=run_dir / "small_runtime_boxplot",
            log_scale=True,
        )
        combined_benchmark_boxplots(frame, run_dir / "small_benchmark_boxplots")
        print(f"Summaries and plots rebuilt from: {raw_path}")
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
        "experiment": "small-scale exact benchmark",
        "sizes": list(args.sizes),
        "replicates_per_size": args.reps,
        "master_seed": args.master_seed,
        "milp_time_limit_seconds": args.milp_time_limit,
        "distance_scale": DISTANCE_SCALE,
        "distance_normalizer": DISTANCE_NORMALIZER,
        "model_path": str(predictor.checkpoint_path),
        "model_sha256": predictor.checkpoint_sha256,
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
        config_path.write_text(json.dumps(run_config, indent=2, ensure_ascii=False), encoding="utf-8")

    completed: set[tuple[int, int]] = set()
    if raw_path.exists():
        existing = pd.read_csv(raw_path)
        completed = {(int(row.N), int(row.Rep)) for row in existing.itertuples()}
        print(f"Resume enabled: {len(completed)} completed replicates found.")

    total = len(args.sizes) * args.reps
    produced_representative = (run_dir / "representative_K10.pdf").exists()
    interrupted = False
    try:
        for n_nodes in args.sizes:
            for replicate in range(1, args.reps + 1):
                if (n_nodes, replicate) in completed:
                    continue
                graph_seed = args.master_seed + n_nodes * 100_000 + replicate
                pure_seed = args.master_seed + n_nodes * 200_000 + replicate * 2
                gcn_seed = pure_seed + 1
                graph, positions = GraphGenerator.generate_graph(n_nodes, graph_seed)

                exact = MinPMSTExact(graph)
                exact.solve(time_limit=args.milp_time_limit, solver_seed=graph_seed)

                pure = MinPMSTBRKGA(graph, config=brkga_config, seed=pure_seed, predictor=None)
                start = time.perf_counter()
                pure.evolve()
                pure_time = time.perf_counter() - start

                gcn = MinPMSTBRKGA(graph, config=brkga_config, seed=gcn_seed, predictor=predictor)
                start = time.perf_counter()
                gcn.evolve()
                gcn_time = time.perf_counter() - start

                exact_objective = float(exact.objective)
                row = {
                    "N": n_nodes,
                    "Rep": replicate,
                    "Graph_Seed": graph_seed,
                    "Pure_Seed": pure_seed,
                    "GCN_Seed": gcn_seed,
                    "MILP_Status": exact.status,
                    "MILP_MIPGap": exact.mip_gap,
                    "MILP_Obj": exact_objective,
                    "Pure_Obj": pure.best_fitness,
                    "GCN_Obj": gcn.best_fitness,
                    "Pure_Gap_Percent": (pure.best_fitness - exact_objective) / exact_objective * 100.0,
                    "GCN_Gap_Percent": (gcn.best_fitness - exact_objective) / exact_objective * 100.0,
                    "MILP_Time": exact.runtime,
                    "Pure_Time": pure_time,
                    "GCN_Time": gcn_time,
                }
                append_row(raw_path, row)
                completed.add((n_nodes, replicate))

                if n_nodes == 10 and replicate == 1 and not produced_representative:
                    save_representative_figure(run_dir, graph, positions, exact, pure, gcn)
                    produced_representative = True

                print(
                    f"[{len(completed):4d}/{total}] N={n_nodes}, rep={replicate}: "
                    f"MILP={exact_objective:.0f}, Pure={pure.best_fitness:.0f}, "
                    f"GCN={gcn.best_fitness:.0f}"
                )
    except KeyboardInterrupt:
        interrupted = True
        print("Interrupted by user. Completed rows are preserved; rerun the same command to resume.")
    finally:
        if raw_path.exists():
            frame = prepare_analysis_frame(pd.read_csv(raw_path))
            descriptive_summary(frame, run_dir / "small_summary.csv")
            paired_summary(frame, run_dir / "small_pairwise_summary.csv")
            grouped_boxplot(
                frame,
                columns=("MILP_Obj", "Pure_Obj", "GCN_Obj"),
                ylabel="Total tree weight",
                output_stem=run_dir / "small_objective_boxplot",
            )
            grouped_boxplot(
                frame,
                columns=("MILP_Time", "Pure_Time", "GCN_Time"),
                ylabel="Runtime (seconds)",
                output_stem=run_dir / "small_runtime_boxplot",
                log_scale=True,
            )
            combined_benchmark_boxplots(frame, run_dir / "small_benchmark_boxplots")
            print(f"Raw results and current plots saved in: {run_dir}")
    if interrupted:
        raise SystemExit(130)


if __name__ == "__main__":
    main()
