"""Create a reproducible DW-GCN edge-score visualization.

Unlike the previous script, this program never substitutes a distance heuristic
when the trained checkpoint is missing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from step3_main_ai import GNNPredictor, GraphGenerator, MinPMSTExact


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = SCRIPT_DIR.parent / "artifacts" / "gnn_model.pth"
DEFAULT_OUTPUT = SCRIPT_DIR.parent / "images" / "GNN_Heatmap_N14.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=14)
    parser.add_argument("--seed", type=int, default=20260831)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--milp-time-limit", type=float, default=120.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.nodes <= 0 or args.nodes % 2:
        raise ValueError("--nodes must be a positive even integer.")

    predictor = GNNPredictor(args.model)
    graph, _geometric_positions = GraphGenerator.generate_graph(args.nodes, args.seed)
    positions = {
        node: tuple(value)
        for node, value in nx.circular_layout(graph, scale=1.0).items()
    }
    exact = MinPMSTExact(graph)
    exact.solve(time_limit=args.milp_time_limit, solver_seed=args.seed)
    scores = predictor.predict(graph)
    edge_scores = {tuple(sorted(edge)): float(score) for edge, score in zip(graph.edges(), scores)}

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.5))

    axes[0].set_title(f"Complete graph $K_{{{args.nodes}}}$", fontsize=18)
    nx.draw_networkx_edges(graph, positions, ax=axes[0], alpha=0.55, edge_color="#A9A9A9", width=0.55)
    nx.draw_networkx_nodes(
        graph, positions, ax=axes[0], node_color="white", edgecolors="#333333",
        linewidths=1.0, node_size=310
    )
    nx.draw_networkx_labels(graph, positions, ax=axes[0], font_size=14)

    axes[1].set_title("DW-GCN edge scores", fontsize=18)
    score_values = np.asarray(list(edge_scores.values()), dtype=float)
    score_min = float(score_values.min())
    score_range = max(float(score_values.max() - score_min), 1e-12)
    for edge, score in edge_scores.items():
        u, v = edge
        normalized = (score - score_min) / score_range
        axes[1].plot(
            [positions[u][0], positions[v][0]],
            [positions[u][1], positions[v][1]],
            color=cm.Oranges(0.12 + 0.78 * normalized),
            linewidth=0.30 + 3.2 * normalized,
            alpha=0.12 + 0.82 * normalized,
        )
    nx.draw_networkx_nodes(
        graph, positions, ax=axes[1], node_color="white", edgecolors="#333333",
        linewidths=1.0, node_size=310
    )
    nx.draw_networkx_labels(graph, positions, ax=axes[1], font_size=14)

    axes[2].set_title(f"Exact PMST ($z={exact.objective:.0f}$)", fontsize=18)
    matching_set = {tuple(sorted(edge)) for edge in exact.matching_edges}
    nonmatching = [edge for edge in exact.tree_edges if tuple(sorted(edge)) not in matching_set]
    nx.draw_networkx_edges(
        graph, positions, ax=axes[2], edgelist=nonmatching, edge_color="#4C78A8", width=2.2
    )
    nx.draw_networkx_edges(
        graph, positions, ax=axes[2], edgelist=exact.matching_edges, edge_color="#B64E4E", width=3.0
    )
    nx.draw_networkx_nodes(
        graph,
        positions,
        ax=axes[2],
        node_color="white",
        edgecolors="#333333",
        linewidths=1.0,
        node_size=310,
    )
    nx.draw_networkx_labels(graph, positions, ax=axes[2], font_size=14)

    for axis in axes:
        axis.axis("off")
        axis.set_aspect("equal")
        axis.margins(0.12)
    fig.text(
        0.5, 0.015,
        "Darker orange edges indicate larger DW-GCN scores; red and blue denote matching and completion edges.",
        ha="center", fontsize=15,
    )
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0), w_pad=1.2)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Visualization saved to: {output}")


if __name__ == "__main__":
    main()
