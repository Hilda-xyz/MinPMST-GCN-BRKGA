"""Generate exact small-instance labels for DW-GCN training.

Each label is the edge-incidence vector of an *optimal connected* MinPMST.
Connectivity is enforced with lazy subtour-elimination constraints. The output
contains both the samples and enough metadata to reproduce the generation run.
"""

from __future__ import annotations

import argparse
import math
import pickle
import random
from pathlib import Path

import gurobipy as gp
import networkx as nx
import numpy as np
from gurobipy import GRB


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = SCRIPT_DIR.parent / "artifacts" / "minpmst_dataset.pkl"
SCALES = (10, 12, 14, 16, 18, 20)
DISTANCE_SCALE = 10
DISTANCE_NORMALIZER = 1500.0


def generate_graph(n_nodes: int, seed: int) -> nx.Graph:
    """Generate one integer-weight Euclidean complete graph reproducibly."""
    if n_nodes % 2:
        raise ValueError("MinPMST instances must have an even number of vertices.")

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
        distance = math.hypot(x_u - x_v, y_u - y_v)
        graph[u][v]["weight"] = int(distance * DISTANCE_SCALE)
    return graph


def solve_minpmst_exact(
    graph: nx.Graph,
    *,
    time_limit: float,
    solver_seed: int,
) -> tuple[dict[tuple[int, int], float] | None, dict[str, float | int | str]]:
    """Solve MinPMST exactly and return certified optimal tree-edge labels."""
    model = gp.Model("MinPMST_training_label")
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = time_limit
    model.Params.LazyConstraints = 1
    model.Params.MIPGap = 0.0
    model.Params.Seed = solver_seed

    edges = [tuple(sorted((u, v))) for u, v in graph.edges()]
    x = {
        edge: model.addVar(
            vtype=GRB.BINARY,
            obj=graph.edges[edge]["weight"],
            name=f"x_{edge[0]}_{edge[1]}",
        )
        for edge in edges
    }
    y = {
        edge: model.addVar(vtype=GRB.BINARY, name=f"y_{edge[0]}_{edge[1]}")
        for edge in edges
    }

    model.ModelSense = GRB.MINIMIZE
    model.addConstr(gp.quicksum(x.values()) == graph.number_of_nodes() - 1, name="tree_size")
    for node in graph.nodes():
        incident = [y[tuple(sorted((node, nbr)))] for nbr in graph.neighbors(node)]
        model.addConstr(gp.quicksum(incident) == 1, name=f"matching_degree_{node}")
    for edge in edges:
        model.addConstr(y[edge] <= x[edge], name=f"matching_in_tree_{edge[0]}_{edge[1]}")

    def connectivity_callback(cb_model: gp.Model, where: int) -> None:
        if where != GRB.Callback.MIPSOL:
            return
        x_values = cb_model.cbGetSolution(x)
        selected = [edge for edge, value in x_values.items() if value > 0.5]
        candidate = nx.Graph()
        candidate.add_nodes_from(graph.nodes())
        candidate.add_edges_from(selected)
        if nx.is_connected(candidate):
            return
        for component in nx.connected_components(candidate):
            if len(component) == graph.number_of_nodes():
                continue
            internal = [edge for edge in edges if edge[0] in component and edge[1] in component]
            cb_model.cbLazy(gp.quicksum(x[edge] for edge in internal) <= len(component) - 1)

    model.optimize(connectivity_callback)
    metadata: dict[str, float | int | str] = {
        "status": int(model.Status),
        "status_name": "OPTIMAL" if model.Status == GRB.OPTIMAL else str(model.Status),
        "runtime_seconds": float(model.Runtime),
        "solution_count": int(model.SolCount),
    }
    if model.SolCount:
        metadata["objective"] = float(model.ObjVal)
        metadata["mip_gap"] = float(model.MIPGap)

    # Time-limited incumbents are deliberately rejected as training targets.
    if model.Status != GRB.OPTIMAL:
        return None, metadata

    labels = {edge: 1.0 if x[edge].X > 0.5 else 0.0 for edge in edges}
    selected_graph = nx.Graph()
    selected_graph.add_nodes_from(graph.nodes())
    selected_graph.add_edges_from(edge for edge, value in labels.items() if value > 0.5)
    if not nx.is_tree(selected_graph):
        raise RuntimeError("Internal error: an accepted label is not a spanning tree.")
    return labels, metadata


def encode_sample(
    graph: nx.Graph,
    labels: dict[tuple[int, int], float],
    *,
    graph_seed: int,
    solver_metadata: dict[str, float | int | str],
) -> dict[str, object]:
    edge_index: list[list[int]] = []
    edge_attr: list[list[float]] = []
    y_label: list[float] = []
    n_nodes = graph.number_of_nodes()
    degree = dict(graph.degree())

    for u, v, data in graph.edges(data=True):
        edge = tuple(sorted((u, v)))
        features = [
            data["weight"] / DISTANCE_NORMALIZER,
            degree[u] / float(n_nodes),
            degree[v] / float(n_nodes),
        ]
        for source, target in ((u, v), (v, u)):
            edge_index.append([source, target])
            edge_attr.append(features)
            y_label.append(labels[edge])

    return {
        "edge_index": np.asarray(edge_index, dtype=np.int64).T,
        "edge_attr": np.asarray(edge_attr, dtype=np.float32),
        "y": np.asarray(y_label, dtype=np.float32),
        "N": n_nodes,
        "graph_seed": graph_seed,
        "solver": solver_metadata,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=1000, help="number of certified samples")
    parser.add_argument("--seed", type=int, default=20260831, help="master random seed")
    parser.add_argument("--time-limit", type=float, default=120.0, help="Gurobi limit per attempt (s)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="output pickle path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.target <= 0:
        raise ValueError("--target must be positive.")

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    master_rng = random.Random(args.seed)
    samples: list[dict[str, object]] = []
    attempts = 0

    print(f"Generating {args.target} certified optimal MinPMST labels...")
    while len(samples) < args.target:
        attempts += 1
        n_nodes = master_rng.choice(SCALES)
        graph_seed = master_rng.randrange(0, 2**31 - 1)
        graph = generate_graph(n_nodes, graph_seed)
        labels, solver_metadata = solve_minpmst_exact(
            graph,
            time_limit=args.time_limit,
            solver_seed=args.seed + attempts,
        )
        if labels is None:
            print(
                f"Skipped attempt {attempts}: N={n_nodes}, seed={graph_seed}, "
                f"status={solver_metadata['status_name']}"
            )
            continue
        samples.append(
            encode_sample(
                graph,
                labels,
                graph_seed=graph_seed,
                solver_metadata=solver_metadata,
            )
        )
        if len(samples) % 25 == 0 or len(samples) == args.target:
            print(f"Certified samples: {len(samples)}/{args.target} (attempts: {attempts})")

    payload = {
        "metadata": {
            "master_seed": args.seed,
            "target_samples": args.target,
            "attempts": attempts,
            "scales": list(SCALES),
            "coordinate_domain": [0.0, 100.0],
            "distance_scale": DISTANCE_SCALE,
            "distance_normalizer": DISTANCE_NORMALIZER,
            "label_definition": "optimal MinPMST tree-edge incidence",
            "connectivity_enforcement": "lazy subtour-elimination constraints",
        },
        "samples": samples,
    }
    with output.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Dataset saved to: {output}")


if __name__ == "__main__":
    main()
