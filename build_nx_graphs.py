from __future__ import annotations

import argparse
import csv
import html
import json
import pickle
import re
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import networkx as nx


# ----------------------------
# Parsing helpers
# ----------------------------

TIME_FORMATS = [
    "%Y/%m/%d %H:%M:%S.%f",
    "%Y/%m/%d %H:%M:%S",
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%d %H:%M:%S",
]


def parse_time(value: str) -> datetime:
    s = str(value).strip()
    for fmt in TIME_FORMATS:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    raise ValueError(f"Could not parse StartTime: {value!r}")


def floor_to_window(dt: datetime, window_minutes: int) -> datetime:
    discard = timedelta(
        minutes=dt.minute % window_minutes,
        seconds=dt.second,
        microseconds=dt.microsecond,
    )
    return dt - discard


def to_float(value, default: float = 0.0) -> float:
    if value is None:
        return default
    s = str(value).strip()
    if not s:
        return default
    try:
        return float(s)
    except ValueError:
        return default


def safe_text(s: str) -> str:
    return html.unescape(s)


def slugify_timestamp(dt: datetime) -> str:
    return dt.strftime("%Y%m%d_%H%M%S")


# ----------------------------
# CTU label handling
# ----------------------------

def map_flow_label(label: str) -> int:
    """
    CTU-13 conservative flow mapping:
    1 = malicious evidence
    0 = normal evidence
    -1 = unknown/ignore
    """
    s = str(label or "").strip()
    if "From-Botnet" in s:
        return 1
    if "From-Normal" in s:
        return 0
    return -1


def parse_readme_labels(readme_path: Path) -> Tuple[set, set]:
    """
    Best-effort extraction of infected and normal host IPs from CTU-13 README files.
    Returns:
        infected_hosts, normal_hosts
    """
    infected = set()
    normal = set()

    try:
        raw = readme_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return infected, normal

    text = safe_text(raw)

    # Strip obvious HTML tags if present.
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)

    ip_pat = r"\b(?:\d{1,3}\.){3}\d{1,3}\b"

    infected_contexts = [
        r"Infected hosts?[:\s\-]+(.*?)(?:Normal hosts?|Background|$)",
        r"Botnet hosts?[:\s\-]+(.*?)(?:Normal hosts?|Background|$)",
        r"Botnet IPs?[:\s\-]+(.*?)(?:Normal hosts?|Background|$)",
    ]
    normal_contexts = [
        r"Normal hosts?[:\s\-]+(.*?)(?:Background|$)",
    ]

    for pat in infected_contexts:
        for match in re.finditer(pat, text, flags=re.IGNORECASE):
            infected.update(re.findall(ip_pat, match.group(1)))

    for pat in normal_contexts:
        for match in re.finditer(pat, text, flags=re.IGNORECASE):
            normal.update(re.findall(ip_pat, match.group(1)))

    # Extra targeted fallbacks
    for m in re.finditer(r"\bhost\s+((?:\d{1,3}\.){3}\d{1,3})\b.*?\binfected\b", text, flags=re.IGNORECASE):
        infected.add(m.group(1))
    for m in re.finditer(r"\b((?:\d{1,3}\.){3}\d{1,3})\b.*?\bnormal\b", text, flags=re.IGNORECASE):
        normal.add(m.group(1))

    return infected, normal


def find_readme_for_binetflow(binetflow_path: Path) -> Optional[Path]:
    """
    Search in the binetflow folder and then upward a bit for a README.
    """
    candidate_names = ["README", "README.txt", "README.md", "README.html"]
    search_dirs = [binetflow_path.parent] + list(binetflow_path.parents[:4])

    for d in search_dirs:
        for name in candidate_names:
            p = d / name
            if p.exists():
                return p

    return None


# ----------------------------
# Scenario naming
# ----------------------------

def infer_scenario_name(binetflow_path: Path) -> str:
    for p in [binetflow_path.parent] + list(binetflow_path.parents):
        if p.name.startswith("CTU-Malware-Capture-Botnet-"):
            return p.name
    return binetflow_path.stem


# ----------------------------
# Feature accumulation
# ----------------------------

def init_node_stats() -> dict:
    return {
        "out_flows": 0,
        "in_flows": 0,
        "out_pkts": 0.0,
        "in_pkts": 0.0,
        "out_bytes": 0.0,
        "in_bytes": 0.0,
        "out_srcbytes": 0.0,
        "in_srcbytes": 0.0,
        "out_peers": set(),
        "in_peers": set(),
        "out_dports": set(),
        "in_sports": set(),
        "proto_tcp_out": 0,
        "proto_udp_out": 0,
        "proto_icmp_out": 0,
        "proto_other_out": 0,
        "proto_tcp_in": 0,
        "proto_udp_in": 0,
        "proto_icmp_in": 0,
        "proto_other_in": 0,
        "dur_sum_out": 0.0,
        "dur_sum_in": 0.0,
    }


def init_edge_stats() -> dict:
    return {
        "n_flows": 0,
        "sum_pkts": 0.0,
        "sum_bytes": 0.0,
        "sum_srcbytes": 0.0,
        "dur_sum": 0.0,
        "sports": set(),
        "dports": set(),
        "proto_tcp": 0,
        "proto_udp": 0,
        "proto_icmp": 0,
        "proto_other": 0,
        "labels": [],
    }


def update_proto(stats: dict, proto: str, suffix: str) -> None:
    p = str(proto or "").strip().lower()
    if p == "tcp":
        stats[f"proto_tcp_{suffix}"] += 1
    elif p == "udp":
        stats[f"proto_udp_{suffix}"] += 1
    elif p == "icmp":
        stats[f"proto_icmp_{suffix}"] += 1
    else:
        stats[f"proto_other_{suffix}"] += 1


def update_edge_proto(stats: dict, proto: str) -> None:
    p = str(proto or "").strip().lower()
    if p == "tcp":
        stats["proto_tcp"] += 1
    elif p == "udp":
        stats["proto_udp"] += 1
    elif p == "icmp":
        stats["proto_icmp"] += 1
    else:
        stats["proto_other"] += 1


def finalize_node_attrs(stats: dict) -> dict:
    out_flows = stats["out_flows"]
    in_flows = stats["in_flows"]

    return {
        "out_flows": out_flows,
        "in_flows": in_flows,
        "out_pkts": stats["out_pkts"],
        "in_pkts": stats["in_pkts"],
        "out_bytes": stats["out_bytes"],
        "in_bytes": stats["in_bytes"],
        "out_srcbytes": stats["out_srcbytes"],
        "in_srcbytes": stats["in_srcbytes"],
        "out_degree_uniq": len(stats["out_peers"]),
        "in_degree_uniq": len(stats["in_peers"]),
        "out_unique_dports": len(stats["out_dports"]),
        "in_unique_sports": len(stats["in_sports"]),
        "proto_tcp_out": stats["proto_tcp_out"],
        "proto_udp_out": stats["proto_udp_out"],
        "proto_icmp_out": stats["proto_icmp_out"],
        "proto_other_out": stats["proto_other_out"],
        "proto_tcp_in": stats["proto_tcp_in"],
        "proto_udp_in": stats["proto_udp_in"],
        "proto_icmp_in": stats["proto_icmp_in"],
        "proto_other_in": stats["proto_other_in"],
        "mean_dur_out": stats["dur_sum_out"] / out_flows if out_flows else 0.0,
        "mean_dur_in": stats["dur_sum_in"] / in_flows if in_flows else 0.0,
    }


def finalize_edge_attrs(stats: dict) -> dict:
    n = stats["n_flows"]
    labels = stats["labels"]

    if any(x == 1 for x in labels):
        edge_label = 1
    elif any(x == 0 for x in labels):
        edge_label = 0
    else:
        edge_label = -1

    return {
        "n_flows": n,
        "sum_pkts": stats["sum_pkts"],
        "sum_bytes": stats["sum_bytes"],
        "sum_srcbytes": stats["sum_srcbytes"],
        "mean_dur": stats["dur_sum"] / n if n else 0.0,
        "uniq_sports": len(stats["sports"]),
        "uniq_dports": len(stats["dports"]),
        "proto_tcp": stats["proto_tcp"],
        "proto_udp": stats["proto_udp"],
        "proto_icmp": stats["proto_icmp"],
        "proto_other": stats["proto_other"],
        "label": edge_label,
    }


# ----------------------------
# Graph building
# ----------------------------

def build_window_graph(
    rows: List[dict],
    window_start: datetime,
    window_minutes: int,
    scenario_name: str,
    source_file: str,
    label_strategy: str,
    infected_hosts: set,
    normal_hosts: set,
) -> nx.DiGraph:
    G = nx.DiGraph()

    G.graph["window_start"] = window_start.isoformat()
    G.graph["window_end"] = (window_start + timedelta(minutes=window_minutes)).isoformat()
    G.graph["scenario_name"] = scenario_name
    G.graph["source_file"] = source_file
    G.graph["label_strategy"] = label_strategy

    node_stats = defaultdict(init_node_stats)
    edge_stats = defaultdict(init_edge_stats)

    positive_src = set()
    negative_src = set()

    for row in rows:
        src = str(row.get("SrcAddr", "")).strip()
        dst = str(row.get("DstAddr", "")).strip()

        if not src or not dst:
            continue

        proto = str(row.get("Proto", "")).strip().lower()
        sport = str(row.get("Sport", "")).strip()
        dport = str(row.get("Dport", "")).strip()
        dur = to_float(row.get("Dur"))
        pkts = to_float(row.get("TotPkts"))
        bytes_ = to_float(row.get("TotBytes"))
        srcbytes = to_float(row.get("SrcBytes"))
        flow_label = map_flow_label(row.get("Label", ""))

        # node stats: src side
        src_stats = node_stats[src]
        src_stats["out_flows"] += 1
        src_stats["out_pkts"] += pkts
        src_stats["out_bytes"] += bytes_
        src_stats["out_srcbytes"] += srcbytes
        src_stats["out_peers"].add(dst)
        if dport:
            src_stats["out_dports"].add(dport)
        src_stats["dur_sum_out"] += dur
        update_proto(src_stats, proto, "out")

        # node stats: dst side
        dst_stats = node_stats[dst]
        dst_stats["in_flows"] += 1
        dst_stats["in_pkts"] += pkts
        dst_stats["in_bytes"] += bytes_
        dst_stats["in_srcbytes"] += srcbytes
        dst_stats["in_peers"].add(src)
        if sport:
            dst_stats["in_sports"].add(sport)
        dst_stats["dur_sum_in"] += dur
        update_proto(dst_stats, proto, "in")

        # edge stats
        edge_key = (src, dst)
        es = edge_stats[edge_key]
        es["n_flows"] += 1
        es["sum_pkts"] += pkts
        es["sum_bytes"] += bytes_
        es["sum_srcbytes"] += srcbytes
        es["dur_sum"] += dur
        if sport:
            es["sports"].add(sport)
        if dport:
            es["dports"].add(dport)
        update_edge_proto(es, proto)
        es["labels"].append(flow_label)

        # flow-based node evidence
        if flow_label == 1:
            positive_src.add(src)
        elif flow_label == 0:
            negative_src.add(src)

    all_ips = set(node_stats.keys())

    for ip in all_ips:
        attrs = finalize_node_attrs(node_stats[ip])

        if label_strategy == "readme":
            if ip in infected_hosts:
                node_label = 1
            elif ip in normal_hosts:
                node_label = 0
            else:
                node_label = -1

        elif label_strategy == "flow":
            if ip in positive_src:
                node_label = 1
            elif ip in negative_src:
                node_label = 0
            else:
                node_label = -1

        elif label_strategy == "hybrid":
            if ip in infected_hosts:
                node_label = 1
            elif ip in normal_hosts:
                node_label = 0
            elif ip in positive_src:
                node_label = 1
            elif ip in negative_src:
                node_label = 0
            else:
                node_label = -1
        else:
            raise ValueError(f"Unknown label_strategy: {label_strategy}")

        attrs["label"] = node_label
        G.add_node(ip, **attrs)

    for (src, dst), stats in edge_stats.items():
        G.add_edge(src, dst, **finalize_edge_attrs(stats))

    return G


def iter_binetflow_windows(
    binetflow_path: Path,
    window_minutes: int,
) -> Iterable[Tuple[datetime, List[dict]]]:
    """
    Streaming window iterator.
    Assumes the file is roughly chronological, which is typical for CTU-13 exports.
    """
    current_window = None
    current_rows: List[dict] = []

    with binetflow_path.open("r", newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return

        for row in reader:
            start_value = row.get("StartTime")
            if not start_value:
                continue

            t = parse_time(start_value)
            w = floor_to_window(t, window_minutes)

            if current_window is None:
                current_window = w

            if w != current_window:
                yield current_window, current_rows
                current_window = w
                current_rows = []

            current_rows.append(row)

    if current_window is not None and current_rows:
        yield current_window, current_rows


# ----------------------------
# File output
# ----------------------------

def ensure_dirs(output_dir: Path) -> Tuple[Path, Path]:
    graphs_dir = output_dir / "graphs"
    meta_dir = output_dir / "metadata"
    graphs_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    return graphs_dir, meta_dir


def write_graph_pickle(graph: nx.DiGraph, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)


# ----------------------------
# Main pipeline
# ----------------------------

def process_binetflow_file(
    binetflow_path: Path,
    graphs_dir: Path,
    writer: csv.DictWriter,
    window_minutes: int,
    label_strategy: str,
    verbose: bool,
) -> dict:
    scenario_name = infer_scenario_name(binetflow_path)

    readme_path = find_readme_for_binetflow(binetflow_path)
    infected_hosts, normal_hosts = set(), set()
    if readme_path and label_strategy in {"readme", "hybrid"}:
        infected_hosts, normal_hosts = parse_readme_labels(readme_path)

    if verbose:
        print(f"[INFO] Processing: {binetflow_path}")
        print(f"       scenario={scenario_name}")
        print(f"       readme={readme_path if readme_path else 'None'}")
        if label_strategy in {"readme", "hybrid"}:
            print(f"       infected_hosts={len(infected_hosts)} normal_hosts={len(normal_hosts)}")

    scenario_graph_dir = graphs_dir / scenario_name

    graphs_written = 0
    total_nodes = 0
    total_edges = 0

    for window_start, rows in iter_binetflow_windows(binetflow_path, window_minutes):
        G = build_window_graph(
            rows=rows,
            window_start=window_start,
            window_minutes=window_minutes,
            scenario_name=scenario_name,
            source_file=str(binetflow_path),
            label_strategy=label_strategy,
            infected_hosts=infected_hosts,
            normal_hosts=normal_hosts,
        )

        ts_slug = slugify_timestamp(window_start)
        out_name = f"{scenario_name}__{ts_slug}.pkl"
        out_path = scenario_graph_dir / out_name
        write_graph_pickle(G, out_path)

        num_nodes = G.number_of_nodes()
        num_edges = G.number_of_edges()
        labeled_nodes = sum(1 for _, d in G.nodes(data=True) if d.get("label", -1) >= 0)
        pos_nodes = sum(1 for _, d in G.nodes(data=True) if d.get("label", -1) == 1)
        neg_nodes = sum(1 for _, d in G.nodes(data=True) if d.get("label", -1) == 0)
        unk_nodes = sum(1 for _, d in G.nodes(data=True) if d.get("label", -1) == -1)

        writer.writerow({
            "scenario_name": scenario_name,
            "source_binetflow": str(binetflow_path),
            "readme_path": str(readme_path) if readme_path else "",
            "graph_path": str(out_path),
            "window_start": G.graph["window_start"],
            "window_end": G.graph["window_end"],
            "window_minutes": window_minutes,
            "num_nodes": num_nodes,
            "num_edges": num_edges,
            "labeled_nodes": labeled_nodes,
            "positive_nodes": pos_nodes,
            "negative_nodes": neg_nodes,
            "unknown_nodes": unk_nodes,
            "label_strategy": label_strategy,
        })

        graphs_written += 1
        total_nodes += num_nodes
        total_edges += num_edges

        if verbose and graphs_written % 25 == 0:
            print(f"       wrote {graphs_written} graphs so far...")

    return {
        "scenario_name": scenario_name,
        "source_binetflow": str(binetflow_path),
        "graphs_written": graphs_written,
        "total_nodes": total_nodes,
        "total_edges": total_edges,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recursively convert CTU-13 .binetflow files into NetworkX .pkl graphs."
    )
    parser.add_argument("--input-root", required=True, help="Root directory containing CTU-13 data.")
    parser.add_argument("--output-dir", required=True, help="Directory where graphs/metadata will be written.")
    parser.add_argument("--window-minutes", type=int, default=5, help="Time window size in minutes. Default: 5")
    parser.add_argument(
        "--label-strategy",
        choices=["flow", "readme", "hybrid"],
        default="hybrid",
        help="How to assign node labels. Default: hybrid",
    )
    parser.add_argument("--verbose", action="store_true", help="Print progress.")
    args = parser.parse_args()

    input_root = Path(args.input_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    if not input_root.exists():
        raise FileNotFoundError(f"--input-root does not exist: {input_root}")

    graphs_dir, meta_dir = ensure_dirs(output_dir)

    binetflow_files = sorted(input_root.rglob("*.binetflow"))
    if not binetflow_files:
        raise FileNotFoundError(f"No .binetflow files found under: {input_root}")

    index_csv = meta_dir / "graphs_index.csv"
    summary_json = meta_dir / "build_summary.json"

    if args.verbose:
        print(f"[INFO] Found {len(binetflow_files)} .binetflow files")

    fieldnames = [
        "scenario_name",
        "source_binetflow",
        "readme_path",
        "graph_path",
        "window_start",
        "window_end",
        "window_minutes",
        "num_nodes",
        "num_edges",
        "labeled_nodes",
        "positive_nodes",
        "negative_nodes",
        "unknown_nodes",
        "label_strategy",
    ]

    scenario_summaries = []
    total_graphs = 0

    with index_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for bf in binetflow_files:
            summary = process_binetflow_file(
                binetflow_path=bf,
                graphs_dir=graphs_dir,
                writer=writer,
                window_minutes=args.window_minutes,
                label_strategy=args.label_strategy,
                verbose=args.verbose,
            )
            scenario_summaries.append(summary)
            total_graphs += summary["graphs_written"]

    build_summary = {
        "input_root": str(input_root),
        "output_dir": str(output_dir),
        "window_minutes": args.window_minutes,
        "label_strategy": args.label_strategy,
        "binetflow_files_found": len(binetflow_files),
        "total_graphs_written": total_graphs,
        "scenarios": scenario_summaries,
    }

    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(build_summary, f, indent=2)

    print(f"[DONE] Wrote {total_graphs} graphs")
    print(f"[DONE] Manifest: {index_csv}")
    print(f"[DONE] Summary:  {summary_json}")


if __name__ == "__main__":
    main()