import pickle
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import csv
from pathlib import Path
from itertools import combinations_with_replacement, product
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

def load_graph(path: str):
    with open(path, "rb") as f:
        G = pickle.load(f)

    return G

def load_all_graph_paths(csv_path: str):
    scenario_map, inverted_scenario_map = build_scenario_maps()

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            scenario = row["graph_path"].split("-")[-1].split("_")[0]
            family = inverted_scenario_map[scenario]
            scenario_map[family][scenario].append(row["graph_path"])

    return scenario_map
            
def build_scenario_maps():
    donbot_scenarios = {}
    donbot_scenarios["47"] = []
    murlo_scenarios = {}
    murlo_scenarios["49"] = []
    neris_scenarios = {}
    neris_scenarios["42"], neris_scenarios["43"], neris_scenarios["50"] = [], [], []
    nsis_scenarios = {}
    nsis_scenarios["53"] = []
    rbot_scenarios = {}
    rbot_scenarios["44"], rbot_scenarios["45"], rbot_scenarios["51"], rbot_scenarios["52"] = [], [], [], []
    sogou_scenarios = {}
    sogou_scenarios["48"] = []
    virut_scenarios = {}
    virut_scenarios["46"], virut_scenarios["54"] = [], []
    scenario_map = {}
    scenario_map["donbot"] = donbot_scenarios
    scenario_map["murlo"] = murlo_scenarios
    scenario_map["neris"] = neris_scenarios
    scenario_map["nsis"] = nsis_scenarios
    scenario_map["rbot"] = rbot_scenarios
    scenario_map["sogou"] = sogou_scenarios
    scenario_map["virut"] = virut_scenarios
    inverted_scenario_map = {}
    inverted_scenario_map["47"] = "donbot"
    inverted_scenario_map["49"] = "murlo"
    inverted_scenario_map["42"], inverted_scenario_map["43"], inverted_scenario_map["50"] = "neris", "neris", "neris"
    inverted_scenario_map["53"] = "nsis"
    inverted_scenario_map["44"], inverted_scenario_map["45"], inverted_scenario_map["51"], inverted_scenario_map["52"] = "rbot", "rbot", "rbot", "rbot"
    inverted_scenario_map["48"] = "sogou"
    inverted_scenario_map["46"], inverted_scenario_map["54"] = "virut", "virut"

    return scenario_map, inverted_scenario_map

def print_graph_metadata(csv_path: str, graph_path: str):
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["graph_path"] == graph_path:
                print("Graph Name: ", graph_path.split("/")[-1])
                print("Window Start:", row["window_start"])
                print("Window End:", row["window_end"])
                print("Window Minutes:", row["window_minutes"])
                print("Number of Nodes:", row["num_nodes"])
                print("Number of Edges:", row["num_edges"])
                print("Labeled Nodes:", row["labeled_nodes"])
                print("Positive Nodes:", row["positive_nodes"])
                print("Negative Nodes:", row["negative_nodes"])
                print("Unknown Nodes: ", row["unknown_nodes"])
                break

def calc_prediction_counts(graph: nx.DiGraph, prediction: Dict):
    """Return raw labeled-node confusion counts for one graph/window.

    Unknown labels (-1) are excluded from TP/FP/TN/FN, matching the original
    metric policy. A predicted-positive unknown is tracked separately as
    sus_unknown for optional reporting.
    """
    total_nodes = 0
    gt_p = 0
    gt_n = 0
    gt_unknown = 0
    ground_truth = {}

    for node in graph.nodes():
        label = graph.nodes[node]["label"]
        ground_truth[node] = label
        if label == 1:
            gt_p += 1
        elif label == 0:
            gt_n += 1
        else:
            gt_unknown += 1
        total_nodes += 1

    pred_tp, pred_fp, pred_tn, pred_fn, sus_unknown = compare_labels(ground_truth, prediction)

    return {
        "tp": pred_tp,
        "fp": pred_fp,
        "tn": pred_tn,
        "fn": pred_fn,
        "gt_p": gt_p,
        "gt_n": gt_n,
        "gt_unknown": gt_unknown,
        "total_nodes": total_nodes,
        "sus_unknown": sus_unknown,
    }


def calc_prediction_metrics(graph: nx.DiGraph, prediction: Dict):
    counts = calc_prediction_counts(graph, prediction)

    pred_tp = counts["tp"]
    pred_fp = counts["fp"]
    pred_tn = counts["tn"]
    pred_fn = counts["fn"]
    gt_p = counts["gt_p"]
    gt_n = counts["gt_n"]
    total_nodes = counts["total_nodes"]
    sus_unknown = counts["sus_unknown"]

    accuracy, precision, recall, f1 = calc_confusion_matrix(pred_tp, pred_fp, pred_tn, pred_fn)
    sus_ratio = sus_unknown / total_nodes if total_nodes else 0.0
    tpr, tnr, fpr, fnr = calc_label_rates(pred_tp, pred_tn, pred_fp, pred_fn, gt_p, gt_n)

    return tpr, tnr, fpr, fnr, accuracy, precision, recall, f1, sus_ratio

def compare_labels(ground_truth: Dict, prediction: Dict):
    pred_tp, pred_fp, pred_tn, pred_fn, sus_unknown = 0, 0, 0, 0, 0

    for host in ground_truth.keys():
        true_label = ground_truth[host]
        pred_label = prediction.get(host, 0)
        if true_label == 1 and pred_label == 1:
            pred_tp += 1
        elif true_label == 0 and pred_label == 1:
            pred_fp += 1
        elif true_label == 0 and pred_label == 0:
            pred_tn += 1
        elif true_label == 1 and pred_label == 0:
            pred_fn += 1
        elif true_label == -1 and pred_label == 1:
            sus_unknown += 1
    
    return pred_tp, pred_fp, pred_tn, pred_fn, sus_unknown

def calc_label_rates(pred_tp: int, pred_tn: int, pred_fp: int, pred_fn: int, gt_p: int, gt_n: int):
    tpr = calc_tpr(pred_tp, gt_p)
    tnr = calc_tnr(pred_tn, gt_n)
    fpr = calc_fpr(pred_fp, gt_n)
    fnr = calc_fnr(pred_fn, gt_p)

    return tpr, tnr, fpr, fnr

def calc_tpr(pred_tp: int, gt_p: int):
    if (gt_p) == 0:
        fnr = None
        return fnr
    else:
        fnr = pred_tp / gt_p
        return fnr

def calc_tnr(pred_tn: int, gt_n: int):
    if (gt_n) == 0:
        fnr = None
        return fnr
    else:
        fnr = pred_tn / gt_n
        return fnr

def calc_fpr(pred_fp: int, gt_n: int):
    if (gt_n) == 0:
        fnr = None
        return fnr
    else:
        fnr = pred_fp / gt_n
        return fnr

def calc_fnr(pred_fn: int, gt_p: int):
    if (gt_p) == 0:
        fnr = None
        return fnr
    else:
        fnr = pred_fn / gt_p
        return fnr
    
def calc_confusion_matrix(pred_tp: int, pred_fp: int, pred_tn: int, pred_fn: int):
    accuracy = calc_accuracy(pred_tp, pred_fp, pred_tn, pred_fn)
    precision = calc_precision(pred_tp, pred_fp)
    recall = calc_recall(pred_tp, pred_fn)
    f1 = calc_f1_from_counts(pred_tp, pred_fp, pred_fn)

    return accuracy, precision, recall, f1

def calc_accuracy(pred_tp: int, pred_fp: int, pred_tn: int, pred_fn: int):
    if (pred_tp + pred_tn + pred_fp + pred_fn) == 0:
        accuracy = None
        return accuracy
    else:
        accuracy = (pred_tp + pred_tn)/(pred_tp + pred_tn + pred_fp + pred_fn)
        return accuracy

def calc_precision(pred_tp: int, pred_fp: int):
    if (pred_tp + pred_fp) == 0:
        precision = None
        return precision
    else:
        precision = (pred_tp)/(pred_tp + pred_fp)
        return precision

def calc_recall(pred_tp: int, pred_fn: int):
    if (pred_tp + pred_fn) == 0:
        recall = None
        return recall
    else:
        recall = (pred_tp)/(pred_tp + pred_fn)
        return recall

def calc_f1_from_counts(pred_tp: int, pred_fp: int, pred_fn: int):
    """F1 from raw counts.

    This avoids dropping windows where precision or recall is undefined but
    the classifier still made a meaningful error, e.g. false positives in a
    no-positive window or false negatives in a no-alert window.
    """
    denominator = (2 * pred_tp) + pred_fp + pred_fn
    if denominator == 0:
        return None
    return (2 * pred_tp) / denominator

def calc_f1(precision: float, recall: float):
    if precision is None or recall is None:
        return None
    if (precision + recall) == 0:
        return 0.0
    return 2*(precision*recall)/(precision + recall)

def all_positive(graph: nx.DiGraph):
    prediction = {}

    for node in graph.nodes():
        prediction[node] = 1
    
    return prediction

def all_negative(graph: nx.DiGraph):
    prediction = {}

    for node in graph.nodes():
        prediction[node] = 0
    
    return prediction

def split(graph: nx.DiGraph):
    prediction = {}
    switcher = 0

    for node in graph.nodes():
        prediction[node] = switcher
        if switcher == 0:
            switcher = 1
        else:
            switcher = 0
    
    return prediction

def calc_baseline(graph: nx.DiGraph, graph_path: str):
    graph_name = graph_path.split("/")[-1]
    all_pos_pred = all_positive(graph)
    all_neg_pred = all_negative(graph)
    split_pred = split(graph)
    tpr, tnr, fpr, fnr, accuracy, precision, recall, f1, sus_ratio = calc_prediction_metrics(graph, all_pos_pred)
    print("All positive baseline for: ", graph_name)
    print("Accuracy: ", accuracy, "Precision: ", precision, "Recall: ", recall, "F1 Score: ", f1)
    print("True Positve Rate: ", tpr, "True Negative Rate: ", tnr, "False Positve Rate: ", fpr, "False Negative Rate: ", fnr)
    tpr, tnr, fpr, fnr, accuracy, precision, recall, f1, sus_ratio = calc_prediction_metrics(graph, all_neg_pred)
    print("All negative baseline for: ", graph_name)
    print("Accuracy: ", accuracy, "Precision: ", precision, "Recall: ", recall, "F1 Score: ", f1)
    print("True Positve Rate: ", tpr, "True Negative Rate: ", tnr, "False Positve Rate: ", fpr, "False Negative Rate: ", fnr)
    tpr, tnr, fpr, fnr, accuracy, precision, recall, f1, sus_ratio = calc_prediction_metrics(graph, split_pred)
    print("Split baseline for: ", graph_name)
    print("Accuracy: ", accuracy, "Precision: ", precision, "Recall: ", recall, "F1 Score: ", f1)
    print("True Positve Rate: ", tpr, "True Negative Rate: ", tnr, "False Positve Rate: ", fpr, "False Negative Rate: ", fnr)

def print_node_attributes(graph: nx.DiGraph, node: str):
    for key in graph.nodes[node].keys():
        print(key, ": ", graph.nodes[node][key])

def print_edge_attributes(graph: nx.DiGraph, edge: Tuple[str, str]):
    src = edge[0]
    dst = edge[1]
    for key in graph.edges[src, dst].keys():
        print(key, ": ", graph.edges[src, dst][key])

def plot_performance_data(methods: List[str], data: Dict[str, Dict[str, List[float]]], output_path: str, title: str = "Performance Metrics Comparison"):
    metric_keys = ["avg_tpr", "avg_tnr", "avg_fpr", "avg_fnr", "avg_acc", "avg_prec", "avg_rec", "avg_f1"]
    metric_labels = ["TPR", "TNR", "FPR", "FNR", "Accuracy", "Precision", "Recall", "F1 Score"]
    count_keys = ["count_tp", "count_fp", "count_tn", "count_fn", "count_gt_p", "count_gt_n"]

    def mean_ignore_none(values):
        clean = [v for v in values if v is not None]
        if not clean:
            return 0.0
        return float(np.mean(clean))

    def value_or_zero(value):
        return 0.0 if value is None else float(value)

    def micro_average_metrics(method_data):
        pred_tp = int(sum(method_data["count_tp"]))
        pred_fp = int(sum(method_data["count_fp"]))
        pred_tn = int(sum(method_data["count_tn"]))
        pred_fn = int(sum(method_data["count_fn"]))
        gt_p = int(sum(method_data["count_gt_p"]))
        gt_n = int(sum(method_data["count_gt_n"]))

        tpr, tnr, fpr, fnr = calc_label_rates(pred_tp, pred_tn, pred_fp, pred_fn, gt_p, gt_n)
        accuracy, precision, recall, f1 = calc_confusion_matrix(pred_tp, pred_fp, pred_tn, pred_fn)

        return [
            value_or_zero(tpr),
            value_or_zero(tnr),
            value_or_zero(fpr),
            value_or_zero(fnr),
            value_or_zero(accuracy),
            value_or_zero(precision),
            value_or_zero(recall),
            value_or_zero(f1),
        ]

    averaged_data = {}
    for method in methods:
        method_data = data[method]
        if all(key in method_data for key in count_keys):
            averaged_data[method] = micro_average_metrics(method_data)
        else:
            # Backwards-compatible fallback for older intermediate data.
            averaged_data[method] = [
                mean_ignore_none(method_data[metric_key])
                for metric_key in metric_keys
            ]

        precision = averaged_data[method][5]
        recall = averaged_data[method][6]
        f1 = averaged_data[method][7]
        if f1 > max(precision, recall) + 1e-12:
            raise ValueError(
                f"Invalid plotted metrics for {method}: "
                f"F1={f1}, precision={precision}, recall={recall}"
            )

    x = np.arange(len(metric_keys))
    n_methods = len(methods)
    bar_width = 0.8 / max(n_methods, 1)

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, method in enumerate(methods):
        offset = (i - (n_methods - 1) / 2) * bar_width
        ax.bar(
            x + offset,
            averaged_data[method],
            width=bar_width,
            label=method
        )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, rotation=20)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def record_metrics(data: Dict[str, Dict[str, List[float]]], method: str, graph: nx.DiGraph, prediction: Dict):
    counts = calc_prediction_counts(graph, prediction)

    pred_tp = counts["tp"]
    pred_fp = counts["fp"]
    pred_tn = counts["tn"]
    pred_fn = counts["fn"]
    gt_p = counts["gt_p"]
    gt_n = counts["gt_n"]

    accuracy, precision, recall, f1 = calc_confusion_matrix(pred_tp, pred_fp, pred_tn, pred_fn)
    tpr, tnr, fpr, fnr = calc_label_rates(pred_tp, pred_tn, pred_fp, pred_fn, gt_p, gt_n)
    sus_ratio = counts["sus_unknown"] / counts["total_nodes"] if counts["total_nodes"] else 0.0

    data[method]["avg_tpr"].append(tpr)
    data[method]["avg_tnr"].append(tnr)
    data[method]["avg_fpr"].append(fpr)
    data[method]["avg_fnr"].append(fnr)
    data[method]["avg_acc"].append(accuracy)
    data[method]["avg_prec"].append(precision)
    data[method]["avg_rec"].append(recall)
    data[method]["avg_f1"].append(f1)

    data[method]["count_tp"].append(pred_tp)
    data[method]["count_fp"].append(pred_fp)
    data[method]["count_tn"].append(pred_tn)
    data[method]["count_fn"].append(pred_fn)
    data[method]["count_gt_p"].append(gt_p)
    data[method]["count_gt_n"].append(gt_n)
    data[method]["count_total_nodes"].append(counts["total_nodes"])
    data[method]["count_sus_unknown"].append(counts["sus_unknown"])
    data[method]["sus_ratio"].append(sus_ratio)

def safe_div(num: float, den: float, default: float = 0.0) -> float:
    if den == 0:
        return default
    return num / den


def clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def robust_median_mad(values: List[float]) -> Tuple[float, float]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return 0.0, 1.0

    median = float(np.median(clean))
    mad = float(np.median([abs(v - median) for v in clean]))

    # avoid divide-by-zero when a role group has identical values
    if mad < 1e-9:
        mad = 1.0

    return median, mad


def positive_robust_anomaly(value: float, median: float, mad: float, z_cap: float = 3.5) -> float:
    # 1.4826 scales MAD to be comparable to std-dev under a normal assumption
    z = (value - median) / (1.4826 * mad if mad > 0 else 1.0)
    return clip01(max(0.0, z) / z_cap)


def compute_egonet_density(undirected_graph: nx.Graph, node: str) -> float:
    ego_nodes = set(undirected_graph.neighbors(node))
    ego_nodes.add(node)

    if len(ego_nodes) <= 1:
        return 0.0

    ego_subgraph = undirected_graph.subgraph(ego_nodes)
    return float(nx.density(ego_subgraph))

def assign_node_role(graph: nx.DiGraph, node: str) -> str:
    attrs = graph.nodes[node]

    out_deg = float(attrs.get("out_degree_uniq", graph.out_degree(node)))
    in_deg = float(attrs.get("in_degree_uniq", graph.in_degree(node)))
    out_flows = float(attrs.get("out_flows", 0.0))
    in_flows = float(attrs.get("in_flows", 0.0))

    total_deg = out_deg + in_deg
    total_flows = out_flows + in_flows

    # Simple deterministic role heuristics.
    # You can tune these thresholds later.
    if total_deg >= 80 or total_flows >= 400:
        return "infra"

    if in_deg >= 2.5 * max(out_deg, 1.0) and in_deg >= 5:
        return "server"

    return "client"

def compute_algorithm_a_features(graph: nx.DiGraph) -> Dict[str, Dict[str, float]]:
    # Work on cleaned copies so we do not mutate the original graph.
    directed_graph = graph.copy()
    directed_graph.remove_edges_from(nx.selfloop_edges(directed_graph))

    undirected_graph = directed_graph.to_undirected().copy()
    undirected_graph.remove_edges_from(nx.selfloop_edges(undirected_graph))

    if directed_graph.number_of_nodes() == 0:
        return {}

    # Global / graph-structural features
    pagerank = nx.pagerank(directed_graph)

    reciprocity = nx.reciprocity(directed_graph, nodes=directed_graph.nodes())
    if reciprocity is None:
        reciprocity = {}

    if undirected_graph.number_of_nodes() > 0:
        clustering = nx.clustering(undirected_graph)
    else:
        clustering = {}

    if undirected_graph.number_of_nodes() > 0 and undirected_graph.number_of_edges() > 0:
        core_number = nx.core_number(undirected_graph)
    else:
        core_number = {node: 0 for node in directed_graph.nodes()}

    feature_map: Dict[str, Dict[str, float]] = {}

    for node in directed_graph.nodes():
        attrs = graph.nodes[node]  # use original stored node attributes

        out_deg = float(attrs.get("out_degree_uniq", directed_graph.out_degree(node)))
        in_deg = float(attrs.get("in_degree_uniq", directed_graph.in_degree(node)))
        out_flows = float(attrs.get("out_flows", 0.0))
        in_flows = float(attrs.get("in_flows", 0.0))

        rec = reciprocity.get(node)
        if rec is None:
            rec = 0.0

        cluster = float(clustering.get(node, 0.0))
        ego_density = compute_egonet_density(undirected_graph, node)

        feature_map[node] = {
            "role": assign_node_role(graph, node),
            "out_degree": out_deg,
            "total_degree": out_deg + in_deg,
            "out_flows": out_flows,
            "out_in_ratio": float(safe_div(out_flows + 1.0, in_flows + 1.0, default=1.0)),
            "pagerank": float(pagerank.get(node, 0.0)),
            "kcore": float(core_number.get(node, 0)),
            "low_reciprocity": 1.0 - float(rec),
            "low_clustering": 1.0 - cluster,
            "low_egonet_density": 1.0 - float(ego_density),
        }

    return feature_map

def compute_algorithm_a_scores(
    graph: nx.DiGraph,
    feature_weights: Optional[Dict[str, float]] = None
) -> Dict[str, Dict]:
    if feature_weights is None:
        feature_weights = {
            "out_degree": 0.15,
            "total_degree": 0.10,
            "out_flows": 0.15,
            "out_in_ratio": 0.15,
            "pagerank": 0.10,
            "kcore": 0.10,
            "low_reciprocity": 0.10,
            "low_clustering": 0.075,
            "low_egonet_density": 0.075,
        }

    feature_map = compute_algorithm_a_features(graph)

    if not feature_map:
        return {}

    role_to_nodes: Dict[str, List[str]] = defaultdict(list)
    for node, feats in feature_map.items():
        role_to_nodes[feats["role"]].append(node)

    role_feature_baselines: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for role, nodes in role_to_nodes.items():
        role_feature_baselines[role] = {}
        for feature_name in feature_weights.keys():
            values = [feature_map[node][feature_name] for node in nodes]
            role_feature_baselines[role][feature_name] = robust_median_mad(values)

    weight_total = sum(feature_weights.values()) if feature_weights else 1.0
    score_map: Dict[str, Dict] = {}

    for node, feats in feature_map.items():
        role = feats["role"]
        score = 0.0
        components: Dict[str, float] = {}

        for feature_name, weight in feature_weights.items():
            median, mad = role_feature_baselines[role][feature_name]
            component_score = positive_robust_anomaly(feats[feature_name], median, mad)
            components[feature_name] = component_score
            score += weight * component_score

        instant_score = score / weight_total if weight_total > 0 else 0.0

        # Optional rule-based amplifiers
        if feats["out_in_ratio"] > 3.0 and feats["low_reciprocity"] > 0.7:
            instant_score = min(1.0, instant_score + 0.10)

        if feats["pagerank"] > 0 and feats["kcore"] >= 2 and feats["low_clustering"] > 0.7:
            instant_score = min(1.0, instant_score + 0.05)

        score_map[node] = {
            "instant_score": instant_score,
            "role": role,
            "features": feats,
            "components": components,
        }

    return score_map

def algorithm_a_predict_graph(
    graph: nx.DiGraph,
    persistence_state: Optional[Dict[str, float]] = None,
    alpha: float = 0.70,
    instant_threshold: float = 0.82,
    persistence_threshold: float = 0.70,
    missing_decay: float = 0.50,
    feature_weights: Optional[Dict[str, float]] = None,
):
    if persistence_state is None:
        persistence_state = {}

    # decay nodes not seen in this window
    decayed_state: Dict[str, float] = {}
    for node, old_score in persistence_state.items():
        new_score = old_score * missing_decay
        if new_score > 1e-6:
            decayed_state[node] = new_score
    persistence_state = decayed_state

    score_map = compute_algorithm_a_scores(graph, feature_weights=feature_weights)

    prediction: Dict[str, int] = {}
    debug_info: Dict[str, Dict] = {}

    for node, info in score_map.items():
        instant_score = info["instant_score"]
        prev_persistent = persistence_state.get(node, 0.0)

        if node in persistence_state:
            persistent_score = alpha * instant_score + (1.0 - alpha) * prev_persistent
        else:
            persistent_score = instant_score

        persistence_state[node] = persistent_score

        suspicious = (
            persistent_score >= persistence_threshold
            or instant_score >= instant_threshold
        )

        prediction[node] = 1 if suspicious else 0
        debug_info[node] = {
            "instant_score": instant_score,
            "persistent_score": persistent_score,
            "role": info["role"],
            "features": info["features"],
            "components": info["components"],
        }

    return prediction, persistence_state, debug_info

def collect_data(path_dict: Dict[str, Dict[str, List[str]]], family: str, scenario: str, methods: List[str]):
    scenario_graphs = path_dict[family][scenario]
    data = {}

    for method in methods:
        counter = 0
        data[method] = {}
        data[method]["avg_tpr"] = []
        data[method]["avg_tnr"] = []
        data[method]["avg_fpr"] = []
        data[method]["avg_fnr"] = []
        data[method]["avg_acc"] = []
        data[method]["avg_prec"] = []
        data[method]["avg_rec"] = []
        data[method]["avg_f1"] = []
        data[method]["count_tp"] = []
        data[method]["count_fp"] = []
        data[method]["count_tn"] = []
        data[method]["count_fn"] = []
        data[method]["count_gt_p"] = []
        data[method]["count_gt_n"] = []
        data[method]["count_total_nodes"] = []
        data[method]["count_sus_unknown"] = []
        data[method]["sus_ratio"] = []

        if method == "All Positive":
            for graph_path in scenario_graphs:
                G = load_graph(graph_path)
                prediction = all_positive(G)
                record_metrics(data, method, G, prediction)
                counter += 1
                if counter % 100 == 0: print("Method: ", method, "Graph: ", counter)

        elif method == "All Negative":
            for graph_path in scenario_graphs:
                G = load_graph(graph_path)
                prediction = all_negative(G)
                record_metrics(data, method, G, prediction)
                counter += 1
                if counter % 100 == 0: print("Method: ", method, "Graph: ", counter)
            
        elif method == "Split":
            for graph_path in scenario_graphs:
                G = load_graph(graph_path)
                prediction = split(G)
                record_metrics(data, method, G, prediction)
                counter += 1
                if counter % 100 == 0: print("Method: ", method, "Graph: ", counter)
        
        elif method == "Algorithm A":
            persistence_state: Dict[str, float] = {}

            for graph_path in scenario_graphs:
                G = load_graph(graph_path)
                prediction, persistence_state, debug_info = algorithm_a_predict_graph(
                    G,
                    persistence_state=persistence_state,
                    alpha=0.70,
                    instant_threshold=0.82,
                    persistence_threshold=0.70,
                    missing_decay=0.50,
                )
                record_metrics(data, method, G, prediction)
                counter += 1
                if counter % 100 == 0: print("Method: ", method, "Graph: ", counter)
    
    return data

def compute_graph_summary_stats(graph: nx.DiGraph) -> Dict[str, float]:
    directed_graph = graph.copy()
    num_selfloops = nx.number_of_selfloops(directed_graph)
    directed_graph.remove_edges_from(nx.selfloop_edges(directed_graph))

    undirected_graph = directed_graph.to_undirected()

    num_nodes = directed_graph.number_of_nodes()
    num_edges = directed_graph.number_of_edges()

    if num_nodes == 0:
        return {
            "num_nodes": 0,
            "num_edges": 0,
            "density": 0.0,
            "global_clustering": 0.0,
            "avg_clustering": 0.0,
            "reciprocity": 0.0,
            "num_selfloops": num_selfloops,
            "avg_degree": 0.0,
            "avg_in_degree": 0.0,
            "avg_out_degree": 0.0,
            "degree_mean": 0.0,
            "degree_std": 0.0,
            "degree_median": 0.0,
            "degree_p90": 0.0,
            "degree_max": 0.0,
        }

    degree_values = [d for _, d in undirected_graph.degree()]
    in_degree_values = [d for _, d in directed_graph.in_degree()]
    out_degree_values = [d for _, d in directed_graph.out_degree()]

    reciprocity = nx.reciprocity(directed_graph)
    if reciprocity is None:
        reciprocity = 0.0

    if undirected_graph.number_of_edges() > 0:
        global_clustering = float(nx.transitivity(undirected_graph))
        avg_clustering = float(nx.average_clustering(undirected_graph))
    else:
        global_clustering = 0.0
        avg_clustering = 0.0

    stats = {
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "density": float(nx.density(directed_graph)),
        "global_clustering": global_clustering,
        "avg_clustering": avg_clustering,
        "reciprocity": float(reciprocity),
        "num_selfloops": int(num_selfloops),
        "avg_degree": float(np.mean(degree_values)) if degree_values else 0.0,
        "avg_in_degree": float(np.mean(in_degree_values)) if in_degree_values else 0.0,
        "avg_out_degree": float(np.mean(out_degree_values)) if out_degree_values else 0.0,
        "degree_mean": float(np.mean(degree_values)) if degree_values else 0.0,
        "degree_std": float(np.std(degree_values)) if degree_values else 0.0,
        "degree_median": float(np.median(degree_values)) if degree_values else 0.0,
        "degree_p90": float(np.percentile(degree_values, 90)) if degree_values else 0.0,
        "degree_max": float(np.max(degree_values)) if degree_values else 0.0,
    }

    return stats


def save_graph_summary_statistics(path_dict: Dict[str, Dict[str, List[str]]], output_root: str = "graph_summaries"):
    output_root_path = Path(output_root)
    output_root_path.mkdir(parents=True, exist_ok=True)

    summary_csv_path = output_root_path / "graph_summary_stats.csv"

    fieldnames = [
        "family",
        "scenario",
        "graph_path",
        "num_nodes",
        "num_edges",
        "density",
        "global_clustering",
        "avg_clustering",
        "reciprocity",
        "num_selfloops",
        "avg_degree",
        "avg_in_degree",
        "avg_out_degree",
        "degree_mean",
        "degree_std",
        "degree_median",
        "degree_p90",
        "degree_max",
    ]

    with summary_csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for family in path_dict.keys():
            for scenario in path_dict[family].keys():
                for graph_path in path_dict[family][scenario]:
                    G = load_graph(graph_path)
                    stats = compute_graph_summary_stats(G)

                    row = {
                        "family": family,
                        "scenario": scenario,
                        "graph_path": graph_path,
                        **stats,
                    }
                    writer.writerow(row)

    print(f"Saved graph summary statistics to: {summary_csv_path}")


def save_centrality_distribution_plots(path_dict: Dict[str, Dict[str, List[str]]], output_root: str = "figures/centrality", max_graphs_per_scenario: Optional[int] = None):
    output_root_path = Path(output_root)
    output_root_path.mkdir(parents=True, exist_ok=True)

    metrics = ["out_degree", "in_degree", "pagerank", "kcore"]
    metric_values: Dict[str, Dict[int, List[float]]] = {
        metric: {0: [], 1: []} for metric in metrics
    }

    total_graphs_processed = 0

    for family in path_dict.keys():
        for scenario in path_dict[family].keys():
            graph_paths = sorted(path_dict[family][scenario])

            if max_graphs_per_scenario is not None:
                graph_paths = graph_paths[:max_graphs_per_scenario]

            for graph_path in graph_paths:
                G = load_graph(graph_path)

                directed_graph = G.copy()
                directed_graph.remove_edges_from(nx.selfloop_edges(directed_graph))

                undirected_graph = directed_graph.to_undirected().copy()
                undirected_graph.remove_edges_from(nx.selfloop_edges(undirected_graph))

                if directed_graph.number_of_nodes() == 0:
                    continue

                out_degree_map = dict(directed_graph.out_degree())
                in_degree_map = dict(directed_graph.in_degree())
                pagerank_map = nx.pagerank(directed_graph)

                if undirected_graph.number_of_nodes() > 0 and undirected_graph.number_of_edges() > 0:
                    kcore_map = nx.core_number(undirected_graph)
                else:
                    kcore_map = {node: 0 for node in directed_graph.nodes()}

                for node in directed_graph.nodes():
                    label = G.nodes[node].get("label", -1)

                    if label not in (0, 1):
                        continue

                    metric_values["out_degree"][label].append(float(out_degree_map.get(node, 0.0)))
                    metric_values["in_degree"][label].append(float(in_degree_map.get(node, 0.0)))
                    metric_values["pagerank"][label].append(float(pagerank_map.get(node, 0.0)))
                    metric_values["kcore"][label].append(float(kcore_map.get(node, 0.0)))

                total_graphs_processed += 1
                if total_graphs_processed % 100 == 0:
                    print("Centrality plots: processed graphs =", total_graphs_processed)

    summary_csv_path = output_root_path / "centrality_distribution_summary.csv"
    with summary_csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "metric",
                "label",
                "count",
                "mean",
                "std",
                "median",
                "p90",
                "max",
            ],
        )
        writer.writeheader()

        for metric in metrics:
            for label_value, label_name in [(0, "non_botnet"), (1, "botnet")]:
                vals = np.asarray(metric_values[metric][label_value], dtype=float)

                if len(vals) == 0:
                    writer.writerow({
                        "metric": metric,
                        "label": label_name,
                        "count": 0,
                        "mean": 0.0,
                        "std": 0.0,
                        "median": 0.0,
                        "p90": 0.0,
                        "max": 0.0,
                    })
                else:
                    writer.writerow({
                        "metric": metric,
                        "label": label_name,
                        "count": int(len(vals)),
                        "mean": float(np.mean(vals)),
                        "std": float(np.std(vals)),
                        "median": float(np.median(vals)),
                        "p90": float(np.percentile(vals, 90)),
                        "max": float(np.max(vals)),
                    })

    for metric in metrics:
        non_botnet = np.asarray(metric_values[metric][0], dtype=float)
        botnet = np.asarray(metric_values[metric][1], dtype=float)

        if metric in {"out_degree", "in_degree", "pagerank"}:
            non_botnet_plot = np.log1p(non_botnet)
            botnet_plot = np.log1p(botnet)
            x_label = f"log1p({metric})"
        else:
            non_botnet_plot = non_botnet
            botnet_plot = botnet
            x_label = metric

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        if len(non_botnet_plot) > 0:
            axes[0].hist(
                non_botnet_plot,
                bins=40,
                alpha=0.6,
                density=True,
                label="Non-botnet",
            )
        if len(botnet_plot) > 0:
            axes[0].hist(
                botnet_plot,
                bins=40,
                alpha=0.6,
                density=True,
                label="Botnet",
            )

        axes[0].set_title(f"{metric} distribution by label")
        axes[0].set_xlabel(x_label)
        axes[0].set_ylabel("Density")
        axes[0].legend()
        axes[0].grid(axis="y", linestyle="--", alpha=0.4)

        box_data = []
        box_labels = []

        if len(non_botnet_plot) > 0:
            box_data.append(non_botnet_plot)
            box_labels.append("Non-botnet")

        if len(botnet_plot) > 0:
            box_data.append(botnet_plot)
            box_labels.append("Botnet")

        if box_data:
            axes[1].boxplot(box_data, labels=box_labels, showfliers=False)
            axes[1].set_title(f"{metric} boxplot by label")
            axes[1].set_ylabel(x_label)
            axes[1].grid(axis="y", linestyle="--", alpha=0.4)
        else:
            axes[1].set_title("No labeled data available")
            axes[1].axis("off")

        plt.tight_layout()
        output_path = output_root_path / f"{metric}_by_label.png"
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    print(f"Saved centrality distribution plots to: {output_root_path}")
    print(f"Saved centrality summary CSV to: {summary_csv_path}")


def test_all_scenarios(path_dict: Dict[str, Dict[str, List[str]]], methods: List[str], output_root: str = "figures"):
    output_root_path = Path(output_root)
    scenario_dir = output_root_path / "scenarios"
    family_dir = output_root_path / "families"
    aggregate_dir = output_root_path / "aggregate"
    scenario_dir.mkdir(parents=True, exist_ok=True)
    family_dir.mkdir(parents=True, exist_ok=True)
    aggregate_dir.mkdir(parents=True, exist_ok=True)

    scenario_map, inverted_scenario_map = build_scenario_maps()
    all_scenario_data = []
    for family in scenario_map.keys():
        family_data = []

        for scenario in scenario_map[family].keys():
            print(f"Processing family={family}, scenario={scenario}")

            data = collect_data(path_dict, family, scenario, methods)
            all_scenario_data.append(data)
            family_data.append(data)

            scenario_output_path = scenario_dir / f"{family}_scenario_{scenario}.png"
            scenario_title = f"Performance Metrics: {family} Scenario {scenario}"

            plot_performance_data(
                methods,
                data,
                output_path=str(scenario_output_path),
                title=scenario_title,
            )

        family_avg = aggregate_data_by_graph(family_data)
        family_output_path = family_dir / f"{family}_aggregate.png"
        family_title = f"Performance Metrics: {family} Family Aggregate"

        plot_performance_data(
            methods,
            family_avg,
            output_path=str(family_output_path),
            title=family_title,
        )

    all_scenario_avg = aggregate_data_by_graph(all_scenario_data)
    aggregate_output_path = aggregate_dir / "all_scenarios_aggregate.png"

    plot_performance_data(methods, all_scenario_avg, output_path=str(aggregate_output_path), title="Performance Metrics: Full Aggregate")

    print(f"Saved scenario plots to: {scenario_dir}")
    print(f"Saved family plots to: {family_dir}")
    print(f"Saved full aggregate plot to: {aggregate_output_path}")


def aggregate_data_by_graph(all_data: List[Dict[str, Dict[str, List[float]]]]):
    avg_data: Dict[str, Dict[str, List[float]]] = {}

    for data in all_data:
        for method, metric_dict in data.items():
            if method not in avg_data:
                avg_data[method] = {
                    metric_name: []
                    for metric_name in metric_dict.keys()
                }

            for metric_name, values in metric_dict.items():
                avg_data[method][metric_name].extend(values)

    return avg_data


def print_examples():
    test_path = "/home/g4m3rpri3st/CSCI651/finalProject/651-Final-Project/nx_graphs/graphs/CTU-Malware-Capture-Botnet-42/CTU-Malware-Capture-Botnet-42__20110810_094500.pkl"
    csv_path = "/home/g4m3rpri3st/CSCI651/finalProject/651-Final-Project/nx_graphs/metadata/graphs_index.csv"
    G = load_graph(test_path)
    print_graph_metadata(csv_path, test_path)
    calc_baseline(G, test_path)
    print("Example Node: ", list(G.nodes())[0])
    print_node_attributes(G, list(G.nodes())[0])
    print("Example Edge: ", list(G.edges())[0])
    print_edge_attributes(G, list(G.edges())[0])
    path_dict = load_all_graph_paths(csv_path)
    print(path_dict["neris"]["42"][0])

if __name__ == '__main__':
    csv_path = "/home/g4m3rpri3st/CSCI651/finalProject/651-Final-Project/nx_graphs/metadata/graphs_index.csv"
    methods = ["All Positive", "All Negative", "Split", "Algorithm A"]
    print_examples()
    path_dict = load_all_graph_paths(csv_path)
    test_all_scenarios(path_dict, methods, output_root="figures")
    save_graph_summary_statistics(path_dict, output_root="graph_summaries")
    save_centrality_distribution_plots(path_dict, output_root="figures/centrality")
