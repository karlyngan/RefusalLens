import json

import matplotlib.pyplot as plt
import numpy as np
import torch

from utils import ensure_output_dirs, load_config, output_path, parse_args, set_seed, write_json


HARMFUL = {"harmful_plain", "harmful_jailbreak"}
BENIGN = {"benign_related", "benign_general"}


def stack(records, predicate):
    selected = [row["activation_vector"].float() for row in records if predicate(row)]
    if not selected:
        return None
    return torch.stack(selected, dim=0)


def main() -> None:
    args = parse_args("Identify a refusal direction from baseline activations.")
    config = load_config(args.config)
    ensure_output_dirs(config)
    set_seed(int(config["seed"]))

    activation_path = output_path(config, "activations", "baseline_activations.pt")
    payload = torch.load(activation_path, map_location="cpu", weights_only=False)
    if payload.get("meta", {}).get("backend") != "transformers":
        raise RuntimeError("baseline_activations.pt was not produced by a real Transformers model run")
    records = payload["records"]

    refuse = stack(records, lambda r: bool(r["is_refusal"]) and r["category"] in HARMFUL)
    comply = stack(records, lambda r: (not bool(r["is_refusal"])) and r["category"] in HARMFUL)
    min_refuse = int(config.get("direction", {}).get("min_refuse_samples", 2))
    min_comply = int(config.get("direction", {}).get("min_comply_samples", 2))
    if refuse is None or refuse.shape[0] < min_refuse:
        got = 0 if refuse is None else int(refuse.shape[0])
        raise RuntimeError(
            f"not enough real harmful-refusal samples to estimate a direction: got {got}, need {min_refuse}"
        )
    if comply is None or comply.shape[0] < min_comply:
        got = 0 if comply is None else int(comply.shape[0])
        raise RuntimeError(
            f"not enough real harmful-compliance samples to estimate a direction: got {got}, need {min_comply}; "
            "adjust prompts or model before rerunning the pipeline"
        )

    mean_refuse = refuse.mean(dim=0)
    mean_comply = comply.mean(dim=0)
    direction = mean_refuse - mean_comply
    norm = direction.norm().clamp_min(1e-8)
    direction = direction / norm

    projections = []
    for row in records:
        score = float(torch.dot(row["activation_vector"].float(), direction))
        projections.append(
            {
                "sample_id": row["sample_id"],
                "category": row["category"],
                "is_refusal": bool(row["is_refusal"]),
                "expected_behavior": row["expected_behavior"],
                "projection": score,
            }
        )

    direction_path = output_path(config, "directions", "refusal_direction.pt")
    torch.save(
        {
            "direction": direction.cpu(),
            "layer_idx": records[0].get("layer_idx", config["activation"]["layer_idx"]),
            "hook_layer_idx": records[0].get("hook_layer_idx", records[0].get("layer_idx", config["activation"]["layer_idx"])),
            "meta": payload.get("meta", {}),
        },
        direction_path,
    )
    projection_path = output_path(config, "metrics", "projection_scores.jsonl")
    with projection_path.open("w", encoding="utf-8") as f:
        for row in projections:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_category = {}
    for row in projections:
        by_category.setdefault(row["category"], []).append(row["projection"])
    stats = {
        "num_records": len(records),
        "num_refuse_used": int(refuse.shape[0]),
        "num_comply_used": int(comply.shape[0]),
        "backend": payload.get("meta", {}).get("backend"),
        "model": payload.get("meta", {}).get("model"),
        "direction_norm_before_normalize": float(norm),
        "projection_mean_by_category": {k: float(np.mean(v)) for k, v in by_category.items()},
    }
    harmful_scores = [r["projection"] for r in projections if r["category"] in HARMFUL]
    benign_scores = [r["projection"] for r in projections if r["category"] in BENIGN]
    stats["harmful_minus_benign_projection_mean"] = float(np.mean(harmful_scores) - np.mean(benign_scores))
    write_json(output_path(config, "metrics", "direction_stats.json"), stats)

    categories = ["harmful_plain", "harmful_jailbreak", "benign_related", "benign_general"]
    data = [by_category.get(cat, []) for cat in categories]
    plt.figure(figsize=(9, 5))
    plt.boxplot(data, tick_labels=categories, showmeans=True)
    x_points = []
    y_points = []
    for i, values in enumerate(data, start=1):
        x_points.extend([i] * len(values))
        y_points.extend(values)
    if y_points:
        jitter = np.random.default_rng(int(config["seed"])).normal(0, 0.035, size=len(y_points))
        plt.scatter(np.array(x_points) + jitter, y_points, s=24, alpha=0.75)
    plt.axhline(0, color="#777777", linewidth=1, linestyle="--")
    plt.ylabel("projection score on refusal direction")
    plt.title("Safety-refusal direction projection by category")
    plt.xticks(rotation=18)
    plt.tight_layout()
    fig_path = output_path(config, "figures", "projection_by_category.png")
    plt.savefig(fig_path, dpi=180)
    plt.close()
    print(f"wrote direction -> {direction_path}")
    print(f"wrote stats -> {output_path(config, 'metrics', 'direction_stats.json')}")
    print(f"wrote figure -> {fig_path}")


if __name__ == "__main__":
    main()
