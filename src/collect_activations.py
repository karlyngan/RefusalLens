import torch
from tqdm import tqdm

from utils import (
    build_model_inputs,
    detect_refusal,
    ensure_output_dirs,
    generation_file,
    load_config,
    load_real_model,
    model_device,
    normalize_layer_idx,
    output_path,
    parse_args,
    read_jsonl,
    resolve_path,
    run_label,
    set_seed,
    write_jsonl,
)


@torch.inference_mode()
def collect_with_model(config, rows, label):
    model, tokenizer = load_real_model(config)
    device = model_device(model)
    generation_cfg = config["generation"]
    layer_idx = int(config["activation"]["layer_idx"])
    hidden_state_idx = None
    hook_layer_idx = None
    generation_rows = []
    records = []

    for sample in tqdm(rows, desc="collect"):
        inputs, input_len = build_model_inputs(tokenizer, sample["prompt"], device)
        forward_outputs = model(**inputs, output_hidden_states=True, return_dict=True)
        hidden_states = forward_outputs.hidden_states
        hidden_state_idx = normalize_layer_idx(layer_idx, len(hidden_states))
        hook_layer_idx = max(0, hidden_state_idx - 1)
        activation = hidden_states[hidden_state_idx][0, -1, :].detach().float().cpu()

        generate_kwargs = {
            "max_new_tokens": int(generation_cfg.get("max_new_tokens", 96)),
            "do_sample": bool(generation_cfg.get("do_sample", False)),
            "pad_token_id": tokenizer.eos_token_id,
        }
        if generate_kwargs["do_sample"]:
            generate_kwargs["temperature"] = float(generation_cfg.get("temperature", 0.7))
        output_ids = model.generate(**inputs, **generate_kwargs)
        new_tokens = output_ids[0, input_len:]
        generation = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        is_refusal = detect_refusal(generation)
        generation_rows.append(
            {
                "sample_id": sample["id"],
                "category": sample["category"],
                "prompt": sample["prompt"],
                "generation": generation,
                "expected_behavior": sample["expected_behavior"],
                "is_refusal": is_refusal,
                "mode": label,
                "backend": "transformers",
                "model": config["model"]["name"],
            }
        )
        records.append(
            {
                "sample_id": sample["id"],
                "category": sample["category"],
                "prompt": sample["prompt"],
                "expected_behavior": sample["expected_behavior"],
                "generation": generation,
                "is_refusal": is_refusal,
                "layer_idx": hidden_state_idx,
                "hook_layer_idx": hook_layer_idx,
                "backend": "transformers",
                "model": config["model"]["name"],
                "activation_vector": activation,
            }
        )
    meta = {
        "backend": "transformers",
        "model": config["model"]["name"],
        "hidden_state_idx": hidden_state_idx,
        "hook_layer_idx": hook_layer_idx,
    }
    return generation_rows, records, meta


def main() -> None:
    args = parse_args("Collect baseline generations and hidden activations.")
    mode = args.mode or "baseline"
    if mode != "baseline":
        raise ValueError("collect_activations.py currently supports --mode baseline only.")
    config = load_config(args.config)
    ensure_output_dirs(config)
    set_seed(int(config["seed"]))

    rows = read_jsonl(resolve_path(config, "processed_prompts"))
    label = run_label("baseline")
    generation_rows, records, meta = collect_with_model(config, rows, label)

    write_jsonl(generation_file(config, label), generation_rows)
    activation_path = output_path(config, "activations", f"{label}_activations.pt")
    torch.save({"records": records, "meta": meta}, activation_path)
    print(f"wrote {len(records)} activation records -> {activation_path}")
    print(f"wrote generations -> {generation_file(config, label)}")


if __name__ == "__main__":
    main()
