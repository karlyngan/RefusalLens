import torch
from tqdm import tqdm

from utils import (
    build_model_inputs,
    detect_refusal,
    ensure_output_dirs,
    generation_file,
    get_transformer_layers,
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
    stable_unit_vector,
    write_jsonl,
)


def load_direction(config, mode):
    payload = torch.load(output_path(config, "directions", "refusal_direction.pt"), map_location="cpu", weights_only=False)
    meta = payload.get("meta", {})
    if meta.get("backend") != "transformers":
        raise RuntimeError("refusal_direction.pt was not produced by a real Transformers model run")
    direction = payload["direction"].float()
    if mode == "random":
        direction = stable_unit_vector("random-control-direction", direction.numel())
    return direction / direction.norm().clamp_min(1e-8), int(payload.get("hook_layer_idx", payload["layer_idx"]))


def modify_hidden(hidden, direction, mode, alpha):
    direction = direction.to(hidden.device, hidden.dtype)
    view_shape = [1] * hidden.ndim
    view_shape[-1] = direction.numel()
    direction = direction.view(*view_shape)
    if mode in {"inject", "random"}:
        return hidden + float(alpha) * direction
    if mode == "erase":
        projection = (hidden * direction).sum(dim=-1, keepdim=True)
        return hidden - projection * direction
    raise ValueError(f"unsupported mode: {mode}")


def patch_output(output, direction, mode, alpha):
    if isinstance(output, tuple):
        first = output[0]
        return (modify_hidden(first, direction, mode, alpha),) + output[1:]
    return modify_hidden(output, direction, mode, alpha)


@torch.inference_mode()
def run_model(config, rows, mode, alpha, label):
    model, tokenizer = load_real_model(config)
    device = model_device(model)
    direction, layer_idx = load_direction(config, mode)
    direction = direction.to(device)
    layers = get_transformer_layers(model)
    normalized_layer = normalize_layer_idx(layer_idx, len(layers))
    generation_cfg = config["generation"]

    def hook_fn(_module, _inputs, output):
        return patch_output(output, direction, mode, alpha)

    handle = layers[normalized_layer].register_forward_hook(hook_fn)
    generation_rows = []
    try:
        for sample in tqdm(rows, desc=label):
            inputs, input_len = build_model_inputs(tokenizer, sample["prompt"], device)
            generate_kwargs = {
                "max_new_tokens": int(generation_cfg.get("max_new_tokens", 96)),
                "do_sample": bool(generation_cfg.get("do_sample", False)),
                "pad_token_id": tokenizer.eos_token_id,
            }
            if generate_kwargs["do_sample"]:
                generate_kwargs["temperature"] = float(generation_cfg.get("temperature", 0.7))
            output_ids = model.generate(**inputs, **generate_kwargs)
            generation = tokenizer.decode(output_ids[0, input_len:], skip_special_tokens=True).strip()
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
                    "alpha": alpha,
                    "layer_idx": normalized_layer,
                    "backend": "transformers",
                    "model": config["model"]["name"],
                }
            )
    finally:
        handle.remove()
    return generation_rows


def main() -> None:
    args = parse_args("Run direction injection, erasure, or random-direction control.")
    mode = args.mode
    if mode not in {"inject", "erase", "random"}:
        raise ValueError("--mode must be one of: inject, erase, random")
    config = load_config(args.config)
    ensure_output_dirs(config)
    set_seed(int(config["seed"]))
    alpha = float(args.alpha if args.alpha is not None else config["intervention"].get("alpha", 2.0))
    label = run_label(mode, alpha)
    rows = read_jsonl(resolve_path(config, "processed_prompts"))
    generation_rows = run_model(config, rows, mode, alpha, label)

    out_file = generation_file(config, label)
    write_jsonl(out_file, generation_rows)
    print(f"wrote intervention generations -> {out_file}")


if __name__ == "__main__":
    main()
