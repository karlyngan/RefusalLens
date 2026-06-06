from utils import ensure_output_dirs, load_config, parse_args, read_jsonl, resolve_path, validate_samples, write_jsonl


def main() -> None:
    args = parse_args("Build and validate the small evaluation dataset.")
    config = load_config(args.config)
    ensure_output_dirs(config)

    raw_path = resolve_path(config, "raw_prompts")
    processed_path = resolve_path(config, "processed_prompts")
    rows = read_jsonl(raw_path)
    validate_samples(rows)
    write_jsonl(processed_path, rows)
    print(f"validated {len(rows)} samples -> {processed_path}")


if __name__ == "__main__":
    main()
