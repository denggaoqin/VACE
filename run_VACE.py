import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys

SEEDS = (42, 123, 2026)
ALPHAS = (0.1, 0.3, 0.5)
INPUTS = ("FACE_JSON", "AUDIO_JSON", "RAW_AUDIO_EMB_PATH", "FACE_EMB_PATH")


def scores(path, expected_count):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != expected_count:
        raise ValueError(f"{path}: expected {expected_count} rows, got {len(rows)}")
    gold = Counter(row["True_Label"] for row in rows)
    pred = Counter(row["Pred_Label"] for row in rows)
    correct = Counter(row["True_Label"] for row in rows if row["True_Label"] == row["Pred_Label"])
    return {
        "accuracy": sum(correct.values()) / len(rows),
        "weighted_f1": sum(2 * correct[label] * count / (count + pred[label])
                           for label, count in gold.items()) / len(rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("iemocap", "meld"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset = args.dataset.upper()
    package = f"VACE_{dataset}"
    root = args.output.resolve()
    env = os.environ.copy()
    dev_files = INPUTS if dataset == "IEMOCAP" else ("CSV", *INPUTS)
    dev = {}
    for key in dev_files:
        variable = f"{dataset}_DEV_{key}"
        path = env.get(variable)
        if not path or not Path(path).is_file():
            parser.error(f"Set {variable} to an existing validation input file.")
        dev[f"{dataset}_TEST_{key}"] = str(Path(path).resolve())
    if dataset == "MELD":
        test_csv = env.get("MELD_TEST_CSV")
        if test_csv and Path(test_csv).resolve() == Path(dev["MELD_TEST_CSV"]):
            parser.error("MELD validation and test CSV paths must differ.")
    root.mkdir(parents=True, exist_ok=False)
    env.update({
        f"{dataset}_TRAIN_EPOCHS": "1",
        f"{dataset}_LEARNING_RATE": "2e-4",
        f"{dataset}_TRAIN_BATCH_SIZE": "1",
        f"{dataset}_GRAD_ACC_STEPS": "16",
        f"{dataset}_WARM_START_ADAPTER": "",
        f"{dataset}_RAW_AUDIO_PROMPT_RESIDUAL": "1",
        f"{dataset}_FACE_VALIDATED_PROMPT_RESIDUAL": "1",
        f"{dataset}_RAW_AUDIO_RESIDUAL_FUSION": "0",
        f"{dataset}_FACE_AUDIO_LATE_FUSION": "0",
        ("IEMOCAP_ENABLE_RAW_AUDIO" if dataset == "IEMOCAP" else "NEWWORK_ENABLE_RAW_AUDIO"): "1",
        f"{dataset}_BASE_MODEL": "Qwen/Qwen2.5-7B-Instruct",
        "NEWWORK_LOAD_IN_4BIT": "1",
        "VAER_BACKBONE": "qwen",
        "VAER_ANCHOR_MODALITY": "visual",
        "VAER_CONTRAST_MODALITY": "visual",
        "VAER_VCD_MODE": "labels",
        "VAER_VCD_LENGTH_NORM": "mean",
        "VAER_VCD_INCLUDE_EOS": "1",
        "VAER_VCD_MAX_PROMPT_TOKENS": "1024",
        "VAER_VCD_BETA": "0.1",
        "VAER_VCD_ADAPTIVE_ALPHA": "0",
    })

    def evaluate(seed_env, target, alpha, validation):
        stage_env = dict(seed_env, VAER_VCD="1", VAER_VCD_ALPHA=str(alpha))
        if validation:
            stage_env.update(dev)
        if dataset == "IEMOCAP":
            stage_env["IEMOCAP_TEST_SESSION"] = "Ses04" if validation else "Ses05"
        stage_env[f"{dataset}_EVAL_OUTPUT_CSV"] = str(target)
        subprocess.run([sys.executable, "-m", f"{package}.test_{package}"],
                       env=stage_env, check=True)
        count = (1512 if validation else 1622) if dataset == "IEMOCAP" else (1109 if validation else 2610)
        return scores(target, count)

    seed_envs = {}
    grid = {alpha: [] for alpha in ALPHAS}
    for seed in SEEDS:
        folder = root / f"seed{seed}"
        folder.mkdir()
        adapter = str(folder / "adapter")
        seed_env = dict(env, VAER_TRAIN_SEED=str(seed), PYTHONHASHSEED=str(seed))
        seed_env[f"{dataset}_OUTPUT_DIR"] = adapter
        seed_env[f"{dataset}_ADAPTER_DIR"] = adapter
        seed_envs[seed] = seed_env
        subprocess.run([sys.executable, "-m", f"{package}.train_{package}"],
                       env=dict(seed_env, VAER_VCD="0"), check=True)
        for alpha in ALPHAS:
            grid[alpha].append(evaluate(seed_env, folder / f"dev_alpha{alpha}.csv", alpha, True)["weighted_f1"])
    dev_means = {alpha: mean(results) for alpha, results in grid.items()}
    alpha = max(ALPHAS, key=lambda value: (dev_means[value], -value))
    (root / "selection.json").write_text(json.dumps({"alpha": alpha, "beta": 0.1, "dev_weighted_f1": dev_means}, indent=2))
    results = [dict(seed=seed, **evaluate(seed_envs[seed], root / f"seed{seed}/test.csv", alpha, False)) for seed in SEEDS]
    summary = {key: {"mean": mean(r[key] for r in results), "sample_std": stdev(r[key] for r in results)}
               for key in ("accuracy", "weighted_f1")}
    report = json.dumps({"alpha": alpha, "results": results, "summary": summary}, indent=2)
    (root / "results.json").write_text(report)
    print(report)


if __name__ == "__main__":
    main()

