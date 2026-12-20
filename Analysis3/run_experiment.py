"""CLI entry point: actor-free critic-guided search and continued training."""

import argparse
import copy
import os

import torch

from .experiment_config import (DATASETS, EXPERIMENTS, EXPERIMENT_ROOT, MODELS,
                                TEST_SAMPLES, TRAIN_START, VAL_SAMPLES)
from .experiment_utils import (check_resume_config, count_parameters,
                               create_dataloaders, create_experiment_dir,
                               get_device, load_checkpoint, load_json, save_json, set_seed)
from .models import create_model, initialize_from_pretraining
from .training_utils import evaluate_model, train_model


def find_experiment(name):
    for experiment in EXPERIMENTS:
        if experiment["run_name"] == name:
            return experiment
    raise ValueError(f"Unknown experiment {name!r}. Run with --list.")


def resolved_config(experiment):
    if experiment["dataset"] not in DATASETS or experiment["model"] not in MODELS:
        raise ValueError("Unknown dataset or Gaussian model in experiment configuration.")
    return {
        "run_name": experiment["run_name"],
        "dataset_name": experiment["dataset"],
        "dataset": copy.deepcopy(DATASETS[experiment["dataset"]]),
        "model_name": experiment["model"],
        "model": copy.deepcopy(MODELS[experiment["model"]]),
        "train_samples": experiment["train_samples"],
        "split": {"val_start": 0, "val_samples": VAL_SAMPLES,
                  "test_start": VAL_SAMPLES, "test_samples": TEST_SAMPLES,
                  "train_start": TRAIN_START},
        "input_normalization": experiment["input_normalization"],
        "pretraining": copy.deepcopy(experiment["pretraining"]),
        "search": copy.deepcopy(experiment["search"]),
        "training": copy.deepcopy(experiment["training"]),
    }


def run_experiment(experiment, test=False):
    config = resolved_config(experiment)
    name = config["run_name"]
    output = create_experiment_dir(name, EXPERIMENT_ROOT)
    path = os.path.join(output, "config.json")
    last = os.path.join(output, "last_model.pt")
    best = os.path.join(output, "best_model.pt")
    if os.path.exists(path):
        check_resume_config(load_json(path), config)
    else:
        save_json(config, path)
    settings = dict(config["training"])
    settings["std_pretrained"] = bool(
        config["pretraining"].get("mode") == "full"
        and not config["pretraining"].get("allow_mean_only", False)
    )
    set_seed(settings["seed"])
    device = get_device()
    train_loader, val_loader, test_loader = create_dataloaders(
        config["dataset"]["file_path"], config["train_samples"], settings["batch_size"],
        VAL_SAMPLES, TEST_SAMPLES, TRAIN_START)
    model = create_model(config["model"]).to(device)
    print(f"\nExperiment {name} | device: {device}")
    if not os.path.exists(last):
        report = initialize_from_pretraining(model, config["pretraining"])
        print(f"Pretraining: {report}")
        if config["search"]["uncertainty_beta"] and not report["std_pretrained"]:
            print("Gaussian std head is NOT pretrained; sigma guidance begins after "
                  "the warmup epochs (and is still an empirical heuristic).")
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("No trainable value model parameters; set pretraining.freeze=False.")
    optimizer = torch.optim.Adam(params, lr=settings["lr"])
    total, trainable = count_parameters(model)
    print(f"Value function: {total:,} parameters ({trainable:,} trainable)")
    first_epoch, best_score = 1, float("inf")
    if os.path.exists(last):
        checkpoint = load_checkpoint(last, model, optimizer, device)
        first_epoch = int(checkpoint["epoch"]) + 1
        best_score = float(checkpoint.get("best_val_gap_percent", float("inf")))
        print(f"Resuming value training at epoch {first_epoch}.")
    if first_epoch <= settings["epochs"]:
        train_model(model, train_loader, val_loader, optimizer, settings["epochs"],
                    output, device, config["input_normalization"], config["search"],
                    settings, start_epoch=first_epoch, best_val_gap=best_score,
                    config=config)
    if test:
        if not os.path.exists(best):
            raise FileNotFoundError(f"No trained checkpoint at {best}")
        best_checkpoint = load_checkpoint(best, model, None, device)
        metrics = evaluate_model(model, test_loader, device,
                                 config["input_normalization"], config["search"], settings,
                                 epoch=int(best_checkpoint["epoch"]))
        save_json(metrics, os.path.join(output, "test_metrics.json"))
        print("Test results:", metrics)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=str)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.list:
        for experiment in EXPERIMENTS:
            print(experiment["run_name"])
        return
    if args.run:
        run_experiment(find_experiment(args.run), test=args.test)
    else:
        parser.error("Specify --run NAME or --list (avoid accidentally training every model).")


if __name__ == "__main__":
    main()
