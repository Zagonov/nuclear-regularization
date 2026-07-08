from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.datasets import build_dataloaders
from src.metrics import matrix_metrics
from src.trainer import Trainer
from src.utils.init_utils import set_random_seed
from src.utils.io_utils import ROOT_PATH
from src.utils.plots import (
    plot_ablation,
    plot_loss_curves,
    plot_singular_values,
    plot_stable_rank,
    save_csv,
    save_json,
)


def get_device(device_name):
    if device_name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return device_name


def make_dataset_config(config, overrides=None):
    dataset_config = OmegaConf.create(
        OmegaConf.to_container(config.datasets, resolve=True)
    )
    for key, value in (overrides or {}).items():
        dataset_config[key] = value
    return dataset_config


@torch.no_grad()
def target_matrix_metrics(target_matrix, eps=1e-12):
    matrix = target_matrix.detach().cpu()
    singular_values = torch.linalg.svdvals(matrix)
    frobenius_norm = torch.linalg.matrix_norm(matrix, ord="fro")
    spectral_norm = singular_values[0].clamp_min(eps)

    return {
        "target_stable_rank": (frobenius_norm**2 / spectral_norm**2).item(),
        "target_nuclear_norm": singular_values.sum().item(),
        "target_frobenius_norm": frobenius_norm.item(),
        "target_spectral_norm": singular_values[0].item(),
        "target_effective_rank": torch.linalg.matrix_rank(matrix).item(),
    }, singular_values.detach().cpu().tolist()


def save_target_files(target_matrix, output_dir, dataset_config, eps):
    metrics, singular_values = target_matrix_metrics(target_matrix, eps=eps)
    metrics.update(
        {
            "n_features": int(dataset_config.n_features),
            "target_rank": int(dataset_config.rank),
            "target_scale": float(dataset_config.target_scale),
            "seed": int(dataset_config.seed),
        }
    )

    matrix_rows = []
    for row_index, row in enumerate(target_matrix.detach().cpu().tolist()):
        for column_index, value in enumerate(row):
            matrix_rows.append(
                {
                    "row_index": row_index,
                    "column_index": column_index,
                    "value": float(value),
                }
            )

    singular_value_rows = [
        {"singular_index": index, "target_singular_value": value}
        for index, value in enumerate(singular_values, start=1)
    ]
    singular_value_json = {
        index: value for index, value in enumerate(singular_values, start=1)
    }

    save_csv([metrics], output_dir / "target_metrics.csv")
    save_json(metrics, output_dir / "target_metrics.json")
    save_csv(matrix_rows, output_dir / "target_matrix.csv")
    save_csv(singular_value_rows, output_dir / "target_singular_values.csv")
    save_json(singular_value_json, output_dir / "target_singular_values.json")


def run_experiment(
    config,
    lambda_reg,
    hidden_width,
    device,
    data_seed,
    dataset_overrides=None,
):
    set_random_seed(config.trainer.seed)
    dataset_config = make_dataset_config(config, dataset_overrides)

    dataloaders, target_matrix = build_dataloaders(
        dataset_config,
        config.dataloader,
        seed=data_seed,
    )
    model = instantiate(
        config.model,
        n_features=dataset_config.n_features,
        hidden_width=hidden_width,
    ).to(device)
    criterion = instantiate(config.loss_function)
    optimizer = instantiate(config.optimizer, params=model.parameters())

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        dataloaders=dataloaders,
        device=device,
        total_steps=config.trainer.total_steps,
        eval_step=config.trainer.eval_step,
    )
    history = trainer.train(lambda_reg=lambda_reg)

    final_metrics = history[-1].copy()
    final_metrics.update(
        matrix_metrics(model, target_matrix.to(device), eps=float(config.metrics.eps))
    )
    target_metrics, _ = target_matrix_metrics(
        target_matrix,
        eps=float(config.metrics.eps),
    )
    final_metrics.update(target_metrics)
    final_metrics["lambda"] = float(lambda_reg)
    final_metrics["hidden_width"] = int(hidden_width)
    final_metrics["target_rank"] = int(dataset_config.rank)
    final_metrics["noise_std"] = float(dataset_config.noise_std)
    final_metrics["n_train"] = int(dataset_config.n_train)
    final_metrics["n_test"] = int(dataset_config.n_test)

    singular_values = final_metrics.pop("singular_values")
    return final_metrics, history, singular_values, target_matrix.detach().cpu()


def run_metadata(metrics, run_type, ablation_name=None, ablation_value=None):
    return {
        "run_type": run_type,
        "ablation_name": ablation_name or "",
        "ablation_value": "" if ablation_value is None else ablation_value,
        "lambda": metrics["lambda"],
        "hidden_width": metrics["hidden_width"],
        "target_rank": metrics["target_rank"],
        "noise_std": metrics["noise_std"],
        "n_train": metrics["n_train"],
        "n_test": metrics["n_test"],
    }


def add_history_rows(rows, history, metadata):
    for row in history:
        current = metadata.copy()
        current.update(row)
        rows.append(current)


def add_singular_value_rows(rows, singular_values, metadata):
    for index, value in enumerate(singular_values, start=1):
        current = metadata.copy()
        current["singular_index"] = index
        current["singular_value"] = value
        rows.append(current)


def run_ablation(
    config,
    device,
    values,
    row_key,
    run_type,
    hidden_width=None,
    dataset_key=None,
):
    rows = []
    history_rows = []
    singular_value_rows = []
    for value in values:
        for lambda_reg in config.ablation.lambdas:
            current_hidden_width = hidden_width or config.model.hidden_width
            if dataset_key is None:
                current_hidden_width = value
            metrics, history, singular_values, _ = run_experiment(
                config=config,
                lambda_reg=lambda_reg,
                hidden_width=current_hidden_width,
                device=device,
                data_seed=config.datasets.seed,
                dataset_overrides={dataset_key: value} if dataset_key else None,
            )
            metrics["run_type"] = run_type
            metrics["ablation_name"] = row_key
            metrics["ablation_value"] = value
            metrics[row_key] = value
            rows.append(metrics)
            metadata = run_metadata(
                metrics,
                run_type=run_type,
                ablation_name=row_key,
                ablation_value=value,
            )
            add_history_rows(history_rows, history, metadata)
            add_singular_value_rows(singular_value_rows, singular_values, metadata)
    return rows, history_rows, singular_value_rows


@hydra.main(version_base=None, config_path="src/configs", config_name="baseline")
def main(config):
    output_dir = ROOT_PATH / config.trainer.save_dir / config.writer.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, output_dir / "config.yaml")

    device = get_device(config.trainer.device)
    summary = []
    all_results = []
    all_history_rows = []
    all_singular_value_rows = []
    history_rows = []
    singular_value_rows = []
    histories = {}
    spectra = {}
    main_target_matrix = None

    for lambda_reg in config.lambdas:
        metrics, history, singular_values, target_matrix = run_experiment(
            config=config,
            lambda_reg=lambda_reg,
            hidden_width=config.model.hidden_width,
            device=device,
            data_seed=config.datasets.seed,
        )
        if main_target_matrix is None:
            main_target_matrix = target_matrix
        metrics["run_type"] = "lambda_sweep"
        metrics["ablation_name"] = ""
        metrics["ablation_value"] = ""
        summary.append(metrics)
        all_results.append(metrics)
        histories[float(lambda_reg)] = history
        spectra[float(lambda_reg)] = singular_values
        metadata = run_metadata(metrics, run_type="lambda_sweep")
        add_history_rows(history_rows, history, metadata)
        add_singular_value_rows(singular_value_rows, singular_values, metadata)
        add_history_rows(all_history_rows, history, metadata)
        add_singular_value_rows(all_singular_value_rows, singular_values, metadata)
        print(
            "lambda={:.5g} train={:.4f} test={:.4f} stable_rank={:.2f}".format(
                float(lambda_reg),
                metrics["train_data_loss"],
                metrics["test_data_loss"],
                metrics["stable_rank"],
            )
        )

    if main_target_matrix is not None:
        save_target_files(
            main_target_matrix,
            output_dir,
            config.datasets,
            eps=float(config.metrics.eps),
        )

    save_csv(summary, output_dir / "summary.csv")
    save_csv(history_rows, output_dir / "loss_history.csv")
    save_csv(singular_value_rows, output_dir / "singular_values.csv")
    save_json(spectra, output_dir / "singular_values.json")
    plot_loss_curves(histories, output_dir / "loss_curves.png")
    plot_stable_rank(summary, output_dir / "stable_rank_vs_lambda.png")
    plot_singular_values(spectra, output_dir / "singular_values.png")

    if config.ablation.enabled:
        ablation_rows, history_rows, singular_value_rows = run_ablation(
            config=config,
            device=device,
            values=config.ablation.hidden_widths,
            row_key="hidden_width",
            run_type="hidden_width_ablation",
        )
        all_results.extend(ablation_rows)
        all_history_rows.extend(history_rows)
        all_singular_value_rows.extend(singular_value_rows)
        save_csv(ablation_rows, output_dir / "ablation_hidden_width.csv")
        save_csv(history_rows, output_dir / "ablation_hidden_width_history.csv")
        save_csv(
            singular_value_rows,
            output_dir / "ablation_hidden_width_singular_values.csv",
        )
        plot_ablation(
            ablation_rows,
            output_dir / "ablation_hidden_width.png",
            x_key="hidden_width",
            x_label="hidden width m",
        )

        ablation_rows, history_rows, singular_value_rows = run_ablation(
            config=config,
            device=device,
            values=config.ablation.ranks,
            row_key="target_rank",
            run_type="rank_ablation",
            dataset_key="rank",
        )
        all_results.extend(ablation_rows)
        all_history_rows.extend(history_rows)
        all_singular_value_rows.extend(singular_value_rows)
        save_csv(ablation_rows, output_dir / "ablation_rank.csv")
        save_csv(history_rows, output_dir / "ablation_rank_history.csv")
        save_csv(singular_value_rows, output_dir / "ablation_rank_singular_values.csv")
        plot_ablation(
            ablation_rows,
            output_dir / "ablation_rank.png",
            x_key="target_rank",
            x_label="rank of W",
        )

        ablation_rows, history_rows, singular_value_rows = run_ablation(
            config=config,
            device=device,
            values=config.ablation.noise_levels,
            row_key="noise_std",
            run_type="noise_ablation",
            dataset_key="noise_std",
        )
        all_results.extend(ablation_rows)
        all_history_rows.extend(history_rows)
        all_singular_value_rows.extend(singular_value_rows)
        save_csv(ablation_rows, output_dir / "ablation_noise.csv")
        save_csv(history_rows, output_dir / "ablation_noise_history.csv")
        save_csv(singular_value_rows, output_dir / "ablation_noise_singular_values.csv")
        plot_ablation(
            ablation_rows,
            output_dir / "ablation_noise.png",
            x_key="noise_std",
            x_label="noise std",
        )

        ablation_rows, history_rows, singular_value_rows = run_ablation(
            config=config,
            device=device,
            values=config.ablation.train_sizes,
            row_key="n_train",
            run_type="train_size_ablation",
            dataset_key="n_train",
        )
        all_results.extend(ablation_rows)
        all_history_rows.extend(history_rows)
        all_singular_value_rows.extend(singular_value_rows)
        save_csv(ablation_rows, output_dir / "ablation_train_size.csv")
        save_csv(history_rows, output_dir / "ablation_train_size_history.csv")
        save_csv(
            singular_value_rows,
            output_dir / "ablation_train_size_singular_values.csv",
        )
        plot_ablation(
            ablation_rows,
            output_dir / "ablation_train_size.png",
            x_key="n_train",
            x_label="train size",
        )

    save_csv(all_results, output_dir / "all_results.csv")
    save_csv(all_history_rows, output_dir / "all_loss_history.csv")
    save_csv(all_singular_value_rows, output_dir / "all_singular_values.csv")


if __name__ == "__main__":
    main()
