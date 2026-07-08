import csv
import json

import matplotlib.pyplot as plt


def lambda_label(value):
    return "0" if float(value) == 0.0 else f"{float(value):.0e}"


def lambda_axis(values):
    positives = [float(value) for value in values if float(value) > 0]
    zero_position = min(positives) / 10 if positives else 1.0
    return [float(value) if float(value) > 0 else zero_position for value in values]


def save_csv(rows, path):
    if not rows:
        return

    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_json(data, path):
    serializable = {str(key): value for key, value in data.items()}
    with path.open("w") as file:
        json.dump(serializable, file, indent=2)


def plot_loss_curves(histories, path):
    plt.figure(figsize=(8, 5))
    for lambda_reg, history in histories.items():
        steps = [row["step"] for row in history]
        train_loss = [row["train_data_loss"] for row in history]
        test_loss = [row["test_data_loss"] for row in history]
        label = f"lambda={lambda_label(lambda_reg)}"
        plt.plot(steps, train_loss, linestyle="--", label=f"train, {label}")
        plt.plot(steps, test_loss, label=f"test, {label}")

    plt.xlabel("step")
    plt.ylabel("data loss")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_stable_rank(rows, path):
    lambdas = [row["lambda"] for row in rows]
    x_values = lambda_axis(lambdas)

    plt.figure(figsize=(7, 5))
    plt.semilogx(x_values, [row["stable_rank"] for row in rows], marker="o")
    plt.xticks(x_values, [lambda_label(value) for value in lambdas])
    plt.xlabel("lambda")
    plt.ylabel("stable rank of BA")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_singular_values(spectra, path):
    plt.figure(figsize=(8, 5))
    for lambda_reg, values in spectra.items():
        indices = range(1, len(values) + 1)
        values = [max(float(value), 1e-12) for value in values]
        plt.plot(indices, values, marker="o", label=f"lambda={lambda_label(lambda_reg)}")

    plt.yscale("log")
    plt.xlabel("singular value index")
    plt.ylabel("singular value")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_ablation(rows, path, x_key, x_label):
    lambdas = sorted({row["lambda"] for row in rows})
    plt.figure(figsize=(7, 5))

    for lambda_reg in lambdas:
        current = [row for row in rows if row["lambda"] == lambda_reg]
        current = sorted(current, key=lambda row: row[x_key])
        plt.plot(
            [row[x_key] for row in current],
            [row["stable_rank"] for row in current],
            marker="o",
            label=f"lambda={lambda_label(lambda_reg)}",
        )

    plt.xlabel(x_label)
    plt.ylabel("stable rank of BA")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
