from itertools import cycle

import torch
from tqdm.auto import tqdm


class Trainer:
    def __init__(
        self,
        model,
        criterion,
        optimizer,
        dataloaders,
        device,
        total_steps,
        eval_step,
    ):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.dataloaders = dataloaders
        self.device = device
        self.total_steps = total_steps
        self.eval_step = eval_step

    def train(self, lambda_reg):
        history = []
        train_batches = cycle(self.dataloaders["train"])

        for step in tqdm(range(1, self.total_steps + 1), desc="train", leave=False):
            self.model.train()
            batch = self._move_batch(next(train_batches))

            self.optimizer.zero_grad()
            batch.update(self.model(**batch))
            losses = self.criterion(
                **batch,
                model=self.model,
                lambda_reg=lambda_reg,
            )
            losses["loss"].backward()
            self.optimizer.step()

            if step == 1 or step % self.eval_step == 0 or step == self.total_steps:
                history.append(self.evaluate(step, lambda_reg))

        return history

    @torch.no_grad()
    def evaluate(self, step, lambda_reg):
        self.model.eval()
        reg_loss = self.model.frobenius_penalty().item()
        logs = {
            "step": step,
            "reg_loss": reg_loss,
            "lambda_reg": float(lambda_reg),
        }

        for part, dataloader in self.dataloaders.items():
            data_loss = self._data_loss(dataloader)
            logs[f"{part}_data_loss"] = data_loss
            logs[f"{part}_objective"] = data_loss + float(lambda_reg) * reg_loss

        return logs

    @torch.no_grad()
    def _data_loss(self, dataloader):
        total_loss = 0.0
        total_count = 0

        for batch in dataloader:
            batch = self._move_batch(batch)
            prediction = self.model(**batch)["prediction"]
            loss = torch.sum((prediction - batch["target"]) ** 2, dim=1)
            total_loss += loss.sum().item()
            total_count += batch["target"].shape[0]

        return total_loss / total_count

    def _move_batch(self, batch):
        return {name: value.to(self.device) for name, value in batch.items()}
