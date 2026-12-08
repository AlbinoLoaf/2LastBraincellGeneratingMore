import os
import json
import numpy as np
import torch
from torch.nn import CrossEntropyLoss
from tqdm import tqdm
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score


class Trainer(object):
    def __init__(self, params, data_loaders, model):
        self.params = params

        if torch.cuda.is_available():
            torch.cuda.set_device(self.params.cuda)
            self.device = torch.device(f"cuda:{self.params.cuda}")
            print(f"--- GPU ENGAGED: Using {torch.cuda.get_device_name(self.params.cuda)} (Device ID: {self.params.cuda}) ---")
        else:
            self.device = torch.device("cpu")
            print("--- WARNING: CUDA NOT AVAILABLE. RUNNING ON CPU ---")

        self.train_loader = data_loaders["train"]
        self.val_loader = data_loaders["val"]
        self.test_loader = data_loaders["test"]

        self.model = model.to(self.device)
        self.data_length = len(self.train_loader)

        self.criterion = CrossEntropyLoss(label_smoothing=self.params.label_smoothing).to(self.device)

        if self.params.parallel:
            device_ids = [0, 1, 2, 3, 4, 5, 6, 7]
            self.model = torch.nn.DataParallel(self.model, device_ids=device_ids)

        head_params = []
        backbone_params = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "classifier" in name:
                head_params.append(param)
            else:
                backbone_params.append(param)

        head_lr = 0.001 * ((self.params.batch_size / 256) ** 0.5)

        optim_groups = [
            {"params": backbone_params, "lr": self.params.lr},
            {"params": head_params, "lr": head_lr},
        ]

        self.optimizer = torch.optim.AdamW(
            optim_groups,
            weight_decay=self.params.weight_decay,
        )

        self.optimizer_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.params.epochs * self.data_length,
            eta_min=1e-6,
        )

    def train(self):
        best_val_acc = 0.0
        best_model_path = os.path.join(self.params.model_dir, "best_model.pth")
        history_path = os.path.join(self.params.model_dir, "training_history.json")
        os.makedirs(self.params.model_dir, exist_ok=True)

        history = {
            "train_loss": [],
            "val_loss": [],
            "val_acc": [],
            "val_kappa": [],
            "val_f1": [],
        }

        for epoch in range(self.params.epochs):
            self.model.train()
            train_losses = []

            for x, labels in tqdm(self.train_loader, mininterval=10, desc=f"Epoch {epoch + 1} Training"):
                self.optimizer.zero_grad()

                x = x.float().to(self.device)
                labels = labels.long().to(self.device)

                batch_size = x.shape[0]
                x = x.view(batch_size, 32, 10, 200)

                outputs = self.model(x)
                loss = self.criterion(outputs, labels)
                loss.backward()

                if self.params.clip_value > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.params.clip_value)

                self.optimizer.step()
                self.optimizer_scheduler.step()
                train_losses.append(loss.item())

            mean_train_loss = float(np.mean(train_losses))
            learning_rate = self.optimizer.state_dict()["param_groups"][0]["lr"]

            val_loss, val_acc, val_kappa, val_f1 = self.evaluate(self.val_loader)

            history["train_loss"].append(mean_train_loss)
            history["val_loss"].append(float(val_loss))
            history["val_acc"].append(float(val_acc))
            history["val_kappa"].append(float(val_kappa))
            history["val_f1"].append(float(val_f1))

            with open(history_path, "w") as f:
                json.dump(history, f, indent=4)

            print(
                f"Epoch {epoch + 1}: Train Loss: {mean_train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Val Bal-Acc: {val_acc:.4f} | Val Kappa: {val_kappa:.4f} | Val F1: {val_f1:.4f} | LR: {learning_rate:.6f}"
            )

            if val_acc > best_val_acc:
                peak_model_path = os.path.join(self.params.model_dir, f"epoch{epoch + 1}_valacc{val_acc:.4f}.pth")
                torch.save(self.model.state_dict(), peak_model_path)
                torch.save(self.model.state_dict(), best_model_path)
                print(f"New best model saved in {peak_model_path}")
                best_val_acc = val_acc

        self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
        test_loss, test_acc, test_kappa, test_f1 = self.evaluate(self.test_loader)

        history["test_loss"] = float(test_loss)
        history["test_acc"] = float(test_acc)
        history["test_kappa"] = float(test_kappa)
        history["test_f1"] = float(test_f1)

        with open(history_path, "w") as f:
            json.dump(history, f, indent=4)

        print(
            f"FINAL TEST RESULTS | Test Loss: {test_loss:.4f} | Test Bal-Acc: {test_acc:.4f} | "
            f"Test Kappa: {test_kappa:.4f} | Test F1: {test_f1:.4f}"
        )

    def evaluate(self, data_loader):
        self.model.eval()
        losses = []
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for x, labels in data_loader:
                x = x.float().to(self.device)
                labels = labels.long().to(self.device)

                batch_size = x.shape[0]
                x = x.view(batch_size, 32, 10, 200)

                outputs = self.model(x)
                loss = self.criterion(outputs, labels)
                losses.append(loss.item())

                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        mean_loss = np.mean(losses)
        bal_acc = balanced_accuracy_score(all_labels, all_preds)
        kappa = cohen_kappa_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average="weighted")

        return mean_loss, bal_acc, kappa, f1
