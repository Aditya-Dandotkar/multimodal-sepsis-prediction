"""CPU training with fixed Set A splits. Run from the repository root."""
import argparse
import copy
import csv
import hashlib
import json
import random
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from ml.training.clinical_data import ClinicalDataConfig, ClinicalDataManager
from ml.training.train_icu import ClinicalSepsisModel, load_clinical_model
from ml.preprocessing.pipeline import UnifiedPreprocessingPipeline

ROOT = Path("artifacts/models/clinical_lstm")
SPLIT = "7b5a0fd2b4d491748eec918c16d99876e1fd1aa77d139864be17be155c5cb86e"


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def cache(loader, directory, name, expected):
    """Keep only padded tensors on local disk during this process."""
    files = []
    digest = hashlib.sha256()
    hours = positives = patients = 0
    for i, batch in enumerate(loader, 1):
        x, y, mask, lengths = [
            batch[k].detach().cpu().contiguous()
            for k in ("features", "labels", "valid_mask", "lengths")
        ]
        valid = torch.arange(x.size(1))[None, :] < lengths[:, None]
        if (x.size(-1) != 116 or mask.dtype != torch.bool
                or not torch.equal(valid, mask) or not torch.isfinite(x).all()):
            raise ValueError("Invalid features or padding mask")
        targets = y[mask].float()
        if not ((targets == 0) | (targets == 1)).all():
            raise ValueError("Invalid labels")
        patients += x.size(0)
        hours += targets.numel()
        positives += int(targets.sum())
        tensors = (x, targets, mask, lengths)
        for t in tensors:
            digest.update(str((t.dtype, tuple(t.shape))).encode())
            digest.update(t.numpy().tobytes())
        path = directory / f"{name}_{i}.pt"
        save(tensors, path)
        files.append(path)
        if i % 100 == 0 or i == len(loader):
            print(f"Cache {name} {i}/{len(loader)} | {hours:,} hours", flush=True)
    if (patients, hours, positives) != expected:
        raise ValueError(f"{name} coverage mismatch: {(patients, hours, positives)} vs {expected}")
    return files, digest.hexdigest()


def epoch(model, paths, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = count = 0
    scores, labels = [], []
    with torch.set_grad_enabled(training):
        for i, path in enumerate(paths, 1):
            x, y, mask, lengths = read(path)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x, lengths)[mask]
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            total += loss.item() * y.numel()
            count += y.numel()
            scores.append(logits.detach())
            labels.append(y)
            if i % 100 == 0 or i == len(paths):
                print(f"Batch {i}/{len(paths)} | weighted loss {total/count:.5f}", flush=True)
    s, y = torch.cat(scores).numpy(), torch.cat(labels).numpy()
    return dict(loss=total/count, auroc=float(roc_auc_score(y, s)),
                ap=float(average_precision_score(y, s)))


def reports(out, history):
    with (out / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, metric, title in zip(axes, ["loss", "auroc", "ap"],
                                 ["Weighted loss", "AUROC", "Average precision"]):
        for split, label in [("train", "Training (online)"), ("val", "Validation")]:
            ax.plot([r["epoch"] for r in history], [r[split+"_"+metric] for r in history],
                    marker="o", label=label)
        ax.set(title=title, xlabel="Epoch")
        ax.grid(alpha=.2)
    axes[0].legend()
    fig.savefig(out / "learning_curves.png", dpi=180)
    plt.close(fig)


def run(args):
    dev = not args.full
    limit = 2 if dev else 20
    out = ROOT / ("development" if dev else "full")
    latest = out / "latest.pt"
    best_path = out / "best_clinical_model.pt"
    if args.resume and not latest.is_file():
        raise FileNotFoundError("No completed epoch to resume in this mode")
    if not args.resume and out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Existing run in {out}. Use --resume or move the folder first.")
    torch.set_num_threads(args.threads)
    print("Mode:", out.name, "| CPU threads:", args.threads)
    state = read(latest) if args.resume else None
    if state and (state["development_run"] != dev or state["fingerprint"] != SPLIT):
        raise RuntimeError("Incompatible checkpoint")
    manager = ClinicalDataManager(ClinicalDataConfig(
        development_mode=dev, batch_size=16, seed=42, verify_file_hashes=True
    )).prepare()
    if manager.manifest_fingerprint != SPLIT:
        raise RuntimeError("Unexpected split manifest")
    cfg = replace(manager.training_config, epochs=limit, learning_rate=0.001)
    names = list(manager.pipeline.get_clinical_feature_names())
    weight = float(manager.positive_weight.item())
    print("Features:", len(names), "| Weight:", weight)
    if len(names) != 116 or (cfg.max_patients is not None) != dev:
        raise RuntimeError("Invalid feature count or development flag")
    model = ClinicalSepsisModel(input_dim=116, config=cfg).cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                  weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=1, threshold=0.0)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([weight]))
    history, best, stale = [], None, 0
    ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT, prefix="cache_") as temp:
        torch.manual_seed(42)
        train, train_hash = cache(manager.train_loader, Path(temp), "train",
            (256, 9794, 220) if dev else (14235, 552665, 11999))
        val, val_hash = cache(manager.validation_loader, Path(temp), "validation",
            (64, 2435, 57) if dev else (3050, 118499, 2563))
        # JSON converts Path values into strings for weights_only checkpoint loading.
        meta = dict(architecture="ClinicalSepsisModel", input_dim=116,
                    dataset="PhysioNet2019_SetA", development_run=dev,
                    config=json.loads(json.dumps(asdict(cfg), default=str)),
                    fingerprint=SPLIT, feature_names=names, positive_weight=weight,
                    cache_hashes=[train_hash, val_hash], threads=args.threads)
        out.mkdir(parents=True, exist_ok=True)
        prep = out / "preprocessing"
        if state:
            if any(state[k] != v for k, v in meta.items()):
                raise RuntimeError("Resume blocked: configuration or processed data changed")
            model.load_state_dict(state["model_state_dict"])
            optimizer.load_state_dict(state["optimizer_state_dict"])
            scheduler.load_state_dict(state["scheduler"])
            history, best, stale = state["history"], state["best"], state["stale"]
            torch.set_rng_state(state["rng"])
            print("Restored completed epoch", len(history))
        else:
            manager.pipeline.save(prep)
        restored = UnifiedPreprocessingPipeline.load(prep)
        raw = manager.validation[0]["features"]
        sample = restored.prepare_clinical_inference(raw)
        torch.testing.assert_close(sample["features"],
            manager.pipeline.prepare_clinical_inference(raw)["features"])
        if list(restored.get_clinical_feature_names()) != names:
            raise RuntimeError("Saved feature order changed")
        for number in range(len(history)+1, limit+1):
            if stale >= 4:
                break
            start = time.monotonic()
            print(f"Epoch {number}/{limit}", flush=True)
            order = train.copy()
            random.Random(42 + number).shuffle(order)
            lr = optimizer.param_groups[0]["lr"]
            tr = epoch(model, order, criterion, optimizer)
            va = epoch(model, val, criterion)
            scheduler.step(va["ap"])
            row = dict(epoch=number, lr=lr, seconds=round(time.monotonic()-start, 2))
            for prefix, values in [("train", tr), ("val", va)]:
                row.update({prefix+"_"+k: v for k, v in values.items()})
            history.append(row)
            if best is None or va["ap"] > best["metrics"]["ap"]:
                best = dict(**meta, epoch=number, metrics=va,
                            model_state_dict=copy.deepcopy(model.state_dict()))
                stale = 0
            else:
                stale += 1
            save(dict(**meta, epoch=number, model_state_dict=model.state_dict(),
                      optimizer_state_dict=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                      history=history, best=best, stale=stale, rng=torch.get_rng_state()), latest)
            save(best, best_path)
            print(row, flush=True)
            print("Best epoch:", best["epoch"], "| No improvement:", stale,
                  "| Estimated remaining minutes:", round((limit-number)*row["seconds"]/60, 1))
            if args.stop_after and number >= args.stop_after:
                break
        save(best, best_path)
        reports(out, history)
        loaded, _, checkpoint = load_clinical_model(best_path, device=torch.device("cpu"))
        model.load_state_dict(best["model_state_dict"])
        model.eval()
        with torch.inference_mode():
            inputs = sample["features"], sample["lengths"]
            expected = model(*inputs)
            torch.testing.assert_close(loaded(*inputs), expected)
            if not torch.isfinite(expected).all():
                raise RuntimeError("Invalid restored predictions")
        print("Checkpoint and pipeline restoration passed")
        print("Completed epochs:", len(history), "| Best epoch:", checkpoint["epoch"])
        print("Best validation metrics:", checkpoint["metrics"])
        print("Output:", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    if args.threads < 1 or (args.stop_after is not None and args.stop_after < 1):
        parser.error("Thread and epoch counts must be positive")
    run(args)
