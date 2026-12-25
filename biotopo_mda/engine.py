"""Validation-only checkpoint selection and auditable test predictions."""
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from .pretraining import transfer_rmsprop_state
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             matthews_corrcoef, precision_recall_fscore_support, roc_auc_score)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)


def metrics(y, p):
    assert len(y) == len(p) and np.isfinite(p).all()
    yp = (p >= 0.5).astype(int)
    pr, re, f1, _ = precision_recall_fscore_support(y, yp, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
    return dict(auc=float(roc_auc_score(y, p)), aupr=float(average_precision_score(y, p)),
                acc=float(accuracy_score(y, yp)), precision=float(pr), recall=float(re),
                specificity=float(tn / max(1, tn + fp)), f1=float(f1), mcc=float(matthews_corrcoef(y, yp)))


def sha256(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fit(adapter, data, args):
    tag = f"{args.tag}_{args.dataset}_f{args.fold}_s{args.seed}"
    out = Path(args.output)
    out.mkdir(exist_ok=True, parents=True)
    model = adapter.model
    optimizer = adapter.make_optimizer(args)
    if getattr(args, "mae_optimizer", False):
        count = transfer_rmsprop_state(optimizer, model, adapter.pretrained_optimizer_state,
                                      bare=args.mae_head)
        adapter.note += f" | continued RMSprop statistics for {count} parameters"
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    warmup = getattr(args, "warmup_epochs", 0)
    key = getattr(args, "select", "auc")
    decay = getattr(args, "ema", 0.0)
    ema_start = getattr(args, "ema_start", 0)
    ema = None
    best = -float("inf")
    best_ep = 0
    state = None
    curves = []
    initial_ap_floor = None
    started = time.time()
    if getattr(args, "select_initial", False):
        model.eval()
        with torch.no_grad():
            initial_p = adapter.predict("val")
        initial = metrics(data["val_y"], initial_p)
        if getattr(args, "preserve_initial_ap", False):
            initial_ap_floor = initial["aupr"]
        best = initial[key]
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        curves.append({"epoch": 0, "loss": None, "val_auc": initial["auc"], "val_aupr": initial["aupr"]})
    for epoch in range(1, args.epochs + 1):
        if warmup:
            for group, lr in zip(optimizer.param_groups, base_lrs):
                group["lr"] = lr * min(1., epoch / warmup)
        model.train()
        if getattr(args, "freeze_ease_norm", False) and getattr(model, "eb", None) is not None:
            model.eb.eval()
        loss = adapter.train_epoch(optimizer, epoch)
        if not np.isfinite(loss):
            raise RuntimeError(f"Nonfinite training loss: {tag} epoch {epoch}")
        live = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if decay and epoch >= ema_start:
            ema = live if ema is None else {k: decay * ema[k] + (1.0 - decay) * live[k] for k in live}
            model.load_state_dict(ema)
        model.eval()
        with torch.no_grad():
            val_p = adapter.predict("val")
        val = metrics(data["val_y"], val_p)
        curves.append({"epoch": epoch, "loss": loss, "val_auc": val["auc"], "val_aupr": val["aupr"]})
        if val[key] > best and (initial_ap_floor is None or val["aupr"] >= initial_ap_floor):
            best = val[key]
            best_ep = epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if decay and epoch >= ema_start:
            model.load_state_dict(live)
        if epoch == 1 or epoch % 20 == 0:
            print(f"{tag} ep={epoch} loss={loss:.5f} val_auc={val['auc']:.5f} best={best:.5f} "
                  f"elapsed={time.time() - started:.0f}s", flush=True)
    assert state is not None
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        vp = adapter.predict("val")
        tp = None if getattr(args, "validation_only", False) else adapter.predict("test")
    val_metrics = metrics(data["val_y"], vp)
    result = dict(model=args.tag, model_name="BioTopo-MDA", dataset=args.dataset, fold=args.fold, seed=args.seed,
                  selection=f"validation_{key}", graph="train_only", threshold=0.5,
                  best_epoch=best_ep, epochs_run=args.epochs, elapsed_seconds=time.time() - started,
                  val_auc=val_metrics["auc"], val_aupr=val_metrics["aupr"],
                  split_sha256=args.split_sha256, adapter_note=adapter.note, config=vars(args))
    predictions = dict(val_pairs=data["val_pairs"], val_y=data["val_y"], val_probability=vp)
    if tp is not None:
        result.update(metrics(data["test_y"], tp))
        predictions.update(test_pairs=data["test_pairs"], test_y=data["test_y"], test_probability=tp)
    else:
        result["evaluation"] = "validation_only"
    np.savez_compressed(out / f"{tag}_predictions.npz", **predictions)
    (out / f"{tag}_curves.json").write_text(json.dumps(curves, indent=2))
    torch.save(state, out / f"{tag}.pt")
    result["checkpoint_sha256"] = sha256(out / f"{tag}.pt")
    (out / f"{tag}.json").write_text(json.dumps(result, indent=2))
    summary = ("model", "dataset", "fold", "seed", "auc", "aupr", "val_auc", "val_aupr",
               "best_epoch", "elapsed_seconds")
    print("DONE " + json.dumps({k: result[k] for k in summary if k in result}), flush=True)
    return result
