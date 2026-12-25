"""Transfer pretrained encoder weights onto the initialized downstream base.

Unselected parameters retain the exact scratch initialization. This permits
controlled partial transfer without changing inputs, channels or capacity.
"""
import torch


def named_rmsprop_state(optimizer, named_parameters):
    """Save adaptive statistics by stable names, excluding temporary decoders."""
    if not isinstance(optimizer, torch.optim.RMSprop):
        raise ValueError("Expected RMSprop")
    if any(g["alpha"] != .99 or g["momentum"] or g["centered"] for g in optimizer.param_groups):
        raise ValueError("Only the original uncentered RMSprop recipe is supported")
    states = {}
    for name, parameter in named_parameters:
        if parameter in optimizer.state and optimizer.state[parameter]:
            states[name] = {key: value.detach().cpu().clone() if torch.is_tensor(value) else value
                            for key, value in optimizer.state[parameter].items()}
    return dict(optimizer="RMSprop", alpha=.99, states=states)


def transfer_rmsprop_state(optimizer, model, pretrained, bare=False):
    """Restore moments atomically while retaining downstream learning rates.

    The bare readout maps to its training-only head; every other parameter maps
    to the shared/full model. Temporary modules never enter the downstream model.
    """
    if not isinstance(optimizer, torch.optim.RMSprop) or pretrained.get("optimizer") != "RMSprop":
        raise ValueError("Optimizer transfer requires named RMSprop statistics")
    if pretrained.get("alpha") != .99 or any(
            g["alpha"] != .99 or g["momentum"] or g["centered"] for g in optimizer.param_groups):
        raise ValueError("RMSprop statistics require alpha=.99, no momentum, uncentered")
    owned = {id(p) for group in optimizer.param_groups for p in group["params"]}
    merged = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or id(parameter) not in owned:
            continue
        prefix = "bare_head." if bare and name.split(".")[0] in ("lin1", "lin2", "lin3") else "model."
        source_name = prefix + name
        source = pretrained["states"].get(source_name)
        if source is None or set(source) != {"step", "square_avg"}:
            raise ValueError(f"Missing or invalid RMSprop state: {source_name}")
        square = source["square_avg"].to(device=parameter.device, dtype=parameter.dtype)
        step = torch.as_tensor(source["step"], dtype=torch.float32, device=parameter.device)
        if (square.shape != parameter.shape or not torch.isfinite(square).all() or (square < 0).any()
                or step.numel() != 1 or not torch.isfinite(step).all() or step.item() < 0):
            raise ValueError(f"Invalid RMSprop statistics: {source_name}")
        merged[parameter] = dict(step=step.clone(), square_avg=square.clone())
    optimizer.state.update(merged)
    return len(merged)


TARGET_RELATIONS = ("miRNA__MiDrug__drug", "drug__rev_MiDrug__miRNA")


def transfer_matched_model(model, pretrained):
    """Load a configuration-matched pretrained model after validating every tensor."""
    target = model.state_dict()
    if set(target) != set(pretrained):
        raise ValueError("Pretrained and downstream model keys differ")
    merged = {}
    for name, value in target.items():
        source = pretrained[name].to(device=value.device, dtype=value.dtype)
        if source.shape != value.shape or not torch.isfinite(source).all():
            raise ValueError(f"Invalid pretrained model tensor: {name}")
        merged[name] = source
    model.load_state_dict(merged)


def transfer_bare_head(model, pretrained):
    """Initialize a concat head from the bare endpoint head without adding capacity.

    Endpoint states occupy the first 2*hidden columns. Extra channel columns
    start at zero and remain trainable; the other head tensors transfer exactly.
    Validate the entire source before modifying any downstream tensor.
    """
    if model.fusion != "concat":
        raise ValueError("Bare head transfer requires concat fusion")
    names = ("lin1", "lin2", "lin3")
    if set(pretrained) != set(names):
        raise ValueError("Pretrained bare head keys differ")
    width = 2 * model.cfg.hidden
    merged = {}
    for name in names:
        target = getattr(model, name).state_dict()
        source = pretrained[name]
        if set(target) != set(source):
            raise ValueError(f"Pretrained head keys differ: {name}")
        merged[name] = {}
        for key, value in target.items():
            tensor = source[key].to(device=value.device, dtype=value.dtype)
            shape = (value.shape[0], width) if (name, key) == ("lin1", "weight") else value.shape
            if tensor.shape != shape or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid pretrained head tensor: {name}.{key}")
            if (name, key) == ("lin1", "weight"):
                if value.shape[1] < width:
                    raise ValueError("Downstream head has insufficient endpoint columns")
                expanded = torch.zeros_like(value)
                expanded[:, :width] = tensor
                tensor = expanded
            merged[name][key] = tensor
    for name in names:
        getattr(model, name).load_state_dict(merged[name])
    return model.lin1.in_features - width


def transfer_encoder(encoder, pretrained, mode="full", blend=1.0):
    if mode not in ("full", "conv1", "aux", "conv1_aux"):
        raise ValueError(f"Unknown transfer mode: {mode}")
    if not 0.0 <= blend <= 1.0:
        raise ValueError("Pretraining blend must be between zero and one")
    scratch = encoder.state_dict()
    if set(scratch) != set(pretrained):
        raise ValueError("Pretrained and downstream encoder keys differ")
    selected = []
    merged = {}
    for name, value in scratch.items():
        source = pretrained[name].to(device=value.device, dtype=value.dtype)
        if source.shape != value.shape or not torch.isfinite(source).all():
            raise ValueError(f"Invalid pretrained tensor: {name}")
        keep = ("conv1" not in mode or name.startswith("conv1."))
        keep = keep and ("aux" not in mode or not any(r in name for r in TARGET_RELATIONS))
        if keep:
            selected.append(name)
            merged[name] = value if blend == 0 else (source if blend == 1 else torch.lerp(value, source, blend))
        else:
            merged[name] = value
    encoder.load_state_dict(merged)
    return selected
