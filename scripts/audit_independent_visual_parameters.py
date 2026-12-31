"""Read-only architecture audit; does not change production routers or load weights.

Run with Python + torch. Baseline classes are read from the locally pinned git
revision, never fetched. Hypothetical variants are counted by replacing/removing
modules in memory; this is not a training implementation.
"""
import json
from pathlib import Path
import subprocess
import sys
import types

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
REVISION = "cc60b773698c4d95705acb7632256f105105967a"


def read_source(path):
    return subprocess.check_output(
        ["git", "-c", f"safe.directory={ROOT.as_posix()}", "-C", str(ROOT),
         "show", f"{REVISION}:{path}"], encoding="utf-8"
    )


def load_module(name, source=None):
    module = types.ModuleType(name)
    module.__package__ = name.rpartition(".")[0]
    sys.modules[name] = module
    if source is None:
        module.__path__ = []
    else:
        exec(compile(source, name, "exec"), module.__dict__)
    return module


def count(module):
    return sum(p.numel() for p in module.parameters())


def efficientnet_feature_parameter_count():
    # torchvision B0: expansion, kernel, input channels, output channels, repeats.
    # Conv biases are absent except in squeeze/excitation. BN has affine w+b;
    # running statistics are buffers and excluded from parameter counts.
    stages = [(1, 3, 32, 16, 1), (6, 3, 16, 24, 2),
              (6, 5, 24, 40, 2), (6, 3, 40, 80, 3),
              (6, 5, 80, 112, 3), (6, 5, 112, 192, 4),
              (6, 3, 192, 320, 1)]
    total = 3 * 32 * 3 * 3 + 2 * 32
    for expansion, kernel, first, output, repeats in stages:
        for i in range(repeats):
            channels = first if i == 0 else output
            expanded = channels * expansion
            if expanded != channels:
                total += channels * expanded + 2 * expanded
            total += expanded * kernel * kernel + 2 * expanded
            squeeze = max(1, channels // 4)
            total += expanded * squeeze + squeeze + squeeze * expanded + expanded
            total += expanded * output + 2 * output
    total += 320 * 1280 + 2 * 1280
    assert total + 1280 * 1000 + 1000 == 5288548
    return total


def main():
    torch.set_num_threads(1)
    for package in ("internvl_router", "internvl_router_reg"):
        load_module(package)
        load_module(package + ".config", read_source(package.replace(".", "/") + "/config.py"))
    load_module("internvl_router.model", read_source("internvl_router/model.py"))
    baseline = load_module("internvl_router_reg.model", read_source("internvl_router_reg/model.py"))
    load_module("internvl_router_crb")
    sys.modules["internvl_router_crb"].RESIDUAL = ("E2", "E3")
    crb = load_module("internvl_router_crb.model", (ROOT / "internvl_router_crb/model.py").read_text(encoding="utf-8"))
    results = []
    frozen_features = efficientnet_feature_parameter_count()
    for name in ("E0", "E1", "E2a", "E2b", "E3a", "E3b"):
        model = crb.TextRouter(119) if name == "E0" else baseline.CurveRouter(cells=16, max_question=119)
        if name.startswith(("E2", "E3")):
            model.visual_norm = nn.LayerNorm(1280)
            model.visual_proj = nn.Linear(1280, 256)
            if name.endswith("a"):
                del model.cell
        if name.startswith("E3"):
            # Keep the existing external question_norm, avoiding double LN.
            model.question_proj = nn.Sequential(nn.Linear(2048, 64), nn.GELU(), nn.Linear(64, 256))
        row = dict(variant=name, visual_tokens=0 if name == "E0" else 6 if name.endswith("a") else 96,
                   trainable=count(model), frozen_in_router=0,
                   additional_frozen_efficientnet=frozen_features if name.startswith(("E2", "E3")) else 0,
                   module_counts={key: count(value) for key, value in model.named_children()})
        if name in ("E0", "E1"):
            model.eval()
            q = torch.randn(2, 5, 2048)
            mask = torch.tensor([[True, True, True, False, False], [True] * 5])
            v = torch.randn(2, 6, 16, 2048) if name == "E1" else None
            with torch.inference_mode():
                z = model(v, q, mask)
                changed = q.clone()
                changed[~mask] = 1000
                torch.testing.assert_close(z, model(v, changed, mask), atol=1e-6, rtol=1e-5)
            assert z.shape == (2, 7) and torch.isfinite(z).all()
            row["baseline_forward_and_padding_check"] = "passed on CPU"
        results.append(row)
    assert results[1]["trainable"] == 2166023
    print(json.dumps(dict(revision=REVISION, max_question=119, text_dim=2048,
                          torch_version=torch.__version__, cuda=torch.cuda.is_available(),
                          efficientnet_count_method="torchvision B0 stage geometry, no weights loaded",
                          variants=results), indent=2))


if __name__ == "__main__":
    main()
