import time

import torch as t
from safetensors import safe_open
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5VisionConfig,
    Qwen3_5VisionModel,
)

from study import Path, json, np, stage


def load():
    p = Path(
        json.loads(
            (stage(196).parent / "197_rime_jev_20261012/INPUT_LOCK.json").read_text()
        )["model_bundle"]
    )
    cfg = Qwen3_5VisionConfig(
        **json.loads((p / "config.json").read_text())["vision_config"]
    )
    cfg._attn_implementation = "sdpa"
    # instantiate buffers on CPU
    net = Qwen3_5VisionModel(cfg)
    a = json.loads((p / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(
        str(p / "adapter_vllm/adapter_model.safetensors"), framework="pt"
    ) as f:
        assert not any("visual" in k for k in f.keys())
    state = {}
    for fn in sorted(set(v for k, v in a.items() if k.startswith("model.visual."))):
        with safe_open(str(p / fn), framework="pt") as f:
            for k in f.keys():
                if k.startswith("model.visual."):
                    state[k[13:]] = f.get_tensor(k)
    net.load_state_dict(state, strict=True)
    # One non-overlapping 3D patch per row: exact flattened projection, avoids cuDNN.
    layer = net.patch_embed.proj
    net.patch_embed.forward = lambda x: t.nn.functional.linear(
        x.to(layer.weight.dtype), layer.weight.flatten(1), layer.bias
    )
    return net.eval().cuda().bfloat16()


def patches(x):
    n = len(x)
    a = (x.float() / 255 - 0.5) * 2
    return (
        a.reshape(n, 7, 2, 16, 7, 2, 16, 3)
        .permute(0, 1, 4, 2, 5, 7, 3, 6)
        .reshape(-1, 3, 1, 16, 16)
        .expand(-1, -1, 2, -1, -1)
        .reshape(-1, 1536)
    )


@t.inference_mode()
def main():
    net = load()
    proj = (
        t.randn(5120, 128, generator=t.Generator().manual_seed(326)).cuda() / 128**0.5
    )
    out = Path("private/tokens")
    out.mkdir(exist_ok=True)
    while True:
        pending = [
            p
            for p in Path("private/pixels").glob("*.npz")
            if p.stem.isdigit() and not (out / p.name).exists()
        ]
        if not pending:
            if len(list(out.glob("[0-9]*.npz"))) == 984:
                break
            time.sleep(4)
            continue
        for p in pending:
            x = t.tensor(np.load(p)["x"], device="cuda")
            h = []
            for b in x.split(40):
                f = net(
                    patches(b), grid_thw=t.tensor([[1, 14, 14]] * len(b), device="cuda")
                ).pooler_output
                h.append((f.float() @ proj).reshape(-1, 7, 7, 128).half().cpu().numpy())
            h = np.concatenate(h)
            assert h.shape == (120, 7, 7, 128) and np.isfinite(h).all()
            tmp = out / "temp.npz"
            np.savez(tmp, h=h)
            tmp.replace(out / p.name)
            if len(list(out.glob("[0-9]*.npz"))) % 10 == 1:
                print(len(list(out.glob("[0-9]*.npz"))), time.ctime(), flush=True)


if __name__ == "__main__":
    main()
