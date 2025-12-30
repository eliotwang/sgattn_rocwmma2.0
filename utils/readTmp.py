# pt_to_csv.py
import argparse
from pathlib import Path
import torch, numpy as np

def pick_tensor_from_state_dict(sd: dict) -> torch.Tensor:
    items = [(k, v) for k, v in sd.items() if isinstance(v, torch.Tensor)]
    if not items:
        raise RuntimeError("TorchScript 存档里没有张量（state_dict 为空）")
    items.sort(key=lambda kv: kv[1].numel(), reverse=True)  # 选 numel 最大的
    print(f"[info] 选用 state_dict 中最大的张量: {items[0][0]} shape={tuple(items[0][1].shape)} dtype={items[0][1].dtype}")
    return items[0][1]

def load_tensor_any(pt_path: Path) -> torch.Tensor:
    # PyTorch 2.6: 显式 weights_only=False
    obj = torch.load(pt_path, map_location="cpu", weights_only=False)

    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, (list, tuple)) and obj and isinstance(obj[0], torch.Tensor):
        return obj[0]
    if isinstance(obj, dict) and obj and all(isinstance(v, torch.Tensor) for v in obj.values()):
        # 优先用 key 为 "T"，否则任取一个
        return obj["T"] if "T" in obj else next(iter(obj.values()))

    # 可能是 TorchScript 存档
    m = torch.jit.load(str(pt_path), map_location="cpu")
    return pick_tensor_from_state_dict(m.state_dict())

def to_2d_numpy(T: torch.Tensor) -> np.ndarray:
    T = T.detach().cpu().contiguous()
    # 浮点统一转成 float32 便于 CSV 可读；整数保持整数
    if torch.is_floating_point(T):
        T = T.to(torch.float32)
    arr = T.numpy()
    if T.ndim == 1:
        arr = arr.reshape(-1, 1)  # 单列
    elif T.ndim >= 3:
        last = T.shape[-1]
        arr = arr.reshape(-1, last)  # 合并前面所有维，保留最后一维为列
    return arr

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help=".pt 文件路径")
    ap.add_argument("--out", dest="out", required=False, help="输出 .csv 路径（可选）")
    args = ap.parse_args()

    in_path = Path(args.inp).expanduser().resolve()
    T = load_tensor_any(in_path)
    arr = to_2d_numpy(T)

    out_path = Path(args.out).expanduser().resolve() if args.out \
               else in_path.with_suffix("").parent / (in_path.stem + "_extracted.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fmt = "%d" if np.issubdtype(arr.dtype, np.integer) else "%.6f"  # 浮点保留6位小数，可调
    np.savetxt(out_path, arr, delimiter=",", fmt=fmt)
    print(f"[ok] CSV 已保存: {out_path}  shape={arr.shape}  dtype={arr.dtype}")

if __name__ == "__main__":
    main()
