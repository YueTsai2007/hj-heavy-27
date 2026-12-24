"""Export Stage-2 ROIRefinerNet (BGR [1,3,192,192] -> [1,14,48,48]) to ONNX and verify parity."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vision.v4.roi_net import (  # noqa: E402
    DEFAULT_ROI_WEIGHTS,
    OUT_SIZE,
    ROI_SIZE,
    ROIRefinerNet,
)


def export_and_check(weights: Path, out: Path, check: bool = True, opset: int = 17) -> None:
    model = ROIRefinerNet().cpu().float().eval()
    ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state)

    dummy = torch.zeros(1, 3, ROI_SIZE, ROI_SIZE, dtype=torch.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        expected = model(dummy)
        assert expected.shape == (1, 14, OUT_SIZE, OUT_SIZE), f"Unexpected shape: {expected.shape}"
        torch.onnx.export(
            model,
            dummy,
            str(out),
            opset_version=opset,
            dynamo=False,
            input_names=["roi"],
            output_names=["maps"],
        )
    print(f"Exported {out} (shape {tuple(expected.shape)}, epoch={ckpt.get('epoch') if isinstance(ckpt, dict) else 'unknown'})")

    if check:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        session = ort.InferenceSession(str(out), opts, providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(2027)
        max_logit_diff = 0.0
        max_kp_diff = 0.0
        for trial in range(3):
            arr = rng.uniform(-0.5, 0.5, size=(1, 3, ROI_SIZE, ROI_SIZE)).astype(np.float32)
            with torch.inference_mode():
                t_in = torch.from_numpy(arr)
                ref = model(t_in)
                kp_ref = model.decode_keypoints(ref[:, 7:14], local_radius_px=34.0).numpy()
            ort_out = session.run(None, {"roi": arr})[0]
            with torch.inference_mode():
                kp_ort = model.decode_keypoints(torch.from_numpy(ort_out[:, 7:14]), local_radius_px=34.0).numpy()
            ldiff = float(np.max(np.abs(ort_out - ref.numpy())))
            kdiff = float(np.max(np.abs(kp_ort - kp_ref)))
            max_logit_diff = max(max_logit_diff, ldiff)
            max_kp_diff = max(max_kp_diff, kdiff)
        print(f"Parity check (3 random ROIs): max_logit_diff={max_logit_diff:.3e}, max_kp_diff={max_kp_diff:.3e} px")
        if max_logit_diff > 1e-4 or max_kp_diff > 1e-2:
            raise ValueError(f"ONNX parity failed: logit={max_logit_diff}, kp={max_kp_diff}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, default=DEFAULT_ROI_WEIGHTS)
    ap.add_argument("--out", type=Path, default=Path("roi_refiner.onnx"))
    ap.add_argument("--no-check", action="store_true")
    args = ap.parse_args()
    export_and_check(args.weights, args.out, check=not args.no_check)


if __name__ == "__main__":
    main()
