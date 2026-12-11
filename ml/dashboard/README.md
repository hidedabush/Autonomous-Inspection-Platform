# Training dashboard (terminal)

Runs the nut model pipeline in one terminal screen: a progress bar for the running step, GPU use,
and the calibration results per camera and per nut as each step finishes.

From PowerShell, in one line:

```powershell
wsl -e bash -lc "source ~/venvs/aip-ml/bin/activate && cd /mnt/c/Users/admin/Downloads/aip-repo-skeleton/aip && python ml/dashboard/dashboard.py"
```

Add `--from <step>` to start at a later step, e.g. `--from train_side`.

Keys: **p** pause, **r** resume, **s** stop, **q** quit. Pause freezes the running step where it
is (its GPU memory stays in use). Quitting or closing the terminal stops the running step; start
again with `--from <that step>`.

| Step | What it runs | Log |
|---|---|---|
| `prepare` | `ml/training/prepare_inputs.py` (shrink renders to 256 px, ADR-0002 D39) | `<run>/prepare.log` |
| `train_top`, `train_side` | `ml/training/train_anomaly.py` | `<run>/<view>/train.log` |
| `check_top`, `check_side` | `ml/export/verify_onnx.py --tensorrt` on calibration | `<run>/<view>/verify_calibration.log` |
| `combine` | `ml/export/eval_views.py` per-nut verdict | `<run>/combined_calibration.log` |

`<run>` is `ml/runs/patchcore-<backbone>/aip_synth_v0.2_<size>`.

The dashboard only uses the calibration split. It cannot open the locked tests: those are
graded once, by hand, with `verify_onnx.py --final` (see `ml/export/README.md`).

Options: `--backbone` (resnet18), `--size` (256), `--memory-size` (16384 patches).
