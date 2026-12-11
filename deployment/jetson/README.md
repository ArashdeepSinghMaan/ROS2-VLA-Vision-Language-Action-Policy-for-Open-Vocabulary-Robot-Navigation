# Jetson Orin deployment

1. On a desktop: `python deployment/export_onnx.py --checkpoint checkpoints/full/best.pt`
   (LoRA weights are merged before export; parity vs. PyTorch is checked with ONNX Runtime).
2. Copy `deployment/vla_policy.onnx` to the Jetson and run `deployment/build_engine.sh`.
3. Report FPS / latency / GPU memory / power (`tegrastats`) in README §40.

Status: steps 2-3 have not been run. No Jetson numbers are reported yet.
