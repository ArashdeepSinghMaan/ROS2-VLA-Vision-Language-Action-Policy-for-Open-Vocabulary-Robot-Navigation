#!/usr/bin/env bash
# Build TensorRT engines on the Jetson Orin (JetPack 6.x). Not run in the reported experiments.
set -e
ONNX=${1:-deployment/vla_policy.onnx}
trtexec --onnx=$ONNX --saveEngine=deployment/vla_policy_fp16.engine --fp16 \
        --shapes=image:1x3x96x96,ids:1x20,tri:1x20x12,state:1x5,semmap:1x32x32
# INT8 needs a calibration cache built from dataset/val.npz:
# trtexec --onnx=$ONNX --int8 --calib=deployment/calib.cache --saveEngine=deployment/vla_policy_int8.engine
trtexec --loadEngine=deployment/vla_policy_fp16.engine --iterations=500 --avgRuns=100
