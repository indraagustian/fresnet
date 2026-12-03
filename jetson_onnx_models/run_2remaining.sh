#!/bin/bash
cd ~/jetson_onnx_models
TRTEXEC="/usr/src/tensorrt/bin/trtexec"

echo ">>> Setting 5W mode..."
nvpmodel -m 1
nvpmodel -q

for mid in FRESNet_Std_w100 SegFormer_B0; do
    echo ""
    echo "=================================================================="
    echo "Benchmarking: $mid (workspace=256 MB, FP16, 5W)"
    echo "=================================================================="
    rm -f "trt_logs_5W/${mid}_tegra.log" "trt_logs_5W/${mid}_trt.log"
    tegrastats --interval 500 --logfile "trt_logs_5W/${mid}_tegra.log" &
    TPID=$!
    sleep 1
    $TRTEXEC --onnx="${mid}.onnx" --fp16 --workspace=256 --warmUp=2000 --iterations=150 --avgRuns=100 > "trt_logs_5W/${mid}_trt.log" 2>&1
    kill $TPID 2>/dev/null || true
    wait $TPID 2>/dev/null || true
    grep -E "Throughput:|PASSED|FAILED|ERROR:" "trt_logs_5W/${mid}_trt.log" | tail -n 5
    sleep 6
done
echo "ALL_2_DONE"
