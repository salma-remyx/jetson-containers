#!/usr/bin/env python3
# quantize a HuggingFace Llama model with Agile-Quant (activation-guided W4 quantization)
import os
import argparse
import subprocess

parser = argparse.ArgumentParser()

parser.add_argument(
    '--model',
    type=str,
    required=True,
    help="model name or path to model directory (Llama-family, in HF format)",
)
parser.add_argument(
    '--output',
    type=str,
    default='',
    help="directory to output the quantized model to (default is /data/models/agile_quant/$MODEL)",
)
parser.add_argument(
    '--dataset',
    type=str,
    default='wikitext2',
    choices=['wikitext2', 'ptb', 'c4'],
    help="calibration dataset for quantization and evaluation (default wikitext2)",
)
parser.add_argument(
    '--wbits',
    type=int,
    default=4,
    choices=[2, 3, 4, 8],
    help="the number of weight bits (Agile-Quant uses 4)",
)
parser.add_argument(
    '--groupsize', type=int, default=128, help="the group size (default 128)"
)
parser.add_argument(
    '--skip_eval',
    action='store_true',
    help="skip evaluating the quantized model on the calibration dataset",
)
parser.add_argument(
    '--simulate',
    action='store_true',
    help="print out the commands without actually running them",
)

args = parser.parse_args()

if not args.output:
    args.output = f"/data/models/agile_quant/{os.path.basename(args.model.rstrip('/'))}"

print(args)

os.makedirs(args.output, exist_ok=True)

# the upstream script derives its checkpoint name from the model path ('/' -> '-')
model_slug = args.model.replace('/', '-')
model_quant = os.path.join(
    args.output, f"checkpoints-quantized/{model_slug}-fq-quantized.ckpt"
)
quant_info = "checkpoints-quantization-info"  # relative to the working directory


def run_cmd(cmd):
    print("\nRunning command:\n")
    print(cmd, "\n")
    if not args.simulate:
        subprocess.run(
            cmd, cwd=args.output, executable='/bin/bash', shell=True, check=True
        )


cmd_prefix = f"python3 -u /opt/agile-quant/gptq_fq_quant_llama.py --model {args.model} --dataset {args.dataset} --wbits {args.wbits} --groupsize {args.groupsize}"

# Weight quantization (GPTQ) with activation-guided mixed-precision quantization
run_cmd(f"{cmd_prefix} --true-sequential --act-order")

# Evaluate the quantized model on the calibration dataset
if not args.skip_eval:
    run_cmd(f"{cmd_prefix} --eval --load {model_quant} --save-quant-info {quant_info}")
