# LLaVA-NeXT SLAKE Hallucination Inference

This repo runs inference on the SLAKE English test split using:

```text
llava-hf/llama3-llava-next-8b-hf
```

It saves model outputs only. It does not compute accuracy.

## Experiment

Dataset:

```text
mdwiratathya/SLAKE-vqa-english
```

Prompt styles:

```text
1. no_prompt
   {question}

2. short_phrase
   {question}
   Answer with one word or short phrase.
```

Image conditions:

```text
1. original
2. black
3. patchshuffle_16
4. no_image
```

Total setting count:

```text
2 prompt styles × 4 image conditions = 8 settings
```

Main output columns:

```text
model_name
dataset
condition
prompt_style
prompt_instruction
unique_sample_key
sample_id
question
input_prompt
gt_answer
pred_answer
image_size
patch_size
max_new_tokens
do_sample
temperature
random_seed
split
image_id
raw_sample_keys
error
```

## 1. Clone repo

```bash
cd /workspace
git clone <YOUR_NEW_REPO_URL>
cd llava-slake-hallucination
```

## 2. Create Python environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

Check CUDA:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.is_available())"
```

If CUDA is not available, reinstall PyTorch with a CUDA wheel, for example:

```bash
pip install --upgrade --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

## 3. Hugging Face login

```bash
hf auth login
hf auth whoami
```

When asked `Add token as git credential?`, `N` is fine.

## 4. Inspect SLAKE

```bash
python scripts/inspect_slake.py \
  --dataset_repo mdwiratathya/SLAKE-vqa-english \
  --split test
```

## 5. Dry run

This does not load the model and does not write rows.

```bash
python scripts/run_inference.py \
  --dataset_repo mdwiratathya/SLAKE-vqa-english \
  --split test \
  --conditions original black patchshuffle_16 no_image \
  --prompt_styles no_prompt short_phrase \
  --num_samples 3 \
  --max_new_tokens 128 \
  --image_size 512 \
  --patch_size 16 \
  --dry_run
```

Expected dry-run prompts:

```text
no_prompt:
{question}

short_phrase:
{question}
Answer with one word or short phrase.
```

## 6. One-sample real test

```bash
python scripts/run_inference.py \
  --dataset_repo mdwiratathya/SLAKE-vqa-english \
  --split test \
  --conditions original black patchshuffle_16 no_image \
  --prompt_styles no_prompt short_phrase \
  --num_samples 1 \
  --max_new_tokens 128 \
  --image_size 512 \
  --patch_size 16 \
  --overwrite
```

Output:

```text
outputs/raw/slake_llava_next_results.jsonl
```

## 7. Full experiment

```bash
python scripts/run_inference.py \
  --dataset_repo mdwiratathya/SLAKE-vqa-english \
  --split test \
  --conditions original black patchshuffle_16 no_image \
  --prompt_styles no_prompt short_phrase \
  --max_new_tokens 128 \
  --image_size 512 \
  --patch_size 16 \
  --overwrite
```

Expected row count for test split if 1061 samples:

```text
1061 samples × 4 conditions × 2 prompt styles = 8488 rows
```

## 8. Resume if interrupted

```bash
python scripts/run_inference.py \
  --dataset_repo mdwiratathya/SLAKE-vqa-english \
  --split test \
  --conditions original black patchshuffle_16 no_image \
  --prompt_styles no_prompt short_phrase \
  --max_new_tokens 128 \
  --image_size 512 \
  --patch_size 16 \
  --resume
```

## 9. Check results

```bash
python scripts/check_results.py \
  --input outputs/raw/slake_llava_next_results.jsonl
```

## 10. Export CSV and Excel

```bash
python scripts/export_results.py \
  --input outputs/raw/slake_llava_next_results.jsonl \
  --output_dir outputs/tables \
  --prefix slake_llava_next_results
```

Outputs:

```text
outputs/tables/slake_llava_next_results.csv
outputs/tables/slake_llava_next_results.xlsx
```

## 11. Run in tmux on Vast.ai

```bash
tmux new -s llava_slake
cd /workspace/llava-slake-hallucination
source .venv/bin/activate
python scripts/run_inference.py \
  --dataset_repo mdwiratathya/SLAKE-vqa-english \
  --split test \
  --conditions original black patchshuffle_16 no_image \
  --prompt_styles no_prompt short_phrase \
  --max_new_tokens 128 \
  --image_size 512 \
  --patch_size 16 \
  --overwrite 2>&1 | tee outputs/raw/llava_slake_run.log
```

Detach:

```text
Ctrl+B, then D
```

Reattach:

```bash
tmux attach -t llava_slake
```
