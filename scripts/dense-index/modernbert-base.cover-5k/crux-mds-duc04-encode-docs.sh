#!/bin/bash -l
#SBATCH --job-name=crux-mds-duc04-encode-docs-modernbert
#SBATCH --output=logs/crux-mds-duc04-enc-docs-modernbert.out.%a
#SBATCH --error=logs/crux-mds-duc04-enc-docs-modernbert.err.%a
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-4%2
#SBATCH --time=04:00:00

# Submit from the repo root (logs/ is there).
# Same tevatron arguments as ragtime1-encode-docs.sh, except on V100: fp32 weights
# (no bf16) with sdpa, since flash attention needs fp16/bf16 and a newer GPU; vectors saved as fp16.
# Corpus: data_prep/prepare_crux_mds.py, 565,015 passages, docids like duc04-test-0:0$0.

# ENV
source ~/.bashrc
initconda
conda activate inference
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1

MODEL_NAME_OR_PATH=DylanJHJ/modernbert-base.cover-5k
NUM_SHARDS=5                     # keep equal to the --array size
SHARD_ID=$SLURM_ARRAY_TASK_ID

DOCS=${HOME}/scratch/crux-mds-duc04/corpus.jsonl.gz
output_dir=${HOME}/scratch/crux-mds-duc04/${MODEL_NAME_OR_PATH##*/}/docs_emb
mkdir -p $output_dir

cd $HOME/claim-augmented-generation

echo Encoding crux-mds-duc04 documents shard $SHARD_ID
python -m tevatron.retriever.driver.encode \
    --output_dir=temp \
    --tokenizer_name answerdotai/ModernBERT-base \
    --model_name_or_path $MODEL_NAME_OR_PATH \
    --per_device_eval_batch_size 64 \
    --passage_max_len 1024 \
    --pooling mean --normalize \
    --attn_implementation sdpa \
    --encode_output_dtype float16 \
    --passage_prefix "search_document: " \
    --dataset_path $DOCS \
    --encode_output_path $output_dir/docs_emb.corpus-${SHARD_ID}.pkl \
    --dataset_shard_index ${SHARD_ID} \
    --dataset_number_of_shards ${NUM_SHARDS}
