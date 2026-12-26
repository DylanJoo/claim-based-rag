#!/bin/bash -l
#SBATCH --job-name=crux-mds-duc04-search-docs-modernbert
#SBATCH --output=logs/search-crux-mds-duc04-docs-modernbert.out
#SBATCH --error=logs/search-crux-mds-duc04-docs-modernbert.err
#SBATCH --partition=cpu
#SBATCH --ntasks-per-node=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=00:30:00

# ENV
source ~/.bashrc
initconda
conda activate basic

MODEL_NAME_OR_PATH=DylanJHJ/modernbert-base.cover-5k
MODEL_NAME=${MODEL_NAME_OR_PATH##*/}

EMB_ROOT=${HOME}/scratch/crux-mds-duc04/${MODEL_NAME}
query_dir=${EMB_ROOT}/queries_emb
passage_dir=${EMB_ROOT}/docs_emb

cd $HOME/claim-augmented-generation

    python pipeline/run_dense.py \
    --topics data/crux-mds-duc04.topics.test.jsonl \
    --query_reps $query_dir/queries_emb.pkl \
    --passage_reps "$passage_dir/docs_emb.*.pkl" \
    --output runs/run.crux-mds-duc04.documents.${MODEL_NAME}.txt \
    --k 1000 \
    --tag mdbert-cover-base:doc
