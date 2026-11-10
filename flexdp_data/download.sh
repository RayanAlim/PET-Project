#!/usr/bin/env bash
# Fetch raw inputs into raw/. Hashes of what we used are in data/v1/MANIFEST.json ("inputs").
set -euo pipefail
mkdir -p raw/ddxplus raw/c4 raw/pubmed raw/tokenizer
cd raw/ddxplus
for id in 40495496:README.md 40495562:release_evidences.json 62657140:release_conditions.json \
          40495571:release_validate_patients.zip 40495565:release_test_patients.zip 40495568:release_train_patients.zip; do
  curl -sfL -o "${id#*:}" "https://ndownloader.figshare.com/files/${id%%:*}"
done
for z in *.zip; do unzip -o -q "$z"; done
cd ../..
curl -sfL -o raw/c4/c4-validation.00000-of-00008.json.gz \
  https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-validation.00000-of-00008.json.gz
curl -sfL -o raw/pubmed/test-0.parquet \
  https://huggingface.co/api/datasets/ccdv/pubmed-summarization/parquet/section/test/0.parquet
curl -sfL -o raw/tokenizer/tokenizer.json \
  https://huggingface.co/allenai/OLMo-2-0425-1B/resolve/main/tokenizer.json
