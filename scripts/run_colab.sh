#!/usr/bin/env bash
# Full experiment run on Google Colab (Runtime -> Change runtime type -> T4 GPU).
# The notebook notebooks/demo_colab.ipynb runs the same steps with explanations and a live demo.
#   !git clone https://github.com/harsh07kashyap/task-aware-injection-detector
#   %cd task-aware-injection-detector
#   !bash scripts/run_colab.sh
set -euo pipefail

pip install -q -r requirements.txt
pip install -q -e .

# 1. Training data (SQuAD + synthetic injections + hard negatives) and the unseen test sets
python -m tapid.build_dataset --source squad --max-passages 25000 --out data/processed
python -m tapid.benchmarks --out data/processed

# 2. Proposed model and the context-free ablation (B1)
python -m tapid.train --config configs/default.yaml --out outputs/proposed
python -m tapid.train --config configs/default.yaml --no-task --out outputs/b1_context_free

# 3. Evaluate both on every test set (E1-E3)
TESTS="data/processed/test.jsonl data/processed/bipia/test.jsonl data/processed/injecagent/test.jsonl data/processed/notinject/test.jsonl data/processed/hinglish/test.jsonl"
python -m tapid.evaluate --model outputs/proposed --test $TESTS
python -m tapid.evaluate --model outputs/b1_context_free --test $TESTS

# 4. Off-the-shelf baselines (B2, B4; B3 needs Hugging Face licence acceptance)
python -m tapid.baselines --baseline protectai --test $TESTS
python -m tapid.baselines --baseline piguard --test $TESTS

# 5. Chatbot attack test with the mock LLM (E4); see the notebook for the real-LLM version
python -m tapid.rag_demo --make-corpus
python -m tapid.rag_demo --llm mock
python -m tapid.rag_demo --llm mock --guard outputs/proposed

# 6. Results table and charts -> outputs/report/
python -m tapid.report
