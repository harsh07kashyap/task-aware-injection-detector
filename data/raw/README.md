Download cache for the unseen test sets (not committed to git).

`python -m tapid.benchmarks --out data/processed` fills this folder automatically from the authors' GitHub pages and writes our JSONL test files:

| Benchmark | Source | Our test file |
| --- | --- | --- |
| BIPIA | github.com/microsoft/BIPIA (email, table, code QA + its attack sentences) | data/processed/bipia/test.jsonl (400) |
| InjecAgent | github.com/uiuc-kang-lab/InjecAgent (tool outputs, base setting) | data/processed/injecagent/test.jsonl (600) |
| NotInject | github.com/leolee99/PIGuard (339 benign sentences with trigger words) | data/processed/notinject/test.jsonl (339) |
| Hinglish | made from our own test passages + Hinglish attacks | data/processed/hinglish/test.jsonl (~300) |

AgentDojo is not included: its injections only exist inside its own agent simulator.
