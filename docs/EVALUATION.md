# Evaluation

`eval/run_eval.py` tests a **running** app through its HTTP API, so it measures exactly what a user gets.
It needs no extra packages. The datasets and the index must already be loaded (see the README).

```bash
docker compose up -d
python eval/run_eval.py                          # fast, no LLM calls
python eval/run_eval.py --llm --out eval/REPORT.md   # also measures the AI explanations
```

Use `--url http://localhost:8001` if the app runs on another port.

## What is measured

| Area | Question it answers |
|------|---------------------|
| Drug-name recognition | Do brand names, generics and typos resolve to the right drug? Are unknown names reported instead of guessed? |
| Free-text questions | Are the drugs picked out of a sentence correctly? |
| Severity vs. gold labels | Does the app return the severity that DDInter lists for well-known pairs? |
| Evidence retrieval | How many recorded pairs have label passages, and how many passages actually name the other drug (or its class)? |
| Invariants | Same result in either order, same result for a brand and its generic, correct number of pairs |
| AI explanations (`--llm`) | How many summaries are `verified` vs. `quotes_only`, and are all quotes word-for-word in the passages? |

## Reading the results

- **FAIL** is a real problem (exit code 1). Fix the cause.
- **REVIEW** means a gold label did not match. Check the pair on [DDInter](https://ddinter2.scbdd.com).
  Labels marked `VERIFY` in `eval/cases.json` were written from general knowledge, so the gold label may be
  the thing that is wrong. Correct `cases.json` if DDInter disagrees.
- Add your own cases to `eval/cases.json`; the more pairs, the more meaningful the percentages.

## Limits

This is a small, hand-made test set, so percentages are indicative, not a clinical validation.
The AI checks prove that quotes are verbatim, not that every sentence is a correct reading of the label.
Reading a sample of summaries yourself remains the best check.
