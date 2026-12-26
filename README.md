# paper-rag

Ask questions about computer vision papers and get an answer with the page it comes from.
Runs locally, understands English and Turkish questions, and comes with a test set that measures
how often it is right.

```
$ python -m paper_rag ask "How many parameters does PerSAM-F fine-tune?" --backend hf

PerSAM-F fine-tunes 2 parameters.

Source: persam, p. 7
```

The papers are ByteTrack, Deep SORT, MobileSAM, PerSAM, SAM, VisDrone and YOLO-World.

## Results

Measured on 46 English and 14 Turkish questions that I can check against an exact quote in the
papers, plus 8 questions the papers do not answer.

**Finding the right passage**

| Method | EN: first result | EN: top 5 | TR: top 5 |
|---|---|---|---|
| Plain vector search, close to the first version of this repo | 39% | 74% | 50% |
| Vector search, multilingual model | 52% | 80% | 57% |
| Keyword search (BM25) | 61% | 91% | 57% |
| Both combined | 61% | 91% | 57% |
| **Both combined + reranker (default)** | **74%** | **98%** | **86%** |

**Answering**, with a small 1.5B model (Qwen2.5-1.5B-Instruct)

| | English | Turkish |
|---|---|---|
| Correct answer | 45 / 46 | 10 / 14 |
| Correct, and the page shown contains the evidence | 40 / 46 | 8 / 14 |
| Refuses when the papers have no answer | 7 / 8 | not tested |

All answers are in [`eval/`](eval) so they can be checked by hand.

## What I learned

- **The reranker matters most.** It moved the right passage to first place far more often than any
  change to chunking or text cleaning.
- **Removing bibliographies did not help**, although I expected it to. The filter drops 117 of 654
  chunks, which makes the index smaller, but the scores stay the same.
- **Combining vector and keyword search did not beat keyword search alone** on these questions.
  It is still useful as a wider candidate list for the reranker.
- **Small models cite badly.** When asked to cite, the 1.5B model gave 42 correct answers but
  pointed to the right passage in only 21. Letting the reranker match the answer to a passage
  raised that to 37, so the model is no longer asked to cite.

## How it works

```
PDF -> clean text -> chunks (never across pages) -> Qdrant vectors + BM25
question -> 30 candidates from each -> rank fusion -> reranker -> top 5
top 5 -> LLM -> answer -> reranker finds the supporting page
```

| Part | Used |
|---|---|
| Embeddings | `intfloat/multilingual-e5-small` |
| Reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| Vector store | Qdrant (local files, no server) |
| LLM | Ollama (`llama3.1:8b`) or Hugging Face (`Qwen2.5-1.5B-Instruct`) |

## Run

```bash
pip install -r requirements.txt
python -m paper_rag download      # papers from arXiv
python -m paper_rag index
python -m paper_rag ask "How long does MobileSAM take per image?" --backend hf
streamlit run app.py              # web interface
```

`--backend ollama` is the default and needs [Ollama](https://ollama.com) with
`ollama pull llama3.1:8b`. Use `--paper sam` to search one paper, or `search` instead of `ask` to
see passages without an LLM. To add a paper, put its arXiv id in `paper_rag/config.py`.

```bash
python -m paper_rag eval --misses         # retrieval scores and the questions it missed
python -m paper_rag eval --answers hf     # also score the answers
python -m eval.ablation                   # compare chunk sizes, models and cleaning
pip install -r requirements-dev.txt && python -m pytest
```

## Limitations

- The test set is small, so differences of a few points mean little. The defaults were chosen on
  the same questions, so expect somewhat lower scores on new ones.
- The questions were written while reading the papers and share words with them. That favours
  keyword search.
- Answers are checked with patterns (for example "contains 0.6"), not by a person.
- The scores above are for the 1.5B model. The Ollama backend has not been measured.
- Tables and figures are read as plain text, so questions about them are unreliable.
