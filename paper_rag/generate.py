"""Answer from retrieved chunks and point to the passage that supports the answer."""

import re
from dataclasses import dataclass
from functools import lru_cache

from .config import HF_MODEL, OLLAMA_MODEL, RERANKER
from .retrieve import Hit, load_reranker

NO_ANSWER = "Not in the provided context."

SYSTEM = f"""You answer questions about computer vision papers.
Use ONLY the given passages. Do not use outside knowledge.
Answer in one to three sentences, in the language of the question.
If the passages do not contain the answer, reply exactly: {NO_ANSWER}"""


@dataclass
class Answer:
    text: str
    hits: list[Hit]
    source: int | None = None  # 1-based number of the passage that best supports the text

    @property
    def refused(self) -> bool:
        return NO_ANSWER.rstrip(".").lower() in self.text.lower()


def strip_paper_refs(text: str) -> str:
    """Remove the paper's own [12] or [3, 7-9] marks, which models copy into answers."""
    return re.sub(r"\s*\[\d+(?:\s*[,–-]\s*\d+)*\]", "", text)


def build_prompt(question: str, hits: list[Hit]) -> str:
    passages = "\n\n".join(
        f"({h.chunk.source}, page {h.chunk.page})\n{strip_paper_refs(h.chunk.text)}" for h in hits
    )
    return f"Passages:\n{passages}\n\nQuestion: {question}"


def find_source(text: str, hits: list[Hit]) -> int:
    """Pick the supporting passage with the reranker instead of asking the LLM to cite.

    A small LLM often gives the right answer with the wrong citation (see README).
    """
    scores = load_reranker(RERANKER).predict([(text, h.chunk.text) for h in hits])
    return int(scores.argmax()) + 1


def _ollama(system: str, prompt: str) -> str:
    from langchain_ollama import ChatOllama

    llm = ChatOllama(model=OLLAMA_MODEL, temperature=0, num_ctx=8192)
    return llm.invoke([("system", system), ("human", prompt)]).content


@lru_cache(maxsize=1)
def _hf_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(HF_MODEL, dtype=dtype).to(device)
    return AutoTokenizer.from_pretrained(HF_MODEL), model.eval()


def _hf(system: str, prompt: str) -> str:
    tokenizer, model = _hf_model()
    text = tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    return tokenizer.decode(output[0][inputs.input_ids.shape[1] :], skip_special_tokens=True)


BACKENDS = {"ollama": _ollama, "hf": _hf}


def answer(question: str, hits: list[Hit], backend: str = "ollama") -> Answer:
    if not hits:
        return Answer(NO_ANSWER, [])
    result = Answer(BACKENDS[backend](SYSTEM, build_prompt(question, hits)).strip(), hits)
    if not result.refused:
        result.source = find_source(result.text, hits)
    return result
