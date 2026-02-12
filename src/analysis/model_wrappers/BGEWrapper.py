# src/analysis/model_wrappers/BGEWrapper.py
from functools import partial
from contextlib import nullcontext
from typing import List, Dict, Union

import numpy as np
import torch
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, DataCollatorWithPadding
from transformers.modeling_outputs import BaseModelOutput

from analysis.model_wrappers import AbstractModelWrapper
from analysis.model_wrappers.utils import transform_func, move_to_cuda, pool
from analysis.utils import cos_sim


class BGEWrapper(AbstractModelWrapper):
    """
    Wrapper for BAAI/bge-large-en-v1.5.

    Notes
    -----
    - For sentence→passage retrieval, BGE v1.5 supports (optionally) adding the
      query instruction: "Represent this sentence for searching relevant passages: "
      Using no instruction is also okay in v1.5 (slight degradation at most).
    - Default here: add the instruction (toggle via `use_query_instruction=False`).
    - Pooling: mean pooling over masked tokens ("avg"), matching BGE usage.
    - Embedding size: 1024 dims for bge-large-en-v1.5 (truncate via `truncate_dim`).
    """

    def __init__(
        self,
        pretrained_model_name: str = "BAAI/bge-large-en-v1.5",
        batch_size: int = 64,
        use_query_instruction: bool = True,
        pool_type: str = "avg",         # "avg" or "cls" (avg recommended for BGE)
        truncate_dim: int | None = None,
    ):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name)
        self.encoder = AutoModel.from_pretrained(pretrained_model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0

        self.encoder.eval().to(self.device)
        if self.gpu_count > 1:
            self.encoder = torch.nn.DataParallel(self.encoder)

        self.batch_size = batch_size
        self.pool_type = pool_type
        self.use_query_instruction = use_query_instruction
        self.truncate_dim = truncate_dim

        # Recommended instruction for retrieval queries (English)
        self.query_prefix = "Represent this sentence for searching relevant passages: "

    # ---------- public API ----------

    def encode_queries(self, queries: List[str], **kwargs) -> np.ndarray:
        if self.use_query_instruction:
            input_texts = [f"{self.query_prefix}{q}" for q in queries]
        else:
            input_texts = list(queries)
        return self._do_encode(input_texts)

    def encode_corpus(self, corpus: List[Dict[str, str]], **kwargs) -> np.ndarray:
        # No instruction for passages
        input_texts = [f"{doc.get('title', '')} {doc['text']}".strip() for doc in corpus]
        return self._do_encode(input_texts)

    def similarity(
        self, embeddings_1: torch.Tensor | np.ndarray, embeddings_2: torch.Tensor | np.ndarray
    ) -> torch.Tensor:
        if isinstance(embeddings_1, np.ndarray):
            embeddings_1 = torch.from_numpy(embeddings_1)
        if isinstance(embeddings_2, np.ndarray):
            embeddings_2 = torch.from_numpy(embeddings_2)
        return cos_sim(embeddings_1, embeddings_2)

    @property
    def name(self) -> str:
        suffix = f"-truncated{self.truncate_dim}" if self.truncate_dim is not None else ""
        instr = "-instr" if self.use_query_instruction else "-noinstr"
        return f"BGEWrapper{suffix}{instr}"

    # ---------- internals ----------

    @torch.no_grad()
    def _do_encode(self, input_texts: List[str]) -> np.ndarray:
        dataset: Dataset = Dataset.from_dict({"contents": input_texts})
        dataset.set_transform(partial(transform_func, self.tokenizer))

        collator = DataCollatorWithPadding(self.tokenizer, pad_to_multiple_of=8)
        effective_bs = self.batch_size * (self.gpu_count if self.gpu_count > 0 else 1)
        loader = DataLoader(
            dataset,
            batch_size=effective_bs,
            shuffle=False,
            drop_last=False,
            num_workers=4,
            collate_fn=collator,
            pin_memory=torch.cuda.is_available(),
        )

        encoded: list[torch.Tensor] = []
        amp_ctx = torch.amp.autocast("cuda") if self.device.type == "cuda" else nullcontext()

        with amp_ctx:
            for batch_dict in loader:
                batch_dict = move_to_cuda(batch_dict)
                outputs: BaseModelOutput = self.encoder(**batch_dict)
                # Mean pooling over the last_hidden_state using attention_mask
                embeds = pool(outputs.last_hidden_state, batch_dict["attention_mask"], pool_type=self.pool_type)
                embeds = torch.nn.functional.normalize(embeds, p=2, dim=1)
                encoded.append(embeds.detach().cpu())

        E = torch.vstack(encoded)

        if self.truncate_dim is not None:
            E = E[:, : self.truncate_dim]

        return E.numpy()
