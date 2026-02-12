# src/analysis/model_wrappers/MxBAIWrapper.py
from typing import List, Dict, Union
import numpy as np
import torch

from sentence_transformers import SentenceTransformer

from analysis.model_wrappers import AbstractModelWrapper
from analysis.model_wrappers.utils import construct_document
from analysis.utils import cos_sim


class MxBAIWrapper(AbstractModelWrapper):
    """
    Wrapper for mixedbread-ai/mxbai-embed-large-v1 using Sentence-Transformers.

    Notes:
      - Queries use the retrieval prompt recommended by the authors.
      - Documents are encoded without a prompt.
      - Embeddings are L2-normalized (normalize_embeddings=True) to match other wrappers.
    """

    def __init__(
        self,
        pretrained_model_name: str = "mixedbread-ai/mxbai-embed-large-v1",
        batch_size: int = 64,
        query_prompt: str = "Represent this sentence for searching relevant passages: ",
        device: str | None = None,
        truncate_dim: int | None = None,
    ):
        super().__init__()
        self.batch_size = int(batch_size)
        self.truncate_dim = truncate_dim

        # Load Sentence-Transformers model; register the "query" prompt name.
        # (Default prompt is None so documents get no prefix.)
        self.encoder = SentenceTransformer(
            pretrained_model_name,
            prompts={"query": query_prompt},
            default_prompt_name=None,
            trust_remote_code=True,  # safe with HF-hosted models
        )

        # Choose device (cuda if available)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.encoder = self.encoder.to(device)
        self.device = device

    # ---- AbstractModelWrapper API ----

    def encode_queries(self, queries: List[str], **kwargs) -> np.ndarray:
        """
        Encode user queries with the recommended retrieval prompt.
        """
        emb = self.encoder.encode(
            queries,
            batch_size=kwargs.get("batch_size", self.batch_size),
            prompt_name="query",                     # prepend retrieval prompt
            normalize_embeddings=True,               # return unit vectors
            convert_to_numpy=True,
            device=self.device,
            show_progress_bar=False,
        )
        if self.truncate_dim is not None:
            emb = emb[:, : self.truncate_dim]
        return emb

    def encode_corpus(self, corpus: List[Dict[str, str]], **kwargs) -> np.ndarray:
        """
        Encode corpus documents (no prompt).
        """
        docs = [construct_document(d) for d in corpus]
        emb = self.encoder.encode(
            docs,
            batch_size=kwargs.get("batch_size", self.batch_size),
            normalize_embeddings=True,
            convert_to_numpy=True,
            device=self.device,
            show_progress_bar=False,
        )
        if self.truncate_dim is not None:
            emb = emb[:, : self.truncate_dim]
        return emb

    def similarity(
        self,
        embeddings_1: torch.Tensor | np.ndarray,
        embeddings_2: torch.Tensor | np.ndarray,
    ) -> torch.Tensor:
        """
        Cosine similarity, consistent with other wrappers.
        """
        return cos_sim(embeddings_1, embeddings_2)

    @property
    def name(self) -> str:
        suffix = f"-truncated{self.truncate_dim}" if self.truncate_dim is not None else ""
        return f"MxBAIWrapper{suffix}"
