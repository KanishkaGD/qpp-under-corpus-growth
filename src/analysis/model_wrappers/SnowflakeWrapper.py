from functools import partial
from contextlib import nullcontext
from typing import List, Dict

import numpy as np
import torch
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, DataCollatorWithPadding
from transformers.modeling_outputs import BaseModelOutput

from analysis.model_wrappers import AbstractModelWrapper
from analysis.model_wrappers.utils import *
from analysis.utils import *


class SnowflakeWrapper(AbstractModelWrapper):
    def __init__(
        self,
        pretrained_model_name: str = "Snowflake/snowflake-arctic-embed-m-v2.0",
        batch_size: int = 64,
        pool_type: str = "cls",
        doc_as_query: bool = False,
        truncate_dim: int | None = None,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            pretrained_model_name, trust_remote_code=True
        )
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0

        self.pool_type = pool_type
        self.doc_as_query = doc_as_query
        self.batch_size = batch_size

        if self.gpu_count > 1:
            self.encoder = torch.nn.DataParallel(self.encoder)

        self.encoder.to(self.device)
        self.encoder.eval()
        self.truncate_dim = truncate_dim

        # v2.0 expects "query: " prefix; older GTE-style checkpoints expect the long prompt
        self.prefix = (
            "query: "
            if pretrained_model_name.endswith("v2.0")
            else "Represent this sentence for searching relevant passages: "
        )

    def encode_queries(self, queries: List[str], **kwargs) -> np.ndarray:
        input_texts = [f"{self.prefix}{q}" for q in queries]
        return self._do_encode(input_texts)

    def encode_corpus(self, corpus: List[Dict[str, str]], **kwargs) -> np.ndarray:
        if self.doc_as_query:
            return self.encode_queries([d["text"] for d in corpus], **kwargs)

        input_texts = [
            f"{doc.get('title', '')} {doc['text']}".strip() for doc in corpus
        ]
        # No doc prefix for this model
        return self._do_encode(input_texts)

    def _do_encode(self, input_texts: List[str]) -> np.ndarray:
        dataset: Dataset = Dataset.from_dict({"contents": input_texts})
        dataset.set_transform(partial(transform_func, self.tokenizer))

        data_collator = DataCollatorWithPadding(self.tokenizer, pad_to_multiple_of=8)
        data_loader = DataLoader(
            dataset,
            batch_size=self.batch_size * (self.gpu_count if self.gpu_count > 0 else 1),
            shuffle=False,
            drop_last=False,
            num_workers=4,
            collate_fn=data_collator,
            pin_memory=torch.cuda.is_available(),
        )

        encoded_chunks: list[torch.Tensor] = []

        # Inference-only: no grads + proper autocast context
        with torch.inference_mode():
            ac = (
                torch.amp.autocast("cuda")
                if self.device.type == "cuda"
                else nullcontext()
            )
            for batch_dict in data_loader:
                batch_dict = move_to_cuda(batch_dict)  # uses CUDA if available
                with ac:
                    outputs: BaseModelOutput = self.encoder(**batch_dict)
                    embeds = pool(
                        outputs.last_hidden_state,
                        batch_dict["attention_mask"],
                        self.pool_type,
                    )
                # Move to CPU immediately so NumPy can consume it later
                encoded_chunks.append(embeds.detach().cpu())

        embeds = torch.vstack(encoded_chunks)

        if self.truncate_dim is not None:
            embeds = embeds[:, : self.truncate_dim]

        embeds = torch.nn.functional.normalize(embeds, p=2, dim=1)
        return embeds.numpy()

    def similarity(
        self, embeddings_1: torch.Tensor | np.ndarray, embeddings_2: torch.Tensor | np.ndarray
    ) -> torch.Tensor:
        """
        Compute the similarity between two batches of embeddings.
        Accepts either torch tensors or numpy arrays.
        """
        if isinstance(embeddings_1, np.ndarray):
            embeddings_1 = torch.from_numpy(embeddings_1)
        if isinstance(embeddings_2, np.ndarray):
            embeddings_2 = torch.from_numpy(embeddings_2)
        return cos_sim(embeddings_1, embeddings_2)

    @property
    def name(self) -> str:
        """
        Return the name of the model.
        """
        suffix = (
            f"-truncated{self.truncate_dim}" if self.truncate_dim is not None else ""
        )
        return "SnowflakeWrapper" + suffix
