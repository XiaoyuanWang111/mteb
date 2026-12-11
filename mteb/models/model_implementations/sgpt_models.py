from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper
from mteb.types import PromptType

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput

SGPT_CITATION = """@article{muennighoff_sgpt_2022,
  title={SGPT: GPT Sentence Embeddings for Semantic Search},
  author={Muennighoff, Niklas},
  journal={arXiv preprint arXiv:2202.08904},
  year={2022}
}"""


class SGPTSpecbEncoderWrapper(SentenceTransformerEncoderWrapper):
    """SGPT `specb` bi-encoder: documents are wrapped in `{` `}`, queries and all other inputs in `[` `]`.

    As in SGPT's sentence-transformers fork, the brackets are added as token ids after tokenization (a typed bracket
    can merge with the next BPE token), only trailing whitespace is stripped, and at most `max_seq_length - 3` text
    tokens are kept:
    https://github.com/Muennighoff/sgpt/blob/37c8bf090af8fe3d2d553b5281cf8ef7205e4d01/biencoder/nli_msmarco/sentence-transformers/sentence_transformers/models/Transformer.py#L131-L153
    """

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        batch_size: int = 32,
        **kwargs: Any,
    ) -> Array:
        import torch

        tokenizer = self.model.tokenizer
        brackets = "{}" if prompt_type == PromptType.document else "[]"
        start_id, end_id = (
            tokenizer.encode(bracket, add_special_tokens=False)[0]
            for bracket in brackets
        )
        texts = [text.rstrip() for batch in inputs for text in batch["text"]]
        # Longest first, as sentence-transformers does, to reduce padding
        order = np.argsort([-len(text) for text in texts], kind="stable")
        embeddings = []
        for start in range(0, len(texts), batch_size):
            features = tokenizer(
                [texts[i] for i in order[start : start + batch_size]],
                truncation=True,
                max_length=self.model.max_seq_length - 3,
            )
            for input_ids, attention_mask in zip(
                features["input_ids"], features["attention_mask"], strict=True
            ):
                input_ids.insert(0, start_id)
                input_ids.append(end_id)
                attention_mask.extend([1, 1])
            batch_features = tokenizer.pad(features, return_tensors="pt").to(
                self.model.device
            )
            with torch.inference_mode():
                output = self.model(dict(batch_features))
            embeddings.append(output["sentence_embedding"].float().cpu().numpy())
        return np.concatenate(embeddings, axis=0)[np.argsort(order)]


class SGPTNLIEncoderWrapper(SentenceTransformerEncoderWrapper):
    """SGPT `nli` bi-encoder. Texts are stripped, as by the sentence-transformers version SGPT used (fork
    `Transformer.py` L113, linked above).
    """

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        batch_size: int = 32,
        **kwargs: Any,
    ) -> Array:
        texts = [text.strip() for batch in inputs for text in batch["text"]]
        return self.model.encode(
            texts, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False
        )


_sgpt_common = dict(
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    framework=["Sentence Transformers", "PyTorch"],
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    public_training_code="https://github.com/Muennighoff/sgpt",
    public_training_data=None,
    superseded_by=None,
    citation=SGPT_CITATION,
)

sgpt_125m_msmarco_specb = ModelMeta(
    loader=SGPTSpecbEncoderWrapper,
    name="Muennighoff/SGPT-125M-weightedmean-msmarco-specb-bitfit",
    revision="c135b3471857e3d8db7fd00ee981d7d1948f0770",
    release_date="2022-02-06",
    n_parameters=125_200_128,
    n_embedding_parameters=38_598_912,
    memory_usage_mb=478,
    max_tokens=300,
    embed_dim=768,
    license=None,
    reference="https://huggingface.co/Muennighoff/SGPT-125M-weightedmean-msmarco-specb-bitfit",
    training_datasets={"MSMARCO"},
    adapted_from="EleutherAI/gpt-neo-125m",
    **_sgpt_common,
)

sgpt_1_3b_msmarco_specb = ModelMeta(
    loader=SGPTSpecbEncoderWrapper,
    name="Muennighoff/SGPT-1.3B-weightedmean-msmarco-specb-bitfit",
    revision="bac636ea26b5b810eee6be73fe8c8f484ba1c8c4",
    release_date="2022-02-06",
    n_parameters=1_315_579_904,
    n_embedding_parameters=102_930_432,
    memory_usage_mb=5019,
    max_tokens=300,
    embed_dim=2048,
    license=None,
    reference="https://huggingface.co/Muennighoff/SGPT-1.3B-weightedmean-msmarco-specb-bitfit",
    training_datasets={"MSMARCO"},
    adapted_from="EleutherAI/gpt-neo-1.3B",
    **_sgpt_common,
)

sgpt_2_7b_msmarco_specb = ModelMeta(
    loader=SGPTSpecbEncoderWrapper,
    name="Muennighoff/SGPT-2.7B-weightedmean-msmarco-specb-bitfit",
    revision="44ec091e09d0366b9681dc853f88bfb619fedd19",
    release_date="2022-02-06",
    n_parameters=2_651_312_640,
    n_embedding_parameters=128_663_040,
    memory_usage_mb=10114,
    max_tokens=300,
    embed_dim=2560,
    license=None,
    reference="https://huggingface.co/Muennighoff/SGPT-2.7B-weightedmean-msmarco-specb-bitfit",
    training_datasets={"MSMARCO"},
    adapted_from="EleutherAI/gpt-neo-2.7B",
    **_sgpt_common,
)

sgpt_5_8b_msmarco_specb = ModelMeta(
    loader=SGPTSpecbEncoderWrapper,
    name="Muennighoff/SGPT-5.8B-weightedmean-msmarco-specb-bitfit",
    revision="7d8e64fce40a95dfb82e2b9ce8c58c5476910454",
    release_date="2022-02-06",
    n_parameters=5_844_402_176,
    n_embedding_parameters=206_446_592,
    memory_usage_mb=22295,
    max_tokens=300,
    embed_dim=4096,
    license="mit",
    reference="https://huggingface.co/Muennighoff/SGPT-5.8B-weightedmean-msmarco-specb-bitfit",
    training_datasets={"MSMARCO"},
    adapted_from="EleutherAI/gpt-j-6b",
    **_sgpt_common,
)

sgpt_125m_nli = ModelMeta(
    loader=SGPTNLIEncoderWrapper,
    name="Muennighoff/SGPT-125M-weightedmean-nli-bitfit",
    revision="23691c8b63a42b9a9796965c152feea82e25133c",
    release_date="2022-01-24",
    n_parameters=125_198_592,
    n_embedding_parameters=38_597_376,
    memory_usage_mb=478,
    max_tokens=75,
    embed_dim=768,
    license=None,
    reference="https://huggingface.co/Muennighoff/SGPT-125M-weightedmean-nli-bitfit",
    training_datasets=set(),
    adapted_from="EleutherAI/gpt-neo-125m",
    **_sgpt_common,
)

sgpt_5_8b_nli = ModelMeta(
    loader=SGPTNLIEncoderWrapper,
    name="Muennighoff/SGPT-5.8B-weightedmean-nli-bitfit",
    revision="88aafd983654e7ae20241b1f58223de316f7b003",
    release_date="2022-01-25",
    n_parameters=5_844_393_984,
    n_embedding_parameters=206_438_400,
    memory_usage_mb=22295,
    max_tokens=75,
    embed_dim=4096,
    license=None,
    reference="https://huggingface.co/Muennighoff/SGPT-5.8B-weightedmean-nli-bitfit",
    training_datasets=set(),
    adapted_from="EleutherAI/gpt-j-6b",
    **_sgpt_common,
)
