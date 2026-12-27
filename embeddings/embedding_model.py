import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from langchain_core.embeddings import Embeddings
from functools import lru_cache


class MiniLMEmbeddings(Embeddings):

    def __init__(self):
        self.model_name = "sentence-transformers/all-MiniLM-L6-v2"
        self.batch_size = 32

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        self.model = AutoModel.from_pretrained(
            self.model_name
        )

        self.model.eval()

    def get_embeddings(self, texts):
        if not texts:
            return []

        all_embeddings = []

        for i in range(0, len(texts), self.batch_size):

            batch_texts = texts[
                i:i + self.batch_size
            ]

            encoded_input = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt"
            )

            with torch.inference_mode():
                model_output = self.model(
                    **encoded_input
                )

            token_embeddings = (
                model_output.last_hidden_state
            )

            attention_mask = (
                encoded_input["attention_mask"]
            )

            input_mask_expanded = (
                attention_mask.unsqueeze(-1)
                .expand(token_embeddings.size())
                .float()
            )

            sum_embeddings = torch.sum(
                token_embeddings * input_mask_expanded,
                dim=1
            )

            sum_mask = torch.clamp(
                input_mask_expanded.sum(dim=1),
                min=1e-9
            )

            embeddings = (
                sum_embeddings / sum_mask
            )

            embeddings = F.normalize(
                embeddings,
                p=2,
                dim=1
            )

            all_embeddings.extend(
                embeddings.cpu().tolist()
            )

        return all_embeddings

    def embed_documents(self, texts):
        return self.get_embeddings(texts)

    def embed_query(self, text):
        return self.get_embeddings([text])[0]


@lru_cache(maxsize=1)
def get_embedding_model():
    return MiniLMEmbeddings()