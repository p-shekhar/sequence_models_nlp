from __future__ import annotations

import torch
from torch import Tensor, nn


class SimpleRNNLanguageModel(nn.Module):
    """Simple RNN language model over a fixed-size token context.

    Given a context of token ids, this model:
    1) embeds input tokens,
    2) runs a recurrent encoder over the context sequence,
    3) predicts next-token logits from the final hidden state.
    """

    def __init__(
        self,
        vocab_size: int,
        context_size: int,
        embedding_dim: int,
        hidden_dim: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        padding_idx: int | None = None,
    ) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError("vocab_size must be > 0")
        if context_size <= 0:
            raise ValueError("context_size must be > 0")
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be > 0")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be > 0")
        if num_layers <= 0:
            raise ValueError("num_layers must be > 0")
        if not (0.0 <= dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")

        self.vocab_size = vocab_size
        self.context_size = context_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx,
        )
        self.rnn = nn.RNN(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            nonlinearity="tanh",
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output = nn.Linear(hidden_dim, vocab_size)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize parameters with small values for stable training."""
        nn.init.uniform_(self.embedding.weight, a=-0.1, b=0.1)
        for name, parameter in self.rnn.named_parameters():
            if "weight" in name:
                nn.init.uniform_(parameter, a=-0.1, b=0.1)
            elif "bias" in name:
                nn.init.zeros_(parameter)
        nn.init.uniform_(self.output.weight, a=-0.1, b=0.1)
        nn.init.zeros_(self.output.bias)

    def _encode_context(self, context_tokens: Tensor) -> Tensor:
        """Encode token context and return final hidden state.

        Args:
            context_tokens: LongTensor of shape [batch_size, context_size].
        """
        if context_tokens.dim() != 2:
            raise ValueError(
                "context_tokens must have shape [batch_size, context_size]"
            )
        if context_tokens.size(1) != self.context_size:
            raise ValueError(
                f"Expected context size {self.context_size}, "
                f"got {context_tokens.size(1)}"
            )

        embedded = self.embedding(context_tokens)  # [B, C, E]
        sequence_output, _ = self.rnn(embedded)  # [B, C, H]
        return sequence_output[:, -1, :]  # [B, H]

    def forward(self, context_tokens: Tensor) -> Tensor:
        """Return next-token logits.

        Args:
            context_tokens: LongTensor with shape [batch_size, context_size].
        Returns:
            Logits tensor with shape [batch_size, vocab_size].
        """
        encoded = self._encode_context(context_tokens)
        return self.output(encoded)

    def probabilities(self, context_tokens: Tensor) -> Tensor:
        """Return next-token probabilities with softmax."""
        return torch.softmax(self.forward(context_tokens), dim=-1)

    def log_probabilities(self, context_tokens: Tensor) -> Tensor:
        """Return next-token log-probabilities."""
        return torch.log_softmax(self.forward(context_tokens), dim=-1)
