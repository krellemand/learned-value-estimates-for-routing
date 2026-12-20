import torch.nn as nn

from tensordict import TensorDict
from rl4co.models.zoo.matnet.encoder import MatNetEncoder


class MatNetCritic(nn.Module):
    """
    Baseline MatNet critic.

    Encodes an ATSP cost matrix using MatNet and predicts
    a single scalar value using mean-pooled row embeddings.
    """

    def __init__(
        self,
        embed_dim=256,
        num_encoder_layers=3,
        num_heads=8,
        normalization="batch",
        feedforward_hidden=512,
        bias=False,
        init_embedding_kwargs=None,
    ):
        super().__init__()

        if init_embedding_kwargs is None:
            init_embedding_kwargs = {
                "mode": "RandomOneHot"
            }

        self.encoder = MatNetEncoder(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_encoder_layers,
            normalization=normalization,
            feedforward_hidden=feedforward_hidden,
            bias=bias,
            init_embedding_kwargs=init_embedding_kwargs,
        )

        self.value_head = nn.Sequential(
            nn.Linear(
                embed_dim,
                embed_dim,
            ),
            nn.ReLU(),
            nn.Linear(
                embed_dim,
                1,
            ),
        )

    def forward(
        self,
        td: TensorDict,
    ):
        embeddings, _ = self.encoder(td)

        row_emb, _ = embeddings

        pooled_features = row_emb.mean(
            dim=1
        )

        value = self.value_head(
            pooled_features
        )

        return value