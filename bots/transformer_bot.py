from pathlib import Path
import chess
import torch
import torch.nn as nn
from core.base_bot import BaseBot
from core.board_encoder import to_tensor_tokens
from core.move_vocab import ACTION_SPACE_SIZE, select_best_legal_move


class ChessTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int = 32,
        seq_len: int = 69,
        d_model: int = 192,
        nhead: int = 6,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        num_moves: int = ACTION_SPACE_SIZE,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.emb_drop = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

        self.policy_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, num_moves),
        )
        self.value_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.token_emb(tokens) + self.pos_emb
        x = self.emb_drop(x)
        x = self.encoder(x)
        x = self.norm(x)

        board_pooled = x[:, :64, :].mean(dim=1)
        turn_state = x[:, 64, :]
        joint = torch.cat([board_pooled, turn_state], dim=-1)

        policy_logits = self.policy_head(joint)
        value = self.value_head(turn_state).squeeze(-1)
        return policy_logits, value


class TransformerBot(BaseBot):
    def __init__(self, name: str = "Chess Transformer", weights_path: str = "weights/chess_transformer.pt"):
        super().__init__(name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ChessTransformer().to(self.device)
        if Path(weights_path).exists():
            state = torch.load(weights_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state)
        self.model.eval()

    def _choose_move(self, board: chess.Board, time_limit_ms: int) -> tuple[chess.Move, float, int]:
        tensor = to_tensor_tokens(board, self.device)
        if tensor.dim() == 1:
            tensor = tensor.unsqueeze(0)

        with torch.no_grad():
            logits, value = self.model(tensor)
            logits = logits.squeeze(0)
            stm_val = float(value.item())

        move, _ = select_best_legal_move(board, logits)
        white_eval = stm_val if board.turn == chess.WHITE else -stm_val
        win_prob = max(0.0, min(1.0, (white_eval + 1.0) / 2.0))
        return move, win_prob, 1