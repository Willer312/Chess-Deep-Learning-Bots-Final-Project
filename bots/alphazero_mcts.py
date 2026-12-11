import math
import time
from pathlib import Path
import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from core.base_bot import BaseBot
from core.board_encoder import to_tensor_planes
from core.move_vocab import ACTION_SPACE_SIZE, get_legal_move_mask, move_to_index


class AZResBlock(nn.Module):
    def __init__(self, channels: int = 128):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class AlphaZeroNet(nn.Module):
    def __init__(self, in_channels: int = 18, channels: int = 128, num_blocks: int = 6):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.trunk = nn.Sequential(*[AZResBlock(channels) for _ in range(num_blocks)])

        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, ACTION_SPACE_SIZE),
        )

        self.value_head = nn.Sequential(
            nn.Conv2d(channels, 16, kernel_size=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(16 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.trunk(self.stem(x))
        policy_logits = self.policy_head(feat)
        value = self.value_head(feat).squeeze(-1)
        return policy_logits, value


class MCTSNode:
    def __init__(self, prior: float):
        self.prior = prior
        self.visit_count = 0
        self.value_sum = 0.0
        self.children: dict[chess.Move, "MCTSNode"] = {}
        self.is_expanded = False

    def q_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count


class AlphaZeroMCTSBot(BaseBot):
    def __init__(
        self,
        name: str = "AlphaZero MCTS",
        weights_path: str = "weights/alphazero_net.pt",
        num_simulations: int = 96,
        c_puct: float = 1.5,
    ):
        super().__init__(name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AlphaZeroNet().to(self.device)
        if Path(weights_path).exists():
            state = torch.load(weights_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state)
        self.model.eval()
        self.num_simulations = num_simulations
        self.c_puct = c_puct

    def _evaluate_and_expand(self, node: MCTSNode, board: chess.Board, add_dirichlet: bool = False) -> float:
        if board.is_game_over():
            outcome = board.outcome()
            if outcome is None or outcome.winner is None:
                return 0.0
            return 1.0 if outcome.winner == board.turn else -1.0

        tensor = to_tensor_planes(board, self.device)
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)

        with torch.no_grad():
            logits, value = self.model(tensor)
            logits = logits.squeeze(0).cpu().numpy()
            stm_value = float(value.item())

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return 0.0

        legal_mask = get_legal_move_mask(board)
        masked_logits = np.where(legal_mask, logits, -1e9)
        max_logit = np.max(masked_logits)
        exp_logits = np.where(legal_mask, np.exp(masked_logits - max_logit), 0.0)
        probs = exp_logits / (np.sum(exp_logits) + 1e-8)

        priors = []
        for mv in legal_moves:
            idx = move_to_index(mv, board.turn)
            priors.append(float(probs[idx]) if 0 <= idx < ACTION_SPACE_SIZE else 1.0 / len(legal_moves))

        prior_sum = sum(priors)
        if prior_sum > 0:
            priors = [p / prior_sum for p in priors]
        else:
            priors = [1.0 / len(legal_moves)] * len(legal_moves)

        if add_dirichlet and len(legal_moves) > 1:
            noise = np.random.dirichlet([0.3] * len(legal_moves))
            priors = [0.75 * p + 0.25 * float(n) for p, n in zip(priors, noise)]

        for mv, p in zip(legal_moves, priors):
            node.children[mv] = MCTSNode(prior=p)

        node.is_expanded = True
        return stm_value

    def run_mcts(self, board: chess.Board, time_limit_ms: int = 1200, temperature: float = 0.0) -> tuple[chess.Move, dict[chess.Move, float], float, int]:
        root = MCTSNode(prior=1.0)
        root_val = self._evaluate_and_expand(root, board, add_dirichlet=(temperature > 0.0))

        if len(root.children) == 1:
            only_move = next(iter(root.children.keys()))
            white_eval = root_val if board.turn == chess.WHITE else -root_val
            return only_move, {only_move: 1.0}, max(0.0, min(1.0, (white_eval + 1.0) / 2.0)), 1

        deadline = time.perf_counter() + (time_limit_ms / 1000.0) * 0.85
        nodes_evaluated = 1

        for _ in range(self.num_simulations):
            if time.perf_counter() > deadline:
                break

            sim_board = board.copy(stack=False)
            node = root
            search_path = [node]

            while node.is_expanded and node.children:
                sqrt_parent = math.sqrt(max(1, node.visit_count))
                best_score = -1e9
                best_move = None
                best_child = None

                for mv, child in node.children.items():
                    q = -child.q_value()
                    u = self.c_puct * child.prior * (sqrt_parent / (1 + child.visit_count))
                    score = q + u
                    if score > best_score:
                        best_score = score
                        best_move = mv
                        best_child = child

                sim_board.push(best_move)
                node = best_child
                search_path.append(node)

            leaf_value = self._evaluate_and_expand(node, sim_board)
            nodes_evaluated += 1

            for visited in reversed(search_path):
                visited.visit_count += 1
                visited.value_sum += leaf_value
                leaf_value = -leaf_value

        moves = list(root.children.keys())
        visits = np.array([root.children[m].visit_count for m in moves], dtype=np.float64)

        if temperature > 1e-3:
            scaled = np.power(visits + 1e-8, 1.0 / temperature)
            policy_probs = scaled / np.sum(scaled)
            chosen_idx = int(np.random.choice(len(moves), p=policy_probs))
            chosen_move = moves[chosen_idx]
        else:
            policy_probs = visits / (np.sum(visits) + 1e-8)
            chosen_move = moves[int(np.argmax(visits))]

        visit_dist = {mv: float(p) for mv, p in zip(moves, policy_probs)}
        best_q = -root.children[chosen_move].q_value() if root.children[chosen_move].visit_count > 0 else root_val
        white_eval = best_q if board.turn == chess.WHITE else -best_q
        win_prob = max(0.0, min(1.0, (white_eval + 1.0) / 2.0))
        return chosen_move, visit_dist, win_prob, nodes_evaluated

    def _choose_move(self, board: chess.Board, time_limit_ms: int) -> tuple[chess.Move, float, int]:
        move, _, win_prob, nodes = self.run_mcts(board, time_limit_ms=time_limit_ms, temperature=0.0)
        return move, win_prob, nodes