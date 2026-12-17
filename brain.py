import json
import math
import os
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import chess

from self_realization import SelfRealizationModule
from success_drive import SuccessDriveModule
from self_observatory import SelfObservatoryModule
from ideal_ambition import IdealAmbitionModule
from fear_of_losing import FearOfLosingModule
from iteration_engine import IterationEngine
from consequence_layer import ConsequenceThinkingLayer
from connection_layer import FiveLayerConnectionEngine
from opponent_mind_layer import OpponentMindLayer
from personality_core import BrainPersonalityCore
from chess_knowledge import evaluate_board_knowledge
from executive_mind import HotColdExecutiveReferee

try:
    from strategy_memory import StrategyMemoryLayer
except ImportError:
    StrategyMemoryLayer = None


class PolicyValueNet(nn.Module):
    def __init__(self, state_shape: tuple, action_size: int):
        super().__init__()
        c, h, w = state_shape
        self.conv1 = nn.Conv2d(c, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        flat = 64 * h * w
        self.policy_fc = nn.Linear(flat, action_size)
        self.value_fc1 = nn.Linear(flat, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        logits = self.policy_fc(x)
        value = torch.tanh(self.value_fc2(F.relu(self.value_fc1(x))))
        return logits, value


class MCTSNode:
    def __init__(self, prior: float):
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0
        self.children: dict[int, "MCTSNode"] = {}

    @property
    def q_value(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else 0.0


class UniversalBrain:
    def __init__(
        self,
        state_shape: tuple,
        action_size: int,
        weights_path: str = "brain_weights.pt",
        memory_path: str = "memory_buffer.pt",
        lr: float = 1e-3,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.action_size = action_size
        self.weights_path = weights_path
        self.memory_path = memory_path

        self.net = PolicyValueNet(state_shape, action_size).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=1e-4)
        self.memory = deque(maxlen=20000)

        self.ideal_ambition = IdealAmbitionModule()
        self.fear_of_losing = FearOfLosingModule()
        self.self_realization = SelfRealizationModule()
        self.success_drive = SuccessDriveModule()
        self.self_observatory = SelfObservatoryModule()

        self.iteration_engine = IterationEngine(max_iterations=3, convergence_tol=0.015)
        self.consequence_layer = ConsequenceThinkingLayer()
        self.five_layer_engine = FiveLayerConnectionEngine(branch_width=3)
        self.opponent_mind = OpponentMindLayer()
        self.personality_core = BrainPersonalityCore()
        self.executive_referee = HotColdExecutiveReferee(memory_path="causal_strategy_memory.json")
        self.strategy_memory = StrategyMemoryLayer() if StrategyMemoryLayer is not None else None

        self.last_root_value = None
        self.last_cold_eval = 0.0
        self.last_5layer_decision = None
        self.last_opponent_report = None
        self.last_personality = None
        self.last_executive_state = None
        self.last_reflection = None
        self.recent_fens: deque[str] = deque(maxlen=12)

        if os.path.exists(self.weights_path):
            self.net.load_state_dict(torch.load(self.weights_path, map_location=self.device))
        self.load_memory(self.memory_path)

    def reset_game_context(self):
        self.recent_fens.clear()
        self.last_cold_eval = 0.0
        self.last_executive_state = None
        self.opponent_mind.expected_move_uci = None
        self.opponent_mind.expected_reason = ""

    def save_memory(self, memory_path: str | None = None):
        torch.save(list(self.memory), memory_path or self.memory_path)
        if self.strategy_memory is not None:
            self.strategy_memory.save()
        if self.executive_referee is not None:
            self.executive_referee.memory.save()

    def load_memory(self, memory_path: str | None = None) -> int:
        target = memory_path or self.memory_path
        if os.path.exists(target):
            try:
                loaded = torch.load(target, map_location="cpu", weights_only=False)
                self.memory.clear()
                for item in loaded[-self.memory.maxlen :]:
                    self.memory.append(item)
                return len(self.memory)
            except Exception:
                return 0
        return 0

    @torch.no_grad()
    def predict_cold(self, env):
        """Cold system prediction: objective board knowledge + policy network without hot warping."""
        self.net.eval()
        t = torch.tensor(env.get_encoded_state()).unsqueeze(0).to(self.device)
        logits, val = self.net(t)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        valid = env.get_valid_actions()
        mask = np.zeros(self.action_size, dtype=np.float32)
        mask[valid] = 1.0
        probs *= mask

        total = float(probs.sum())
        if total > 0:
            probs /= total
        else:
            probs[valid] = 1.0 / len(valid)

        net_val = float(val.item())
        board = getattr(env, "board", None)
        if board is not None:
            know_val = float(evaluate_board_knowledge(board, board.turn))
            cold_val = max(-1.0, min(1.0, 0.50 * net_val + 0.50 * know_val))
        else:
            cold_val = max(-1.0, min(1.0, net_val))
        return probs, cold_val

    def _find_immediate_mate(self, env, valid_actions: list[int]) -> int | None:
        board = getattr(env, "board", None)
        if board is None or not hasattr(env, "action_to_move"):
            return None
        for act in valid_actions:
            mv = env.action_to_move(act)
            if board.gives_check(mv):
                board.push(mv)
                try:
                    if board.is_checkmate():
                        return act
                finally:
                    board.pop()
        return None

    def _pick_three_distinct_moves(self, env, policy_target: np.ndarray, valid_actions: list[int]) -> list[chess.Move]:
        board = getattr(env, "board", None)
        ranked = sorted(valid_actions, key=lambda a: float(policy_target[a]), reverse=True)
        moves = []
        seen = set()

        if board is not None and hasattr(env, "action_to_move"):
            for act in ranked[:10]:
                mv = env.action_to_move(act)
                if (board.is_capture(mv) or board.gives_check(mv)) and mv.uci() not in seen:
                    seen.add(mv.uci())
                    moves.append(mv)
                    break

        for act in ranked:
            mv = env.action_to_move(act)
            if mv.uci() not in seen:
                seen.add(mv.uci())
                moves.append(mv)
            if len(moves) == 3:
                break
        return moves

    def _repetition_penalty(self, board: chess.Board, move: chess.Move) -> float:
        board.push(move)
        try:
            key = " ".join(board.fen().split(" ")[:2])
            repeat_count = sum(1 for k in self.recent_fens if k == key)
            return -0.22 * repeat_count
        finally:
            board.pop()

    def _comparative_move_adjustment(self, uci: str, exec_state: dict) -> float:
        avoid = exec_state.get("avoid_moves", {})
        replicate = exec_state.get("replicate_moves", {})
        adj = 0.0
        if uci in replicate:
            adj += min(0.25, 0.08 * replicate[uci])
        if uci in avoid:
            adj -= min(0.28, 0.10 * avoid[uci])
        return adj

    def _refine_with_layers(
        self,
        env,
        policy_target: np.ndarray,
        valid_actions: list[int],
        fallback_action: int,
        exec_state: dict,
    ):
        board = getattr(env, "board", None)
        if board is None or not hasattr(env, "action_to_move") or not hasattr(env, "move_to_action"):
            self.last_5layer_decision = None
            return fallback_action

        mate_act = self._find_immediate_mate(env, valid_actions)
        if mate_act is not None:
            mv = env.action_to_move(mate_act)
            self.last_5layer_decision = {
                "winner": {
                    "my_move_1": mv.uci(),
                    "opp_reply_1": "MATE",
                    "my_counter_2": None,
                    "opp_reply_2": None,
                    "my_final_3": None,
                    "chain_path": f"{mv.uci()} -> # (Checkmate)",
                    "score": 1.0,
                    "intent_stage": "FINISH",
                    "intent_reason": "immediate checkmate",
                    "iterations_run": 1,
                },
                "possibilities": [],
            }
            return int(mate_act)

        three_moves = self._pick_three_distinct_moves(env, policy_target, valid_actions)
        if not three_moves:
            self.last_5layer_decision = None
            return fallback_action

        decision = self.five_layer_engine.choose_from_three_possibilities(board, three_moves)
        conseq_map = {
            mv.uci(): self.consequence_layer.analyze_move(board, mv)["net_consequence"]
            for mv in three_moves
        }
        rep_map = {mv.uci(): self._repetition_penalty(board, mv) for mv in three_moves}
        strat_map = {
            mv.uci(): (self.strategy_memory.score_move_from_memory(board, mv.uci()) if self.strategy_memory else 0.0)
            for mv in three_moves
        }
        priority_w = float(exec_state.get("priority_bias_weight", 0.25))

        def iter_score(chain_item, step_idx, prev_score, ctx):
            uci = chain_item["my_move_1"]
            cold_chain = float(chain_item["score"])
            hot_priority = priority_w * (0.25 * conseq_map.get(uci, 0.0) + strat_map.get(uci, 0.0))
            comp_adj = self._comparative_move_adjustment(uci, exec_state)
            base = cold_chain + hot_priority + comp_adj + rep_map.get(uci, 0.0)
            if step_idx == 1:
                return base
            return 0.5 * prev_score + 0.5 * base

        refined = self.iteration_engine.refine_scores(
            [c["my_move_1"] for c in decision.get("possibilities", [])],
            lambda uci, step_idx, prev, ctx: iter_score(
                next(c for c in decision["possibilities"] if c["my_move_1"] == uci),
                step_idx,
                prev,
                ctx,
            ),
        )
        winner_uci = refined["ranked"][0][0] if refined["ranked"] else decision["winner"]["my_move_1"]
        winner = next((c for c in decision["possibilities"] if c["my_move_1"] == winner_uci), decision["winner"])
        winner["score"] = round(float(refined["ranked"][0][1]), 4) if refined["ranked"] else winner["score"]
        winner["iterations_run"] = refined["iterations_run"]
        decision["winner"] = winner
        self.last_5layer_decision = decision
        return int(env.move_to_action(chess.Move.from_uci(winner["my_move_1"])))

    def think(
        self,
        env,
        base_simulations: int = 24,
        temperature: float = 0.1,
        episode_id: int = 0,
        turn_idx: int = 0,
        action_label_fn=None,
        use_five_layer_chain: bool = True,
    ):
        prior_probs, cold_eval = self.predict_cold(env)
        self.last_cold_eval = cold_eval

        board = getattr(env, "board", None)
        fen_key = " ".join(board.fen().split(" ")[:2]) if board is not None else ""

        ambition_snap = self.ideal_ambition.summary()
        fear_snap = self.fear_of_losing.summary()
        drive_snap = self.success_drive.summary(base_simulations)
        realization_snap = self.self_realization.summary(base_simulations)

        exec_state = self.executive_referee.referee_turn(
            ambition_summary=ambition_snap,
            fear_summary=fear_snap,
            drive_summary=drive_snap,
            realization_summary=realization_snap,
            fen_key=fen_key,
        )
        self.last_executive_state = exec_state

        is_sharp = bool(board is not None and (board.is_check() or any(board.is_capture(m) for m in board.legal_moves)))
        sharp_mult = 1.4 if is_sharp else 1.0
        # Hot modules modulate search budget & exploration without warping cold Q-values
        hot_sim_mult = 1.0 + 0.15 * float(exec_state.get("priority_bias_weight", 0.25))
        c_puct = self.self_realization.adaptive_c_puct + float(exec_state.get("exploration_bonus", 0.05))
        sims = max(20, min(90, int(round(base_simulations * sharp_mult * hot_sim_mult))))

        valid_actions = env.get_valid_actions()
        root = MCTSNode(prior=1.0)
        for a in valid_actions:
            root.children[a] = MCTSNode(prior=float(prior_probs[a]))

        for _ in range(sims):
            node = root
            sim_env = env.clone()
            path = [node]
            done = False
            reward = 0.0

            while node.children and not done:
                sqrt_v = math.sqrt(node.visits + 1)
                best_score = -1e9
                best_a = None
                best_child = None
                for a, child in node.children.items():
                    u = c_puct * child.prior * sqrt_v / (1 + child.visits)
                    score = -child.q_value + u
                    if score > best_score:
                        best_score = score
                        best_a = a
                        best_child = child
                reward, done = sim_env.step(best_a)
                node = best_child
                path.append(node)

            if not done:
                c_probs, leaf_v = self.predict_cold(sim_env)
                for a in sim_env.get_valid_actions():
                    node.children[a] = MCTSNode(prior=float(c_probs[a]))
                v = leaf_v
            else:
                v = float(-reward)

            for n in reversed(path):
                n.visits += 1
                n.value_sum += v
                v = -v

        counts = np.zeros(self.action_size, dtype=np.float64)
        for a, child in root.children.items():
            counts[a] = child.visits

        total_visits = float(counts.sum())
        if temperature is None or temperature <= 1e-3 or total_visits <= 0:
            mcts_chosen = int(np.argmax(counts)) if total_visits > 0 else int(random.choice(valid_actions))
        else:
            max_c = float(counts.max())
            scaled = np.clip(counts / max(max_c, 1e-12), 0.0, 1.0)
            p = scaled ** (1.0 / float(temperature))
            p[~np.isfinite(p)] = 0.0
            p_sum = float(p.sum())
            if p_sum > 0:
                p /= p_sum
                mcts_chosen = int(np.random.choice(self.action_size, p=p))
            else:
                mcts_chosen = int(np.argmax(counts))

        policy_target = (counts / max(total_visits, 1.0)).astype(np.float32)

        if use_five_layer_chain:
            chosen = self._refine_with_layers(env, policy_target, valid_actions, mcts_chosen, exec_state)
        else:
            chosen = mcts_chosen
            self.last_5layer_decision = None

        if board is not None:
            self.recent_fens.append(fen_key)

        confidence = float(-root.q_value)
        if not math.isfinite(confidence):
            confidence = 0.0
        self.last_root_value = confidence

        winner = self.last_5layer_decision.get("winner") if self.last_5layer_decision else None
        if board is not None:
            self.last_personality = self.personality_core.build_turn_personality(self, board, winner)

        realization_snap["ideal_ambition"] = ambition_snap
        realization_snap["fear_of_losing"] = fear_snap
        realization_snap["executive_referee"] = exec_state
        if winner:
            realization_snap["five_layer_winner"] = winner
        if self.last_opponent_report:
            realization_snap["opponent_mind"] = self.last_opponent_report
        if self.last_personality:
            realization_snap["personality"] = self.last_personality

        label = action_label_fn(chosen) if action_label_fn else None
        self.self_observatory.record_turn(
            episode_id=episode_id,
            turn_idx=turn_idx,
            chosen_action=chosen,
            prior_probs=policy_target,
            mcts_policy=policy_target,
            value_estimate=confidence,
            simulations_used=sims,
            realization_state=realization_snap,
            drive_state=drive_snap,
            action_label=label,
        )
        return chosen, policy_target, confidence

    def after_my_move(self, env):
        board = getattr(env, "board", None)
        if board is not None and not board.is_game_over(claim_draw=True):
            self.opponent_mind.set_expectation(board)

    def register_opponent_turn(self, board_before_opp, actual_move, board_after_opp):
        if board_before_opp is None or actual_move is None or board_after_opp is None:
            return None
        report = self.opponent_mind.observe_opponent_move(board_before_opp, actual_move, board_after_opp)
        self.last_opponent_report = report
        return report

    def self_modify(
        self,
        episode_records: list[dict],
        final_outcome: float,
        base_simulations: int = 24,
        batch_size: int = 32,
        epochs: int = 3,
        my_history: list[tuple[str, str]] | None = None,
        opp_history: list[tuple[str, str]] | None = None,
        my_trace: list[dict] | None = None,
        opp_trace: list[dict] | None = None,
        episode_id: int = 0,
    ):
        self.self_observatory.reset_episode()
        self.opponent_mind.expected_move_uci = None
        outcome = float(final_outcome)

        for rec in reversed(episode_records):
            rec["actual_value"] = outcome
            self.memory.append((rec["state"], rec["policy_target"], rec["actual_value"]))
            outcome = -outcome

        if self.strategy_memory is not None and (my_history or opp_history):
            self.strategy_memory.learn_from_completed_game(my_history or [], opp_history or [], final_outcome)

        if self.executive_referee is not None and (my_trace or opp_trace):
            self.executive_referee.memory.record_episode(
                episode_id=episode_id,
                final_outcome=final_outcome,
                my_trace=my_trace or [],
                opp_trace=opp_trace or [],
            )

        ambition_report = self.ideal_ambition.record_episode(final_outcome)
        fear_report = self.fear_of_losing.record_outcome(final_outcome, ambition_gap=ambition_report["ambition_gap"])

        realization_report = self.self_realization.observe_episode(episode_records, final_outcome, base_simulations)
        awareness_urgency = min(1.0, ambition_report["awareness_pressure"] * 0.5 + fear_report["awareness_boost"])
        if awareness_urgency > 0.25:
            self.self_realization.adaptive_c_puct = min(
                2.5, round(self.self_realization.adaptive_c_puct + 0.05 * awareness_urgency, 2)
            )
        realization_report["awareness_urgency"] = round(awareness_urgency, 3)
        realization_report["ideal_ambition"] = ambition_report
        realization_report["fear_of_losing"] = fear_report

        drive_report = self.success_drive.record_outcome(final_outcome, base_simulations)
        amb_boost = float(ambition_report.get("ambition_drive_boost", ambition_report.get("drive_boost", 1.0)))
        combined_boost = min(
            2.2,
            round(self.success_drive.drive_multiplier * amb_boost * (1.0 + 0.25 * fear_report["frustration"]), 2),
        )
        self.success_drive.drive_multiplier = combined_boost
        drive_report["drive_multiplier"] = combined_boost
        drive_report["ambition_gap"] = ambition_report["ambition_gap"]
        drive_report["frustration"] = fear_report["frustration"]

        pers_snap = self.last_personality or {
            "temperament": "Curious Learner",
            "focus_reason": "evaluating 5-step chains",
            "memories": len(self.memory),
        }
        self.last_reflection = self.personality_core.reflect_after_game(final_outcome, len(episode_records), pers_snap)
        realization_report["personality"] = pers_snap
        realization_report["reflection"] = self.last_reflection
        if self.last_executive_state:
            realization_report["executive_referee"] = self.last_executive_state

        train_epochs = self.fear_of_losing.learning_urgency_epochs(epochs)
        loss = 0.0
        if len(self.memory) >= batch_size:
            self.net.train()
            for _ in range(train_epochs):
                batch = random.sample(self.memory, batch_size)
                states = torch.tensor(np.array([b[0] for b in batch])).to(self.device)
                t_pis = torch.tensor(np.array([b[1] for b in batch])).to(self.device)
                t_vs = torch.tensor(np.array([b[2] for b in batch], dtype=np.float32)).unsqueeze(1).to(self.device)

                logits, pred_v = self.net(states)
                v_loss = F.mse_loss(pred_v, t_vs)
                p_loss = -torch.sum(t_pis * F.log_softmax(logits, dim=-1), dim=-1).mean()
                total = v_loss + p_loss

                self.optimizer.zero_grad()
                total.backward()
                self.optimizer.step()
                loss += total.item()

            loss /= train_epochs
            torch.save(self.net.state_dict(), self.weights_path)
            self.save_memory(self.memory_path)

        with open("mind_snapshot.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "last_5layer_decision": self.last_5layer_decision,
                    "last_opponent_report": self.last_opponent_report,
                    "last_personality": self.last_personality,
                    "last_executive_state": self.last_executive_state,
                    "last_reflection": self.last_reflection,
                },
                f,
                indent=2,
            )

        return loss, realization_report, drive_report
