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
from search_player import SearchPlayer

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


class UniversalBrain:
    def __init__(
        self,
        state_shape: tuple,
        action_size: int,
        weights_path: str = "brain_weights.pt",
        memory_path: str = "memory_buffer.pt",
        lr: float = 1e-3,
        search_seconds: float = 2.0,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.action_size = action_size
        self.weights_path = weights_path
        self.memory_path = memory_path
        self.base_search_seconds = float(search_seconds)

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
        self.searcher = SearchPlayer(seconds=self.base_search_seconds)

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
        if hasattr(self.opponent_mind, "expected_move_uci"):
            self.opponent_mind.expected_move_uci = None
        if hasattr(self.opponent_mind, "expected_reason"):
            self.opponent_mind.expected_reason = ""

    def save_memory(self, memory_path: str | None = None):
        torch.save(list(self.memory), memory_path or self.memory_path)
        if self.strategy_memory is not None and hasattr(self.strategy_memory, "save"):
            self.strategy_memory.save()
        if self.executive_referee is not None and hasattr(self.executive_referee, "memory"):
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

    def _repetition_penalty(self, board: chess.Board, move: chess.Move) -> float:
        board.push(move)
        try:
            if board.is_repetition(2) or board.is_stalemate():
                return -0.5
            return 0.0
        finally:
            board.pop()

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

    def _comparative_adjustment(self, uci: str, exec_state: dict) -> float:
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
        conseq_map = {mv.uci(): self.consequence_layer.analyze_move(board, mv)["net_consequence"] for mv in three_moves}
        rep_map = {mv.uci(): self._repetition_penalty(board, mv) for mv in three_moves}
        strat_map = {
            mv.uci(): (self.strategy_memory.score_move_from_memory(board, mv.uci()) if self.strategy_memory else 0.0)
            for mv in three_moves
        }
        priority_w = float(exec_state.get("priority_bias_weight", 0.25))

        def iter_score(chain_item, step_idx, prev_score, ctx):
            uci = chain_item["my_move_1"]
            base = (
                float(chain_item["score"])
                + priority_w * (0.25 * conseq_map.get(uci, 0.0) + strat_map.get(uci, 0.0))
                + self._comparative_adjustment(uci, exec_state)
                + rep_map.get(uci, 0.0)
            )
            return base if step_idx == 1 else (0.5 * prev_score + 0.5 * base)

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
        board = getattr(env, "board", None)
        fen_key = " ".join(board.fen().split(" ")[:2]) if board is not None else ""

        ambition_snap = self.ideal_ambition.summary()
        fear_snap = self.fear_of_losing.summary()
        drive_snap = self.success_drive.summary(base_simulations)
        realization_snap = self.self_realization.summary(base_simulations)

        exec_state = self.executive_referee.referee_turn(
            board=board,
            ambition_summary=ambition_snap,
            fear_summary=fear_snap,
            drive_summary=drive_snap,
            realization_summary=realization_snap,
            fen_key=fen_key,
        )
        self.last_executive_state = exec_state

        valid_actions = env.get_valid_actions()
        chosen = None

        if board is not None and getattr(self, "searcher", None) is not None:
            priority_w = float(exec_state.get("priority_bias_weight", 0.25))
            self.searcher.seconds = max(0.1, self.base_search_seconds * (1.0 + 0.25 * priority_w))
            search_mv = self.searcher.move(board)
            if search_mv is not None and hasattr(env, "move_to_action"):
                try:
                    cand_act = int(env.move_to_action(search_mv))
                    if cand_act in valid_actions:
                        chosen = cand_act
                except Exception:
                    chosen = None

            cold_from_search = max(-1.0, min(1.0, float(getattr(self.searcher, "last_score", 0)) / 900.0))
            self.last_cold_eval = cold_from_search
        else:
            _, cold_from_search = self.predict_cold(env)
            self.last_cold_eval = cold_from_search

        policy_target = np.zeros(self.action_size, dtype=np.float32)
        if chosen is None:
            fallback_action = int(valid_actions[0]) if valid_actions else 0
            policy_target[fallback_action] = 1.0
            chosen = (
                self._refine_with_layers(env, policy_target, valid_actions, fallback_action, exec_state)
                if use_five_layer_chain
                else fallback_action
            )
        else:
            policy_target[chosen] = 1.0
            if use_five_layer_chain and board is not None and hasattr(env, "action_to_move"):
                chosen_mv = env.action_to_move(chosen)
                rep_pen = self._repetition_penalty(board, chosen_mv)
                if rep_pen < 0 and len(valid_actions) > 1:
                    alt_moves = [
                        env.action_to_move(a)
                        for a in valid_actions
                        if a != chosen and self._repetition_penalty(board, env.action_to_move(a)) == 0.0
                    ]
                    if alt_moves:
                        alt_decision = self.five_layer_engine.choose_from_three_possibilities(board, alt_moves[:3])
                        if alt_decision.get("winner"):
                            chosen = int(env.move_to_action(chess.Move.from_uci(alt_decision["winner"]["my_move_1"])))
                            policy_target = np.zeros(self.action_size, dtype=np.float32)
                            policy_target[chosen] = 1.0
                final_mv = env.action_to_move(chosen)
                self.last_5layer_decision = {
                    "winner": {
                        "my_move_1": final_mv.uci(),
                        "opp_reply_1": "SEARCH_PV",
                        "my_counter_2": None,
                        "opp_reply_2": None,
                        "my_final_3": None,
                        "chain_path": f"{final_mv.uci()} (AlphaBeta cold_cp={getattr(self.searcher, 'last_score', 0)})",
                        "score": round(self.last_cold_eval, 4),
                        "intent_stage": exec_state.get("attention_focus", "COLD_SEARCH"),
                        "intent_reason": exec_state.get("hypothesis", "alpha-beta tactical/positional search"),
                        "iterations_run": 1,
                    },
                    "possibilities": [],
                }
            else:
                self.last_5layer_decision = None

        if board is not None:
            self.recent_fens.append(fen_key)

        confidence = float(self.last_cold_eval) if math.isfinite(float(self.last_cold_eval)) else 0.0
        self.last_root_value = confidence

        winner = self.last_5layer_decision.get("winner") if self.last_5layer_decision else None
        if board is not None and hasattr(self.personality_core, "build_turn_personality"):
            try:
                self.last_personality = self.personality_core.build_turn_personality(self, board, winner)
            except Exception:
                self.last_personality = {
                    "temperament": "Focused Strategist",
                    "focus_reason": exec_state.get("hypothesis", "cold search"),
                    "memories": len(self.memory),
                }

        realization_snap["ideal_ambition"] = ambition_snap
        realization_snap["fear_of_losing"] = fear_snap
        realization_snap["executive_referee"] = exec_state
        if winner:
            realization_snap["five_layer_winner"] = winner
        if self.last_opponent_report:
            realization_snap["opponent_mind"] = self.last_opponent_report
        if self.last_personality:
            realization_snap["personality"] = self.last_personality

        if hasattr(self.self_observatory, "record_turn"):
            try:
                self.self_observatory.record_turn(
                    episode_id=episode_id,
                    turn_idx=turn_idx,
                    chosen_action=chosen,
                    prior_probs=policy_target,
                    mcts_policy=policy_target,
                    value_estimate=confidence,
                    simulations_used=1,
                    realization_state=realization_snap,
                    drive_state=drive_snap,
                    action_label=action_label_fn(chosen) if action_label_fn else None,
                )
            except Exception:
                pass

        return chosen, policy_target, confidence

    def after_my_move(self, env):
        board = getattr(env, "board", None)
        if board is not None and not board.is_game_over(claim_draw=True):
            if hasattr(self.opponent_mind, "set_expectation"):
                self.opponent_mind.set_expectation(board)

    def register_opponent_turn(self, board_before_opp, actual_move, board_after_opp):
        if board_before_opp is None or actual_move is None or board_after_opp is None:
            return None
        if hasattr(self.opponent_mind, "observe_opponent_move"):
            report = self.opponent_mind.observe_opponent_move(board_before_opp, actual_move, board_after_opp)
            self.last_opponent_report = report
            return report
        return None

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
        if hasattr(self.self_observatory, "reset_episode"):
            self.self_observatory.reset_episode()
        if hasattr(self.opponent_mind, "expected_move_uci"):
            self.opponent_mind.expected_move_uci = None

        outcome = float(final_outcome)

        # Keep true game outcome across our recorded moves without flipping alternating signs
        for rec in reversed(episode_records):
            rec["actual_value"] = outcome
            self.memory.append((rec["state"], rec["policy_target"], rec["actual_value"]))

        if self.strategy_memory is not None and (my_history or opp_history):
            if hasattr(self.strategy_memory, "learn_from_completed_game"):
                self.strategy_memory.learn_from_completed_game(my_history or [], opp_history or [], final_outcome)

        if self.executive_referee is not None and (my_trace or opp_trace):
            self.executive_referee.memory.record_episode(
                episode_id=episode_id,
                final_outcome=final_outcome,
                my_trace=my_trace or [],
                opp_trace=opp_trace or [],
            )

        ambition_report = self.ideal_ambition.record_episode(final_outcome) or {}
        ambition_gap = float(ambition_report.get("ambition_gap", 0.5))
        fear_report = self.fear_of_losing.record_outcome(final_outcome, ambition_gap=ambition_gap) or {}
        realization_report = self.self_realization.observe_episode(episode_records, final_outcome, base_simulations) or {}

        awareness_pressure = float(ambition_report.get("awareness_pressure", 0.0))
        awareness_boost = float(fear_report.get("awareness_boost", 0.0))
        awareness_urgency = min(1.0, awareness_pressure * 0.5 + awareness_boost)
        if awareness_urgency > 0.25 and hasattr(self.self_realization, "adaptive_c_puct"):
            self.self_realization.adaptive_c_puct = min(
                2.5, round(self.self_realization.adaptive_c_puct + 0.05 * awareness_urgency, 2)
            )
        realization_report["awareness_urgency"] = round(awareness_urgency, 3)
        realization_report["ideal_ambition"] = ambition_report
        realization_report["fear_of_losing"] = fear_report

        drive_report = self.success_drive.record_outcome(final_outcome, base_simulations) or {}
        amb_boost = float(ambition_report.get("ambition_drive_boost", ambition_report.get("drive_boost", 1.0)))
        frustration = float(fear_report.get("frustration", 0.0))
        base_mult = float(getattr(self.success_drive, "drive_multiplier", 1.0))
        combined_boost = min(2.2, round(base_mult * amb_boost * (1.0 + 0.25 * frustration), 2))
        if hasattr(self.success_drive, "drive_multiplier"):
            self.success_drive.drive_multiplier = combined_boost
        drive_report["drive_multiplier"] = combined_boost
        drive_report["ambition_gap"] = ambition_gap
        drive_report["frustration"] = frustration

        pers_snap = self.last_personality or {
            "temperament": "Curious Learner",
            "focus_reason": "evaluating alpha-beta lines",
            "memories": len(self.memory),
        }
        if hasattr(self.personality_core, "reflect_after_game"):
            try:
                self.last_reflection = self.personality_core.reflect_after_game(
                    final_outcome, len(episode_records), pers_snap
                )
            except Exception:
                self.last_reflection = {"outcome": final_outcome, "turns": len(episode_records)}
        realization_report["personality"] = pers_snap
        realization_report["reflection"] = self.last_reflection
        if self.last_executive_state:
            realization_report["executive_referee"] = self.last_executive_state

        train_epochs = self.fear_of_losing.learning_urgency_epochs(epochs) if hasattr(self.fear_of_losing, "learning_urgency_epochs") else epochs
        loss = 0.0
        if len(self.memory) >= batch_size:
            self.net.train()
            for _ in range(max(1, int(train_epochs))):
                batch = random.sample(self.memory, batch_size)
                states = torch.tensor(np.array([b[0] for b in batch])).to(self.device)
                t_pis = torch.tensor(np.array([b[1] for b in batch])).to(self.device)
                t_vs = torch.tensor(np.array([b[2] for b in batch], dtype=np.float32)).unsqueeze(1).to(self.device)

                logits, pred_v = self.net(states)
                total = F.mse_loss(pred_v, t_vs) + (-torch.sum(t_pis * F.log_softmax(logits, dim=-1), dim=-1).mean())
                self.optimizer.zero_grad()
                total.backward()
                self.optimizer.step()
                loss += total.item()

            loss /= max(1, int(train_epochs))
            torch.save(self.net.state_dict(), self.weights_path)
            self.save_memory(self.memory_path)

        try:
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
        except Exception:
            pass

        return loss, realization_report, drive_report
