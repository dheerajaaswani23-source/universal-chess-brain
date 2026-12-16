import math
import os
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from self_realization import SelfRealizationModule
from success_drive import SuccessDriveModule
from self_observatory import SelfObservatoryModule
from ideal_ambition import IdealAmbitionModule
from fear_of_losing import FearOfLosingModule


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
    def __init__(self, state_shape: tuple, action_size: int, weights_path="brain_weights.pt", lr=1e-3):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.action_size = action_size
        self.weights_path = weights_path
        self.net = PolicyValueNet(state_shape, action_size).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=1e-4)
        self.memory = deque(maxlen=20000)

        self.ideal_ambition = IdealAmbitionModule()
        self.fear_of_losing = FearOfLosingModule()
        self.self_realization = SelfRealizationModule()
        self.success_drive = SuccessDriveModule()
        self.self_observatory = SelfObservatoryModule()
        self.last_root_value = None

        if os.path.exists(weights_path):
            self.net.load_state_dict(torch.load(weights_path, map_location=self.device))

    def save_memory(self, memory_path: str = "memory_buffer.pt"):
        """Saves past game board memories to disk so they survive across sessions."""
        torch.save(list(self.memory), memory_path)

    def load_memory(self, memory_path: str = "memory_buffer.pt") -> int:
        """Loads saved game memories back into the brain when starting a session."""
        if os.path.exists(memory_path):
            try:
                loaded = torch.load(memory_path, map_location="cpu", weights_only=False)
                self.memory.clear()
                for item in loaded[-self.memory.maxlen:]:
                    self.memory.append(item)
                return len(self.memory)
            except Exception:
                return 0
        return 0

    def _shape_combined_value(self, raw_value: float) -> float:
        v = self.fear_of_losing.shape_value(raw_value)
        return self.success_drive.shape_value(v)

    @torch.no_grad()
    def predict(self, env, heuristic_eval_fn=None):
        self.net.eval()
        t = torch.tensor(env.get_encoded_state()).unsqueeze(0).to(self.device)
        logits, val = self.net(t)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        valid = env.get_valid_actions()
        mask = np.zeros(self.action_size, dtype=np.float32)
        mask[valid] = 1.0
        probs *= mask
        s = float(probs.sum())
        if s > 0:
            probs /= s
        else:
            probs[valid] = 1.0 / len(valid)
        shaped_probs = self.success_drive.shape_policy_scores(probs, valid)

        net_val = float(val.item())
        if heuristic_eval_fn is not None:
            heur_val = float(heuristic_eval_fn(env))
            blended_val = 0.5 * net_val + 0.5 * heur_val
        else:
            blended_val = net_val

        shaped_val = self._shape_combined_value(blended_val)
        return shaped_probs, shaped_val

    def think(
        self,
        env,
        base_simulations: int = 60,
        temperature: float = 0.1,
        episode_id: int = 0,
        turn_idx: int = 0,
        action_label_fn=None,
        heuristic_eval_fn=None,
    ):
        prior_probs, root_eval = self.predict(env, heuristic_eval_fn=heuristic_eval_fn)
        c_puct = self.self_realization.adaptive_c_puct + self.fear_of_losing.exploration_boost()
        rec_sims = self.self_realization.recommended_simulations(base_simulations)
        driven_sims = self.success_drive.compute_turn_simulations(rec_sims, root_eval, self.last_root_value)
        sims = max(16, int(round(driven_sims * self.fear_of_losing.simulation_boost())))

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
                c_probs, leaf_v = self.predict(sim_env, heuristic_eval_fn=heuristic_eval_fn)
                for a in sim_env.get_valid_actions():
                    node.children[a] = MCTSNode(prior=float(c_probs[a]))
                v = leaf_v
            else:
                v = self._shape_combined_value(-reward)

            for n in reversed(path):
                n.visits += 1
                n.value_sum += v
                v = -v

        counts = np.zeros(self.action_size, dtype=np.float64)
        for a, child in root.children.items():
            counts[a] = child.visits

        total_visits = float(counts.sum())
        if temperature is None or temperature <= 1e-3 or total_visits <= 0:
            chosen = int(np.argmax(counts)) if total_visits > 0 else int(random.choice(valid_actions))
        else:
            max_c = float(counts.max())
            scaled = np.clip(counts / max(max_c, 1e-12), 0.0, 1.0)
            p = scaled ** (1.0 / float(temperature))
            p[~np.isfinite(p)] = 0.0
            p_sum = float(p.sum())
            if p_sum > 0:
                p /= p_sum
                chosen = int(np.random.choice(self.action_size, p=p))
            else:
                chosen = int(np.argmax(counts))

        policy_target = (counts / max(total_visits, 1.0)).astype(np.float32)
        confidence = float(-root.q_value)
        if not math.isfinite(confidence):
            confidence = 0.0
        self.last_root_value = confidence

        realization_snap = self.self_realization.summary(base_simulations)
        realization_snap["ideal_ambition"] = self.ideal_ambition.summary()
        realization_snap["fear_of_losing"] = self.fear_of_losing.summary()

        label = action_label_fn(chosen) if action_label_fn else None
        self.self_observatory.record_turn(
            episode_id=episode_id,
            turn_idx=turn_idx,
            chosen_action=chosen,
            prior_probs=prior_probs,
            mcts_policy=policy_target,
            value_estimate=confidence,
            simulations_used=sims,
            realization_state=realization_snap,
            drive_state=self.success_drive.summary(base_simulations),
            action_label=label,
        )
        return chosen, policy_target, confidence

    def self_modify(self, episode_records: list[dict], final_outcome: float, base_simulations: int = 60, batch_size: int = 32, epochs: int = 3):
        self.self_observatory.reset_episode()
        outcome = float(final_outcome)
        for rec in reversed(episode_records):
            rec["actual_value"] = self._shape_combined_value(outcome)
            self.memory.append((rec["state"], rec["policy_target"], rec["actual_value"]))
            outcome = -outcome

        ambition_report = self.ideal_ambition.record_episode(final_outcome)
        fear_report = self.fear_of_losing.record_outcome(final_outcome, ambition_gap=ambition_report["ambition_gap"])

        realization_report = self.self_realization.observe_episode(episode_records, final_outcome, base_simulations)
        awareness_urgency = min(1.0, ambition_report["awareness_pressure"] * 0.5 + fear_report["awareness_boost"])
        if awareness_urgency > 0.25:
            self.self_realization.adaptive_c_puct = min(2.5, round(self.self_realization.adaptive_c_puct + 0.05 * awareness_urgency, 2))
        realization_report["awareness_urgency"] = round(awareness_urgency, 3)
        realization_report["ideal_ambition"] = ambition_report
        realization_report["fear_of_losing"] = fear_report

        drive_report = self.success_drive.record_outcome(final_outcome, base_simulations)
        amb_boost = float(ambition_report.get("ambition_drive_boost", ambition_report.get("drive_boost", 1.0)))
        combined_boost = min(2.2, round(self.success_drive.drive_multiplier * amb_boost * (1.0 + 0.25 * fear_report["frustration"]), 2))
        self.success_drive.drive_multiplier = combined_boost
        drive_report["drive_multiplier"] = combined_boost
        drive_report["ambition_gap"] = ambition_report["ambition_gap"]
        drive_report["frustration"] = fear_report["frustration"]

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
            self.save_memory("memory_buffer.pt")

        return loss, realization_report, drive_report
