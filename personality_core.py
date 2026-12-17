import chess


class BrainPersonalityCore:
    """
    Combines all cognitive and emotional modules into one unified personality
    with a readable temperament, current goal, and post-game reflection.
    """

    def build_turn_personality(self, brain, board: chess.Board, winner_chain: dict | None = None) -> dict:
        ambition = brain.ideal_ambition.summary() if hasattr(brain, "ideal_ambition") else {}
        fear = brain.fear_of_losing.summary() if hasattr(brain, "fear_of_losing") else {}
        drive = brain.success_drive.summary(20) if hasattr(brain, "success_drive") else {}
        realization = brain.self_realization.summary(20) if hasattr(brain, "self_realization") else {}

        frustration = float(fear.get("frustration", 0.0))
        ambition_gap = float(ambition.get("ambition_gap", 0.5))
        awareness = float(realization.get("self_awareness_score", 0.5))
        drive_mult = float(drive.get("drive_multiplier", 1.0))

        # Turn numbers into a clear personality temperament
        if frustration >= 0.65 and awareness < 0.25:
            temperament = "Determined Under Pressure (high urgency, rebuilding accuracy)"
        elif ambition_gap >= 0.6 and drive_mult >= 1.3:
            temperament = "Hungry Challenger (pushing for targets and breakthroughs)"
        elif awareness >= 0.45:
            temperament = "Composed Strategist (measured, self-aware, chain-focused)"
        else:
            temperament = "Curious Learner (testing lines and building experience)"

        stage = (winner_chain or {}).get("intent_stage", "ACTIVE PLAY")
        reason = (winner_chain or {}).get("intent_reason", "evaluating 5-step chains")
        chain_path = (winner_chain or {}).get("chain_path", "n/a")

        return {
            "temperament": temperament,
            "stage": stage,
            "focus_reason": reason,
            "chain_path": chain_path,
            "awareness": awareness,
            "frustration": round(frustration, 2),
            "drive": round(drive_mult, 2),
            "memories": len(getattr(brain, "memory", [])),
        }

    def reflect_after_game(self, final_outcome: float, moves_played: int, personality_snap: dict) -> str:
        if final_outcome > 0:
            return (
                f"Won in {moves_played} moves as a '{personality_snap['temperament']}' "
                f"by following '{personality_snap['focus_reason']}'."
            )
        if final_outcome == 0:
            return (
                f"Drew in {moves_played} moves as a '{personality_snap['temperament']}'. "
                f"Held together, but needed sharper winning targets to convert."
            )
        return (
            f"Lost in {moves_played} moves as a '{personality_snap['temperament']}'. "
            f"Last focus was '{personality_snap['focus_reason']}' with {personality_snap['memories']} saved memories."
        )
