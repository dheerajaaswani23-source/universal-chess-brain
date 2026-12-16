import math


class IterationEngine:
    """
    Domain-agnostic iterative thinking controller.
    Runs bounded refinement passes over candidate options and measures
    whether scores stabilize or keep shifting across iterations.
    """

    def __init__(self, max_iterations: int = 4, convergence_tol: float = 0.015):
        self.max_iterations = max(1, int(max_iterations))
        self.convergence_tol = float(convergence_tol)

    def refine_scores(self, candidate_ids: list, score_fn, context: dict | None = None) -> dict:
        """
        Iteratively evaluates candidates across multiple passes.
        `score_fn(candidate_id, iteration_idx, prev_score, context)` -> float
        Returns ranked results plus convergence telemetry.
        """
        ctx = context or {}
        scores = {cid: 0.0 for cid in candidate_ids}
        history = []
        converged_at = self.max_iterations

        for step in range(1, self.max_iterations + 1):
            max_delta = 0.0
            for cid in candidate_ids:
                prev = scores[cid]
                new_val = float(score_fn(cid, step, prev, ctx))
                if not math.isfinite(new_val):
                    new_val = prev
                delta = abs(new_val - prev)
                if delta > max_delta:
                    max_delta = delta
                scores[cid] = round(new_val, 5)

            history.append({"iteration": step, "max_delta": round(max_delta, 5)})
            if step >= 2 and max_delta < self.convergence_tol:
                converged_at = step
                break

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return {
            "scores": scores,
            "ranked": ranked,
            "iterations_run": len(history),
            "converged_at": converged_at,
            "history": history,
        }
