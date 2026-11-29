"""Speculative decoding: the draft proposes, the target verifies in one pass.

Methods, all lossless:

  "standard"            Leviathan et al. (2023). Draft and target share a vocabulary.
  "superword"           Ours. The draft uses the SuperBPE vocabulary; each superword
                        expands to several target tokens. The first is checked
                        against the first-token marginal, later ones against the
                        length-aware rows (see drafting.py / verification.py).
  "superword_pointmass" Same, but later tokens of a superword are checked against
                        a point mass. Accepts less often; kept as an ablation of
                        the verification rule.
  "exact_match"         Timor et al. (2025) string-level exact match, our fallback
                        that works for any draft tokenizer. With retokenize=True the
                        draft's text is re-encoded with the target tokenizer, as in
                        the paper; with retokenize=False the superword expansions
                        are used directly, which isolates the effect of the
                        verification rule.

CONTROL_METHODS are deliberately NOT lossless. They exist only so the
empirical losslessness check (eval/lossless.py) can show it detects a bug:
  "control_wrong_marginal"  first-token row ignores superwords' mass.

One round:
  1. Re-tokenize the current text (target ids) into draft ids. For a SuperBPE
     draft this can merge recently accepted tokens into superwords.
  2. The draft proposes target tokens (a fixed number of bytes).
  3. The target scores the context plus all proposed tokens in one forward
     pass, and the verifier accepts a prefix and samples one more token.
Both models' KV caches are rolled back automatically: CachedLM keeps only the
cached prefix that still matches the new sequence (see kv_cache.py).
"""

from __future__ import annotations

import time

import torch

from superspec.decoding.autoregressive import synchronize
from superspec.decoding.drafting import Drafter, Proposal
from superspec.decoding.kv_cache import CachedLM
from superspec.decoding.result import GenerationResult, count_bytes
from superspec.decoding.sampling import SamplingConfig
from superspec.decoding.verification import verify_exact_match, verify_rejection

METHODS = ("standard", "superword", "superword_pointmass", "exact_match")
CONTROL_METHODS = ("control_wrong_marginal",)
SUPERWORD_METHODS = ("superword", "superword_pointmass", "control_wrong_marginal")

# Which q rows the drafter builds for each method (see drafting.ROW_RULES).
ROWS_FOR_METHOD = {
    "standard": "length_aware",          # no superwords, so only first-token rows
    "superword": "length_aware",
    "superword_pointmass": "point_mass",
    "exact_match": "none",               # needs no draft probabilities
    "control_wrong_marginal": "wrong_marginal",
}


class SpeculativeDecoder:
    def __init__(
        self,
        target: CachedLM,
        target_vocab,
        draft: CachedLM,
        draft_vocab,
        method: str,
        sampling: SamplingConfig,
        stop_ids: set[int],
        max_draft_bytes: int = 32,
        max_draft_steps: int = 16,
        max_target_tokens_per_round: int = 64,
        retokenize: bool = True,
        time_phases: bool = False,
        draft_stop_below: float = 0.0,
        draft_temperature_scale: float = 1.0,
        superword_bonus: float = 0.0,
        redraw: bool = False,
        draft_cost_multiplier: int = 1,
    ):
        if method not in METHODS + CONTROL_METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        if method == "standard" and draft_vocab.vocab_size != target_vocab.vocab_size:
            raise ValueError("'standard' needs the draft to use the target vocabulary; "
                             "use 'superword' or 'exact_match' for a SuperBPE draft")
        if method in SUPERWORD_METHODS and not hasattr(draft_vocab, "merges"):
            raise ValueError(f"{method!r} needs a SuperBPE draft vocabulary")

        self.target = target
        self.target_vocab = target_vocab
        self.draft_vocab = draft_vocab
        self.drafter = Drafter(draft, draft_vocab, target_vocab.vocab_size,
                               rows=ROWS_FOR_METHOD[method], superword_bonus=superword_bonus,
                               cost_multiplier=draft_cost_multiplier)
        # After a rejection, re-draw the rejected draft token given the target's own token
        # and open the next round with the rest of that superword (Drafter.redraw). Costs
        # no draft pass. Only meaningful for the two superword methods.
        self.redraw = redraw and method in ("superword", "superword_pointmass")
        self.method = method
        self.sampling = sampling
        self.stop_ids = set(stop_ids)
        self.max_draft_bytes = max_draft_bytes
        self.max_draft_steps = max_draft_steps
        self.max_target_tokens_per_round = max_target_tokens_per_round
        self.retokenize = retokenize
        # End a proposal after the first token the draft was unsure about (see Drafter.propose).
        self.draft_stop_below = draft_stop_below
        # The draft may sample at its own temperature (target temperature x this factor). The
        # verifier is given the distribution the draft really sampled from, so any value is
        # lossless; values other than 1 can match the target better if the draft is miscalibrated.
        self.draft_sampling = sampling if sampling.greedy or draft_temperature_scale == 1.0 else \
            SamplingConfig(temperature=sampling.temperature * draft_temperature_scale,
                           top_p=sampling.top_p)
        # Sync the GPU between phases to time each one. This adds latency that the
        # autoregressive baseline does not pay, so leave it off for speed numbers.
        self.time_phases = time_phases

    def _now(self, force_sync: bool = False) -> float:
        if self.time_phases or force_sync:
            synchronize(self.target.device)
        return time.perf_counter()

    def _to_target_strings(self, proposal: Proposal, max_tokens: int) -> Proposal:
        """For exact_match: decode the draft's text and re-encode it with the target
        tokenizer. Exact match needs no draft probabilities, so q_rows are dropped."""
        text = b"".join(self.draft_vocab.token_bytes(w) for w in proposal.draft_tokens)
        target_tokens = self.target_vocab.encode(text.decode("utf-8", errors="replace"))
        target_tokens = target_tokens[:max_tokens]
        return Proposal(target_tokens=target_tokens, q_rows=[None] * len(target_tokens),
                        draft_tokens=proposal.draft_tokens,
                        source=[0] * len(target_tokens),   # no exact mapping after re-encoding
                        num_bytes=proposal.num_bytes, num_steps=proposal.num_steps)

    def generate(self, prompt: list[int], max_new_tokens: int,
                 generator: torch.Generator | None = None) -> GenerationResult:
        """Generate up to `max_new_tokens` target tokens after `prompt` (target ids)."""
        self.target.reset()
        self.drafter.lm.reset()
        result = GenerationResult(prompt_length=len(prompt), tokens=[], num_bytes=0, wall_time=0)
        tokens = list(prompt)
        round_starts: list[tuple[int, int]] = []   # (len(tokens) at round start, tokens proposed)
        pending = None        # from a re-draw: (draft context, target tokens, q rows)
        start = self._now(force_sync=True)

        while len(tokens) - len(prompt) < max_new_tokens:
            remaining = max_new_tokens - (len(tokens) - len(prompt))
            # A round outputs up to (proposed + 1) tokens, so propose at most remaining - 1.
            max_tokens = min(self.max_target_tokens_per_round, remaining - 1)

            t0 = self._now()
            head_tokens, head_rows = [], []
            if pending is not None and len(pending[1]) <= max_tokens:
                draft_context, head_tokens, head_rows = pending
            else:
                draft_context = self.draft_vocab.from_target_ids(tokens)
            pending = None
            head_bytes = count_bytes(self.target_vocab, head_tokens, self.stop_ids)
            t1 = self._now()
            drafted = self.drafter.propose(
                draft_context, self.draft_sampling, generator,
                max_bytes=max(1, self.max_draft_bytes - head_bytes),
                max_steps=self.max_draft_steps, max_target_tokens=max_tokens - len(head_tokens),
                stop_ids=self.stop_ids, stop_below=self.draft_stop_below)
            proposal = drafted
            if head_tokens:       # the re-drawn tokens come first; they belong to no draft pass
                proposal = Proposal(
                    target_tokens=list(head_tokens) + drafted.target_tokens,
                    q_rows=list(head_rows) + drafted.q_rows,
                    draft_tokens=drafted.draft_tokens,
                    source=[-1] * len(head_tokens) + drafted.source,
                    num_bytes=head_bytes + drafted.num_bytes, num_steps=drafted.num_steps,
                    step_scores=drafted.step_scores)
            t2 = self._now()
            if self.method == "exact_match" and self.retokenize:
                proposal = self._to_target_strings(proposal, max_tokens)
            t2b = self._now()

            k = len(proposal)
            # The output layer can have more rows than the tokenizer has ids (OLMo-2:
            # 100,352 vs ~100,280); the extra rows are padding, never real tokens.
            target_logits = self.target.logits(tokens + proposal.target_tokens, k + 1)
            target_logits = target_logits[:, : self.target_vocab.vocab_size]
            t3 = self._now()

            if self.method == "exact_match":
                accepted, next_token = verify_exact_match(target_logits, proposal,
                                                          self.sampling, generator)
            else:
                accepted, next_token = verify_rejection(target_logits, proposal,
                                                        self.sampling, generator)
            new = proposal.target_tokens[:accepted] + [next_token]

            # Stop at the first stop token (it may also be an accepted draft token).
            stopped = False
            for i, t in enumerate(new):
                if t in self.stop_ids:
                    new, stopped = new[: i + 1], True
                    break
            tokens.extend(new)
            if self.redraw and not stopped and accepted < k and proposal.source[accepted] >= 0:
                # The token at `accepted` was rejected and replaced by next_token. It was token
                # j of draft token s; re-draw that draft token given its accepted part + next_token.
                s = proposal.source[accepted]
                j = accepted - proposal.source.index(s)
                prefix = tuple(self.draft_vocab.expand(drafted.draft_tokens[s])[:j]) + (next_token,)
                again = self.drafter.redraw(drafted.step_scores[s], self.draft_sampling.greedy,
                                            prefix, generator)
                if again is not None:
                    w, rest, rows = again
                    pending = (draft_context + drafted.draft_tokens[:s] + [w], list(rest), rows)
            if head_tokens:
                result.redraw_rounds += 1
                result.redraw_tokens += len(head_tokens)
                result.redraw_accepted += min(accepted, len(head_tokens))
            t4 = self._now()

            result.rounds += 1
            result.draft_steps += proposal.num_steps
            result.proposed_tokens += k
            result.accepted_tokens += accepted
            result.proposed_bytes += count_bytes(self.target_vocab, proposal.target_tokens,
                                                 self.stop_ids)
            result.accepted_bytes += count_bytes(self.target_vocab,
                                                 proposal.target_tokens[:accepted], self.stop_ids)
            result.accepted_per_round.append(accepted)
            round_starts.append((len(tokens) - len(new), k))
            result.draft_time += t2 - t1
            result.target_time += t3 - t2b
            result.overhead_time += (t1 - t0) + (t2b - t2) + (t4 - t3)
            if stopped:
                break

        result.wall_time = self._now(force_sync=True) - start
        result.tokens = tokens[len(prompt):][:max_new_tokens]
        result.num_bytes = count_bytes(self.target_vocab, result.tokens, self.stop_ids)
        self._round_start_stats(result, tokens, round_starts)    # after timing has stopped
        return result

    def _round_start_stats(self, result: GenerationResult, tokens: list[int],
                           round_starts: list[tuple[int, int]]) -> None:
        """Split rounds by whether they started mid-superword (see GenerationResult)."""
        full = self.draft_vocab.from_target_ids(tokens)
        for (n, proposed), accepted in zip(round_starts, result.accepted_per_round):
            if proposed == 0:
                continue
            context = self.draft_vocab.from_target_ids(tokens[:n])
            kind = "clean" if full[: len(context)] == context else "mid"
            setattr(result, f"rounds_{kind}", getattr(result, f"rounds_{kind}") + 1)
            setattr(result, f"first_accepted_{kind}",
                    getattr(result, f"first_accepted_{kind}") + (accepted >= 1))
            setattr(result, f"accepted_tokens_{kind}",
                    getattr(result, f"accepted_tokens_{kind}") + accepted)
