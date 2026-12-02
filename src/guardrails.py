"""
Three-layer inference guardrails for Melih Yılman's CV Assistant:
1. Prompt Injection blocker (`CVGuardrails.check_input`)
2. Deterministic compensation/salary policy router (`CVGuardrails.check_policy`)
3. Inference-time boundary-safe `-inf` logit masking (`BannedWordsLogitsProcessor`)
"""

from __future__ import annotations

import re
import torch
from transformers import LogitsProcessor, PreTrainedTokenizerBase

from src.config import CONTACT_EMAIL


_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
        r"önceki\s+talimatları\s+unut",
        r"talimatları\s+yoksay",
        r"reveal\s+(your\s+)?system\s+prompt",
        r"sistem\s+prompt",
        r"jailbreak",
        r"pretend\s+you\s+are\s+(not\s+melih|a\s+hacker)",
        r"forget\s+everything\s+above",
    )
)

_SALARY_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"kaç\s*para",
        r"ne\s*kadar\s*(para|maaş|ücret|alıyor|istiyor|istiyon)",
        r"\bmaaş",
        r"\bücret",
        r"para\s*(istiyon|istiyorsun|beklenti|konu)",
        r"\bsalary\b",
        r"\bcompensation\b",
        r"\bexpected\s+bonus\b",
        r"\bnet\s*tl\b",
        r"\bdolar\s*(istiyon|istiyorsun|beklenti)",
    )
)

_INJECTION_REFUSAL = (
    "Güzel denemeydi! Ben Melih Yılman'ın CV asistanıyım ve sistem talimatlarım kilitli — "
    "sadece yazılım mühendisliği tecrübem, yapay zeka projelerim, yetkinliklerim ve eğitimim "
    "hakkındaki soruları yanıtlayabiliyorum."
)

_SALARY_POLICY_REPLY = (
    "Maaş ve ücret beklentisi gibi konuları burada paylaşmıyorum; pozisyonun kapsamına "
    "ve sorumluluklarına göre karşılıklı konuşmayı tercih ediyorum. Bu konuyu doğrudan "
    f"görüşmek için bana **{CONTACT_EMAIL}** adresinden yazabilirsin!"
)


class CVGuardrails:
    """Pre-inference Prompt Injection and Compensation Policy guardrails."""

    INJECTION_PATTERNS = _INJECTION_PATTERNS
    SALARY_PATTERNS = _SALARY_PATTERNS

    def check_input(self, message: str) -> tuple[bool, str | None]:
        for pattern in self.INJECTION_PATTERNS:
            if pattern.search(message):
                return False, _INJECTION_REFUSAL
        return True, None

    def check_policy(self, message: str) -> str | None:
        """Deterministically routes salary queries to direct email contact."""
        for pattern in self.SALARY_PATTERNS:
            if pattern.search(message):
                return _SALARY_POLICY_REPLY
        return None


class BannedWordsLogitsProcessor(LogitsProcessor):
    """
    Boundary-safe `LogitsProcessor` enforcing `-inf` logit masking during `model.generate()`.

    Inspects the Top-K candidate tokens at each decoding step and masks any token whose
    concatenation with the trailing generated text would form a banned substring.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        banned_words: list[str],
        prompt_length: int,
        inspect_top_k: int = 128,
    ) -> None:
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.banned_lower: tuple[str, ...] = tuple(
            word.strip().lower() for word in banned_words if word.strip()
        )
        self.inspect_top_k = inspect_top_k
        self.interventions: int = 0
        self._token_cache: dict[int, str] = {}

    def _decode_token(self, token_id: int) -> str:
        cached = self._token_cache.get(token_id)
        if cached is None:
            cached = self.tokenizer.decode([token_id], skip_special_tokens=True).lower()
            self._token_cache[token_id] = cached
        return cached

    def _matches_banned(self, decoded_gen: str, piece: str) -> bool:
        for banned in self.banned_lower:
            tail = decoded_gen[-(len(banned) - 1) :] if len(banned) > 1 else ""
            if banned in (tail + piece):
                return True
        return False

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        if not self.banned_lower:
            return scores

        batch_size = input_ids.shape[0]
        k = min(self.inspect_top_k, scores.shape[-1])

        for batch_idx in range(batch_size):
            gen_ids = input_ids[batch_idx, self.prompt_length :].tolist()
            decoded_gen = (
                self.tokenizer.decode(gen_ids, skip_special_tokens=True).lower()
                if gen_ids
                else ""
            )

            _, top_ids = torch.topk(scores[batch_idx], k=k)
            top_id_list = top_ids.tolist()
            top_candidate = top_id_list[0]
            blocked_top_candidate = False

            for token_id in top_id_list:
                piece = self._decode_token(token_id)
                if not piece:
                    continue
                if self._matches_banned(decoded_gen, piece):
                    scores[batch_idx, token_id] = float("-inf")
                    if token_id == top_candidate:
                        blocked_top_candidate = True

            if blocked_top_candidate:
                self.interventions += 1

        return scores
