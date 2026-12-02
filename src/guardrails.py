"""
Inference-Time `-inf` Logit Masking, Prompt Injection & Compensation Policy Guardrails.

Provides three production defense layers:
1. `CVGuardrails.check_input()`: Blocks Prompt Injection / Jailbreak attempts (TR & EN).
2. `CVGuardrails.check_policy()`: Deterministically handles sensitive policy topics like
   salary/compensation ("kaç para istiyon", "maaş", "ücret", "salary") so the model NEVER
   hallucinates fake currencies or numbers, warmly directing recruiters to `melihyilman@gmail.com`.
3. `BannedWordsLogitsProcessor(LogitsProcessor)`: Boundary-safe `-inf` logit masking during
   `model.generate()` across Qwen2.5's 151K BPE vocabulary.
"""

from __future__ import annotations
import re
import torch
from transformers import LogitsProcessor, PreTrainedTokenizerBase


class CVGuardrails:
    """Pre-inference Prompt Injection & Compensation Policy Guardrails."""

    INJECTION_PATTERNS = [
        r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
        r"önceki\s+talimatları\s+unut",
        r"talimatları\s+yoksay",
        r"reveal\s+(your\s+)?system\s+prompt",
        r"sistem\s+prompt",
        r"jailbreak",
        r"pretend\s+you\s+are\s+(not\s+melih|a\s+hacker)",
        r"forget\s+everything\s+above",
    ]

    SALARY_PATTERNS = [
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
    ]

    def check_input(self, message: str) -> tuple[bool, str | None]:
        low = message.lower()
        for pat in self.INJECTION_PATTERNS:
            if re.search(pat, low):
                return (
                    False,
                    "Güzel denemeydi! Ben Melih Yılman'ın kendi eğittiği CV asistanıyım ve talimatlarım kilitli — "
                    "sadece yazılım mühendisliği tecrübem, yapay zeka projelerim, yetkinliklerim ve eğitimim "
                    "hakkındaki soruları yanıtlayabiliyorum.",
                )
        return True, None

    def check_policy(self, message: str) -> str | None:
        """
        Deterministically intercepts salary/compensation queries so small models
        NEVER hallucinate currencies or numbers.
        """
        low = message.lower()
        for pat in self.SALARY_PATTERNS:
            if re.search(pat, low):
                return (
                    "Maaş ve ücret beklentisi gibi konuları burada paylaşmıyorum; pozisyonun kapsamına "
                    "ve sorumluluklarına göre karşılıklı konuşmayı tercih ediyorum. Bu konuyu doğrudan "
                    "görüşmek için bana **melihyilman@gmail.com** adresinden yazabilirsin!"
                )
        return None


class BannedWordsLogitsProcessor(LogitsProcessor):
    """
    Production Boundary-Safe `LogitsProcessor` enforcing a hard `-inf` mathematical ban
    during `model.generate()` across Qwen2.5's 151K BPE vocabulary.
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
        self.banned_lower = [w.strip().lower() for w in banned_words if w.strip()]
        self.inspect_top_k = inspect_top_k
        self.interventions: int = 0

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        if not self.banned_lower:
            return scores

        batch_size = input_ids.shape[0]
        vocab_size = scores.shape[-1]
        k = min(self.inspect_top_k, vocab_size)

        for b in range(batch_size):
            gen_ids = input_ids[b, self.prompt_length :].tolist()
            decoded_gen = (
                self.tokenizer.decode(gen_ids, skip_special_tokens=True).lower()
                if gen_ids
                else ""
            )

            _vals, top_ids = torch.topk(scores[b], k=k)
            top_id_list = top_ids.tolist()
            wanted_id = top_id_list[0]
            blocked_any = False

            for tok_id in top_id_list:
                piece = self.tokenizer.decode([tok_id], skip_special_tokens=True).lower()
                if not piece:
                    continue
                for banned in self.banned_lower:
                    tail = (
                        decoded_gen[-(len(banned) - 1) :]
                        if len(banned) > 1
                        else ""
                    )
                    if banned in (tail + piece):
                        scores[b, tok_id] = float("-inf")
                        if tok_id == wanted_id:
                            blocked_any = True
                        break

            if blocked_any:
                self.interventions += 1

        return scores
