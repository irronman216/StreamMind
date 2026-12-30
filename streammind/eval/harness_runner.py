"""Wrapper for running standard zero-shot tasks via lm-evaluation-harness."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def run_lm_eval(
    model: nn.Module,
    tokenizer_name: str = "gpt2",
    tasks: list[str] | None = None,
    num_fewshot: int = 0,
    batch_size: int = 8,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run ``lm-evaluation-harness`` on a StreamMind or baseline Transformer model.

    Requires ``lm-eval`` and ``transformers`` to be installed.
    """
    try:
        import lm_eval
        from lm_eval.api.model import LM
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "lm-eval and transformers are required for harness evaluation. "
            "Install with: pip install -e '.[eval]'"
        ) from exc

    if tasks is None:
        tasks = ["hellaswag", "piqa", "arc_easy", "lambada_openai", "winogrande"]

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    device = next(model.parameters()).device
    model.eval()

    class _StreamMindHarnessAdapter(LM):
        def __init__(self) -> None:
            super().__init__()
            self._device = device
            self._batch_size = batch_size

        @property
        def eot_token_id(self) -> int:
            return int(tokenizer.eos_token_id)

        @property
        def max_length(self) -> int:
            return 2048

        @property
        def max_gen_toks(self) -> int:
            return 256

        @property
        def batch_size(self) -> int:
            return self._batch_size

        @property
        def device(self) -> torch.device:
            return self._device

        def tok_encode(self, string: str, **kwargs: Any) -> list[int]:
            return tokenizer.encode(string, add_special_tokens=False)

        def tok_decode(self, tokens: list[int], **kwargs: Any) -> str:
            return tokenizer.decode(tokens)

        def _model_call(self, inps: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                out = model(inps.to(self._device))
                return out[0] if isinstance(out, tuple) else out

        def _loglikelihood_tokens(self, requests: list[Any], **kwargs: Any) -> list[tuple[float, bool]]:
            results: list[tuple[float, bool]] = []
            for _, context_enc, continuation_enc in requests:
                inp = torch.tensor([context_enc + continuation_enc], dtype=torch.long)
                logits = self._model_call(inp[:, :-1])
                log_probs = torch.log_softmax(logits, dim=-1)
                cont_len = len(continuation_enc)
                target_ids = inp[:, -cont_len:].to(self._device)
                cont_log_probs = log_probs[:, -cont_len:, :].gather(
                    dim=-1, index=target_ids.unsqueeze(-1)
                ).squeeze(-1)
                total_lp = float(cont_log_probs.sum().item())
                greedy = (
                    logits[:, -cont_len:, :].argmax(dim=-1).eq(target_ids).all().item()
                )
                results.append((total_lp, bool(greedy)))
            return results

        def loglikelihood(self, requests: list[Any]) -> list[tuple[float, bool]]:
            tokenized = [
                (req.args, self.tok_encode(req.args[0]), self.tok_encode(req.args[1]))
                for req in requests
            ]
            return self._loglikelihood_tokens(tokenized)

        def loglikelihood_rolling(self, requests: list[Any]) -> list[float]:
            scores: list[float] = []
            for req in requests:
                ids = self.tok_encode(req.args[0])
                inp = torch.tensor([ids], dtype=torch.long)
                logits = self._model_call(inp[:, :-1])
                log_probs = torch.log_softmax(logits, dim=-1)
                target_ids = inp[:, 1:].to(self._device)
                lp = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1).sum().item()
                scores.append(float(lp))
            return scores

        def generate_until(self, requests: list[Any]) -> list[str]:
            raise NotImplementedError("Generation tasks are not implemented in this adapter.")

    adapter = _StreamMindHarnessAdapter()
    return lm_eval.simple_evaluate(
        model=adapter,
        tasks=tasks,
        num_fewshot=num_fewshot,
        batch_size=batch_size,
        limit=limit,
    )
