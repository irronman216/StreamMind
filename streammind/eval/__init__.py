"""Evaluation benchmarks for StreamMind."""

from streammind.eval.harness_runner import run_lm_eval
from streammind.eval.mqar import evaluate_mqar, make_mqar_batch
from streammind.eval.passkey import evaluate_passkey, make_passkey_batch
from streammind.eval.perplexity_vs_length import evaluate_perplexity

__all__ = [
    "evaluate_mqar",
    "evaluate_passkey",
    "evaluate_perplexity",
    "make_mqar_batch",
    "make_passkey_batch",
    "run_lm_eval",
]
