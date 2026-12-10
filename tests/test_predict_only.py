"""Tests for the predict-only mode of src/__main__.py (guards and checkpoint checks)."""

import json
import os

import pytest
from omegaconf import OmegaConf
from transformers import Wav2Vec2CTCTokenizer

from src.__main__ import (
    _build_training_arguments,
    _check_checkpoint_tokenizer,
    _predict_from_checkpoint,
    _resolve_predict_checkpoint,
    _validate_config,
)
from src.processors import get_model_spec


def _config(**overrides):
    config = {
        "model": {"type": "wav2vec2"},
        "training": {},
        "focus": {"enabled": False},
        "lm": {"enabled": False},
        "predict_only": True,
        "predict_checkpoint": None,
        "predict_splits": ["dev"],
        "fresh_model": False,
        "fresh_dataset": False,
    }
    config.update(overrides)
    return OmegaConf.create(config)


def _save_tokenizer(directory: str, characters: str) -> Wav2Vec2CTCTokenizer:
    """Build a character CTC tokenizer and save it as a checkpoint would."""
    vocab = {"[PAD]": 0, "[UNK]": 1, "|": 2}
    for character in characters:
        vocab[character] = len(vocab)
    os.makedirs(directory, exist_ok=True)
    vocab_path = os.path.join(directory, "vocab.json")
    with open(vocab_path, "w") as vocab_file:
        json.dump(vocab, vocab_file)
    tokenizer = Wav2Vec2CTCTokenizer(vocab_path, word_delimiter_token="|")
    tokenizer.save_pretrained(directory)
    return tokenizer


class TestValidation:
    def test_needs_predict_splits(self):
        with pytest.raises(ValueError, match="predict_splits"):
            _validate_config(_config(predict_splits=[]), get_model_spec("wav2vec2"))

    @pytest.mark.parametrize("flag", ["fresh_model", "fresh_dataset"])
    def test_rejects_flags_that_delete_the_run(self, flag):
        with pytest.raises(ValueError, match="fresh_model or fresh_dataset"):
            _validate_config(_config(**{flag: True}), get_model_spec("wav2vec2"))

    def test_fresh_flags_still_allowed_when_training(self):
        _validate_config(
            _config(predict_only=False, fresh_model=True), get_model_spec("wav2vec2")
        )


class TestCheckpointResolution:
    def test_defaults_to_the_run_best_checkpoint(self, tmp_dir):
        best = os.path.join(tmp_dir, "best-checkpoint")
        os.makedirs(best)
        assert _resolve_predict_checkpoint(_config(), tmp_dir) == best

    def test_explicit_checkpoint_wins(self, tmp_dir):
        other = os.path.join(tmp_dir, "checkpoint-500")
        os.makedirs(other)
        config = _config(predict_checkpoint=other)
        assert _resolve_predict_checkpoint(config, tmp_dir) == other

    def test_missing_checkpoint_is_an_error(self, tmp_dir):
        with pytest.raises(FileNotFoundError, match="experiment_id"):
            _resolve_predict_checkpoint(_config(), tmp_dir)


class TestCheckpointTokenizer:
    def test_matching_tokenizer_passes(self, tmp_dir):
        checkpoint = os.path.join(tmp_dir, "checkpoint")
        _save_tokenizer(checkpoint, "abc")
        rebuilt = _save_tokenizer(os.path.join(tmp_dir, "rebuilt"), "abc")
        _check_checkpoint_tokenizer(checkpoint, rebuilt)

    def test_different_vocabulary_is_an_error(self, tmp_dir):
        checkpoint = os.path.join(tmp_dir, "checkpoint")
        _save_tokenizer(checkpoint, "abc")
        rebuilt = _save_tokenizer(os.path.join(tmp_dir, "rebuilt"), "abd")
        with pytest.raises(ValueError, match="differs"):
            _check_checkpoint_tokenizer(checkpoint, rebuilt)


class TestPredictionArguments:
    """A predict-only Trainer has no eval set, which step-wise evaluation rejects."""

    def _args(self):
        training = OmegaConf.load(
            os.path.join(os.path.dirname(__file__), "..", "configs", "training", "ctc-basic.yaml")
        )
        return OmegaConf.create({"training": training, "seed": 1})

    def test_prediction_arguments_neither_evaluate_nor_save(self, tmp_dir):
        arguments = _build_training_arguments(
            self._args(), get_model_spec("wav2vec2"), tmp_dir, for_prediction=True
        )
        assert arguments.eval_strategy == "no"
        assert arguments.save_strategy == "no"
        assert not arguments.load_best_model_at_end

    def test_training_arguments_keep_the_configured_schedule(self, tmp_dir):
        args = self._args()
        arguments = _build_training_arguments(args, get_model_spec("wav2vec2"), tmp_dir)
        assert arguments.eval_strategy == args.training.eval_strategy
        assert arguments.load_best_model_at_end == args.training.load_best_model_at_end


class TestPredictSplits:
    def test_unknown_split_fails_before_loading_anything(self, tmp_dir):
        # no checkpoint exists: the split check must fire first
        config = _config(predict_splits=["test"])
        dataset = {"train": [], "dev": []}
        with pytest.raises(ValueError, match=r"\['test'\]"):
            _predict_from_checkpoint(
                config, get_model_spec("wav2vec2"), None, dataset, None, tmp_dir
            )
