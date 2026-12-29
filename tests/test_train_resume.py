"""Tests for --resume checkpoint handling in src.train."""

import os
import sys
from unittest.mock import MagicMock

import pytest
import torch
import torch.optim as optim

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.discriminator import Discriminator
from src.rrdb_net import RRDBNet
from src.train import (
    load_checkpoint,
    resolve_resume_checkpoint,
    run_training_phases,
    save_checkpoint,
)


def _tiny_models():
    generator = RRDBNet(in_nc=3, out_nc=3, nf=8, nb=1, gc=4, scale=4)
    discriminator = Discriminator(in_nc=3, ndf=8)
    optimizer_g = optim.Adam(generator.parameters(), lr=1e-4)
    optimizer_d = optim.Adam(discriminator.parameters(), lr=1e-4)
    return generator, discriminator, optimizer_g, optimizer_d


def test_resolve_resume_checkpoint_none():
    assert resolve_resume_checkpoint(None) is None
    assert resolve_resume_checkpoint("") is None


def test_resolve_resume_checkpoint_missing(tmp_path):
    missing = tmp_path / "missing.pth"
    with pytest.raises(FileNotFoundError, match="Resume checkpoint not found"):
        resolve_resume_checkpoint(str(missing))


def test_resume_skips_psnr_and_loads_iteration(tmp_path, monkeypatch):
    generator, discriminator, optimizer_g, optimizer_d = _tiny_models()
    ckpt_path = tmp_path / "gan_iter_7.pth"
    save_checkpoint(
        str(ckpt_path), generator, discriminator, optimizer_g, optimizer_d, 7
    )

    psnr_calls = []
    gan_calls = []

    monkeypatch.setattr(
        "src.train.train_psnr",
        lambda **kwargs: psnr_calls.append(kwargs),
    )
    monkeypatch.setattr(
        "src.train.train_gan",
        lambda **kwargs: gan_calls.append(kwargs),
    )

    start_iter = run_training_phases(
        cfg={},
        generator=generator,
        discriminator=discriminator,
        optimizer_g=optimizer_g,
        optimizer_d=optimizer_d,
        dataloader=MagicMock(),
        device=torch.device("cpu"),
        psnr_iters=5,
        gan_iters=10,
        checkpoint_interval=5,
        checkpoint_dir=str(tmp_path),
        log_interval=1,
        resume_path=str(ckpt_path),
    )

    assert start_iter == 7
    assert psnr_calls == []
    assert len(gan_calls) == 1
    assert gan_calls[0]["start_iter"] == 7


def test_no_resume_runs_psnr_then_gan(tmp_path, monkeypatch):
    generator, discriminator, optimizer_g, optimizer_d = _tiny_models()
    psnr_calls = []
    gan_calls = []

    monkeypatch.setattr(
        "src.train.train_psnr",
        lambda **kwargs: psnr_calls.append(kwargs),
    )
    monkeypatch.setattr(
        "src.train.train_gan",
        lambda **kwargs: gan_calls.append(kwargs),
    )

    start_iter = run_training_phases(
        cfg={},
        generator=generator,
        discriminator=discriminator,
        optimizer_g=optimizer_g,
        optimizer_d=optimizer_d,
        dataloader=MagicMock(),
        device=torch.device("cpu"),
        psnr_iters=5,
        gan_iters=10,
        checkpoint_interval=5,
        checkpoint_dir=str(tmp_path),
        log_interval=1,
        resume_path=None,
    )

    assert start_iter == 0
    assert len(psnr_calls) == 1
    assert len(gan_calls) == 1
    assert gan_calls[0]["start_iter"] == 0


def test_missing_resume_does_not_start_training(tmp_path, monkeypatch):
    generator, discriminator, optimizer_g, optimizer_d = _tiny_models()
    psnr_calls = []
    gan_calls = []

    monkeypatch.setattr(
        "src.train.train_psnr",
        lambda **kwargs: psnr_calls.append(kwargs),
    )
    monkeypatch.setattr(
        "src.train.train_gan",
        lambda **kwargs: gan_calls.append(kwargs),
    )

    with pytest.raises(FileNotFoundError, match="Resume checkpoint not found"):
        run_training_phases(
            cfg={},
            generator=generator,
            discriminator=discriminator,
            optimizer_g=optimizer_g,
            optimizer_d=optimizer_d,
            dataloader=MagicMock(),
            device=torch.device("cpu"),
            psnr_iters=5,
            gan_iters=10,
            checkpoint_interval=5,
            checkpoint_dir=str(tmp_path),
            log_interval=1,
            resume_path=str(tmp_path / "does-not-exist.pth"),
        )

    assert psnr_calls == []
    assert gan_calls == []


def test_load_checkpoint_round_trip(tmp_path):
    generator, discriminator, optimizer_g, optimizer_d = _tiny_models()
    ckpt_path = tmp_path / "roundtrip.pth"
    save_checkpoint(
        str(ckpt_path), generator, discriminator, optimizer_g, optimizer_d, 3
    )

    generator2, discriminator2, optimizer_g2, optimizer_d2 = _tiny_models()
    iteration = load_checkpoint(
        str(ckpt_path),
        generator2,
        discriminator2,
        optimizer_g2,
        optimizer_d2,
        torch.device("cpu"),
    )
    assert iteration == 3
