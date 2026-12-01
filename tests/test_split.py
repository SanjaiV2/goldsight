"""Découpage chronologique strict, purge aux frontières et verrou du coffre-fort."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from goldsight import dataset
from goldsight.dataset import (
    HOLDOUT_UNLOCK_ENV,
    HOLDOUT_UNLOCK_PHRASE,
    HoldoutLockedError,
    build_samples,
    load_dataset,
    load_holdout,
    save_datasets,
    validate_holdout_span,
)
from goldsight.split import (
    HoldoutLeakError,
    assert_no_holdout,
    chronological_split,
    split_dev_holdout,
    split_train_test,
)

CUT = "2025-01-08 12:00"
CUT2 = "2025-01-14 00:00"


@pytest.fixture
def samples(long_gold_bars: pd.DataFrame) -> pd.DataFrame:
    return build_samples(long_gold_bars)


def test_segments_chronologiques_sans_chevauchement(samples: pd.DataFrame) -> None:
    a, b, c = chronological_split(samples, [CUT, CUT2])
    for seg in (a, b, c):
        assert len(seg) > 0
        assert seg.index.is_monotonic_increasing  # aucun mélange
    assert a.index.max() < b.index.min() and b.index.max() < c.index.min()
    assert set(a.index).isdisjoint(b.index) and set(b.index).isdisjoint(c.index)


def test_purge_aucune_cible_ne_traverse_la_frontiere(samples: pd.DataFrame) -> None:
    cut = pd.Timestamp(CUT, tz="UTC")
    train, test = chronological_split(samples, [CUT])
    assert train["target_time"].max() < cut  # aucun label d'entraînement ne voit le test
    assert test.index.min() >= cut
    # les échantillons purgés sont exactement ceux qui chevauchent la frontière
    straddle = samples[(samples.index < cut) & (samples["target_time"] >= cut)]
    assert len(straddle) > 0
    assert len(train) + len(test) + len(straddle) == len(samples)


def test_frontieres_invalides(samples: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        chronological_split(samples, [CUT2, CUT])
    with pytest.raises(ValueError):
        chronological_split(samples.iloc[::-1], [CUT])


def test_dev_ne_touche_jamais_le_coffre_fort(samples: pd.DataFrame) -> None:
    dev, holdout = split_dev_holdout(samples, CUT2)
    start = pd.Timestamp(CUT2, tz="UTC")
    assert dev.index.max() < start and dev["target_time"].max() < start
    assert holdout.index.min() >= start
    assert_no_holdout(dev, CUT2)  # ne lève rien
    with pytest.raises(HoldoutLeakError):
        assert_no_holdout(holdout, CUT2)
    with pytest.raises(HoldoutLeakError):  # une seule ligne dont la CIBLE est dans le coffre
        last = samples[samples.index < start].iloc[[-1]].copy()
        last["target_time"] = start
        assert_no_holdout(last, CUT2)


def test_train_test_refuse_des_donnees_du_coffre_fort(samples: pd.DataFrame) -> None:
    # mêmes échantillons, décalés d'un an : ils tombent après HOLDOUT_START (2025-07-01)
    shift = pd.Timedelta(days=364)
    late = samples.set_axis(samples.index + shift).assign(
        target_time=samples["target_time"] + shift
    )
    with pytest.raises(HoldoutLeakError):
        split_train_test(late, test_start="2026-01-08")
    train, test = split_train_test(samples, test_start=CUT)  # données 2024-2025 : OK
    assert len(train) > 0 and len(test) > 0


def test_duree_du_coffre_fort() -> None:
    end = pd.Timestamp("2026-11-30 23:00", tz="UTC")
    validate_holdout_span(end, "2025-07-01")  # 17 mois : OK
    with pytest.raises(ValueError):
        validate_holdout_span(end, "2026-06-01")  # 6 mois : trop court
    with pytest.raises(ValueError):
        validate_holdout_span(end, "2024-01-01")  # 35 mois : trop long


@pytest.fixture
def saved(tmp_path: Path, samples: pd.DataFrame) -> tuple[Path, Path]:
    dev, holdout = split_dev_holdout(samples, CUT2)
    meta = {"holdout_start": CUT2}
    save_datasets(dev, holdout, meta, tmp_path / "processed", tmp_path / "holdout")
    return tmp_path / "processed", tmp_path / "holdout"


def test_coffre_fort_verrouille_par_defaut(
    saved: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, holdout_dir = saved
    monkeypatch.delenv(HOLDOUT_UNLOCK_ENV, raising=False)
    with pytest.raises(HoldoutLockedError):
        load_holdout("test final", holdout_dir)
    monkeypatch.setenv(HOLDOUT_UNLOCK_ENV, "oui")  # mauvaise phrase
    with pytest.raises(HoldoutLockedError):
        load_holdout("test final du modèle", holdout_dir)
    assert not (holdout_dir / dataset.ACCESS_LOG).exists()


def test_ouverture_explicite_consignee(
    saved: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, holdout_dir = saved
    monkeypatch.setenv(HOLDOUT_UNLOCK_ENV, HOLDOUT_UNLOCK_PHRASE)
    with pytest.raises(HoldoutLockedError):
        load_holdout("vu", holdout_dir)  # raison trop vague
    df, meta = load_holdout("test final du modèle v1 figé", holdout_dir)
    assert len(df) > 0 and meta["part"] == "holdout"
    log = (holdout_dir / dataset.ACCESS_LOG).read_text()
    assert "test final du modèle v1 figé" in log


def test_fichier_du_coffre_fort_en_lecture_seule(saved: tuple[Path, Path]) -> None:
    _, holdout_dir = saved
    mode = (holdout_dir / dataset.HOLDOUT_FILENAME).stat().st_mode
    assert not mode & 0o222


def test_load_dataset_renvoie_uniquement_le_dev(saved: tuple[Path, Path]) -> None:
    processed_dir, _ = saved
    dev, meta = load_dataset(processed_dir)
    assert meta["part"] == "dev"
    assert dev["target_time"].max() < pd.Timestamp(CUT2, tz="UTC")


def test_aller_retour_parquet_fidele(saved: tuple[Path, Path], samples: pd.DataFrame) -> None:
    processed_dir, _ = saved
    dev, _ = load_dataset(processed_dir)
    expected, _ = split_dev_holdout(samples, CUT2)
    pd.testing.assert_frame_equal(dev, expected, check_freq=False)


def test_reconstruction_possible_malgre_lecture_seule(
    tmp_path: Path, samples: pd.DataFrame
) -> None:
    """Relancer goldsight-build doit marcher (le coffre-fort est réécrit puis re-verrouillé)."""
    dev, holdout = split_dev_holdout(samples, CUT2)
    for _ in range(2):
        save_datasets(dev, holdout, {"holdout_start": CUT2}, tmp_path / "p", tmp_path / "h")
    assert not (tmp_path / "h" / dataset.HOLDOUT_FILENAME).stat().st_mode & 0o222
    assert (tmp_path / "p" / dataset.DEV_FILENAME).stat().st_mode & 0o044  # droits normaux
