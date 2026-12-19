from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pytex import CrystalMap, OrientationSet
from scripts.screen_measured_parent_reconstruction import (
    _SPECIMEN,
    AUSTENITE,
    QualityLimits,
    RegisteredReference,
    register_reference,
    score_reference,
)


def _orientations(angles_deg: list[float]) -> OrientationSet:
    return OrientationSet.from_euler_angles(
        [[angle, 0, 0] for angle in angles_deg],
        crystal_frame=AUSTENITE.crystal_frame,
        specimen_frame=_SPECIMEN,
        phase=AUSTENITE,
    )


def _register(
    child_points: np.ndarray,
    native_points: np.ndarray,
    angles_deg: list[float],
    steps: tuple[float, float],
    child_landmarks: list[list[float]],
    native_landmarks: list[list[float]],
) -> RegisteredReference:
    orientations = _orientations(angles_deg)
    crystal_map = CrystalMap(
        coordinates=native_points,
        orientations=orientations,
        map_frame=orientations.specimen_frame,
        step_sizes=steps,
    )
    segmentation = crystal_map.segment_grains(max_misorientation_deg=5)
    return register_reference(
        child_points,
        segmentation,
        segmentation.grain_mean_orientations(),
        child_landmarks_um=child_landmarks,
        reference_landmarks_um=native_landmarks,
    )


def test_registered_scores_keep_measured_accuracy_and_external_agreement_distinct() -> None:
    child = np.array([
        [10, 20], [10.5, 20], [11, 20], [11.5, 20], [10, 21],
        [10.5, 21], [11, 21], [12, 21], [13, 21],
    ])
    # The measured scan has coarser rectangular cells and a hole at (1, 2).
    # A half-step point belongs to the cell on its positive side. The last
    # child point is beyond the measured cells entirely.
    measured = _register(
        child,
        np.array([[0, 0], [1, 0], [0, 2], [2, 2]]),
        [0, 20, 35, 12],
        (1.0, 2.0),
        [[10, 19.75], [12, 22.25]],
        [[0, 0], [2, 2]],
    )
    np.testing.assert_array_equal(measured.translation_um, [10, 20])
    np.testing.assert_array_equal(measured.landmark_residuals_um, [0.25, 0.25])
    np.testing.assert_array_equal(measured.labels, [0, 1, 1, -1, 2, -1, -1, 3, -1])

    # The external map samples finer cells and has a different origin. Its
    # three connected 21-degree cells belong to a single grain.
    external = _register(
        child,
        child[[0, 1, 2, 3, 4, 7]] - [2, -3],
        [3, 21, 21, 21, 34, 5],
        (0.5, 0.5),
        [[10, 20], [12, 21]],
        [[8, 23], [10, 24]],
    )
    np.testing.assert_array_equal(external.translation_um, [2, -3])
    np.testing.assert_array_equal(external.labels, [0, 1, 1, 1, 2, -1, -1, 3, -1])

    predictions = np.array([10, 11, 10, 11, 12, -1, 12, -1, 11])
    orientations = dict(zip((10, 11, 12), _orientations([2, 18, 34]), strict=True))
    accuracy = score_reference(predictions, orientations, measured)
    agreement = score_reference(predictions, orientations, external)
    for result, overlap, assigned in ((accuracy, 5, 4), (agreement, 6, 5)):
        support = result.pop("support")
        assert support["reference_overlap_fraction"] == overlap / 9
        assert support["assigned_fraction_of_overlap"] == assigned / overlap
        assert not support["qualified"]
        assert support["flags"] == ["limits_unspecified"]
    assert accuracy == {
        "indexed_child_points": 9,
        "reference_overlap_points": 5,
        "scored_points": 4,
        # The only predicted same-parent pair is (0, 2); the only measured
        # pair on the scored support is (1, 2).
        "partition_pair_precision": 0.0,
        "partition_pair_recall": 0.0,
        # The paired angular differences are [2, 2, 18, 1] degrees.
        "orientation_difference_deg": pytest.approx({"mean": 5.75, "median": 2, "p95": 15.6}),
    }
    assert agreement == {
        "indexed_child_points": 9,
        "reference_overlap_points": 6,
        "scored_points": 5,
        # The external grain adds the pair (1, 3), the one pair in common.
        "partition_pair_precision": 1 / 2,
        "partition_pair_recall": 1 / 3,
        # The paired angular differences are [1, 3, 19, 3, 0] degrees.
        "orientation_difference_deg": pytest.approx({"mean": 5.2, "median": 3, "p95": 15.8}),
    }


def test_registered_scores_do_not_turn_missing_overlap_into_agreement() -> None:
    reference = _register(
        np.array([[9.5, 9.5], [10.5, 10]]),
        np.array([[0, 0], [0, 2]]),
        [0, 20],
        (1.0, 2.0),
        [[10, 10], [10, 12]],
        [[0, 0], [0, 2]],
    )
    # The negative half-step edge is included, the positive one is outside.
    np.testing.assert_array_equal(reference.labels, [0, -1])
    score = score_reference(np.array([-1, 9]), {}, reference)
    assert score.pop("support")["flags"] == ["no_scored_points", "limits_unspecified"]
    assert score == {
        "indexed_child_points": 2,
        "reference_overlap_points": 1,
        "scored_points": 0,
        "partition_pair_precision": None,
        "partition_pair_recall": None,
        "orientation_difference_deg": None,
    }


def test_registration_rejects_repeated_landmarks() -> None:
    with pytest.raises(ValueError, match="distinct, paired"):
        _register(
            np.array([[10, 20]]),
            np.array([[0, 0], [1, 0]]),
            [0, 20],
            (1.0, 2.0),
            [[10, 20], [10, 20]],
            [[0, 0], [1, 0]],
        )


def test_registration_rejects_off_lattice_reference_points() -> None:
    with pytest.raises(ValueError, match="declared rectangular lattice"):
        _register(
            np.array([[10, 20]]),
            np.array([[0, 0], [1.1, 0]]),
            [0, 20],
            (1.0, 2.0),
            [[10, 20], [11, 20]],
            [[0, 0], [1, 0]],
        )


def test_perfect_conditional_scores_can_have_inadequate_support() -> None:
    points = np.column_stack((np.arange(4.), np.zeros(4)))
    reference = _register(
        points, points, [0] * 4, (1, 1), [[0, 2], [3, -2]], [[0, 0], [3, 0]]
    )
    limits = QualityLimits(0.5, 0.8, 0.9)
    reference = replace(reference, quality_limits=limits)
    means = {0: _orientations([0])[0]}
    score = score_reference(np.array([0, 0, -1, -1]), means, reference)
    assert score["partition_pair_precision"] == score["partition_pair_recall"] == 1
    assert score["support"] == {
        "reference_overlap_fraction": 1,
        "assigned_fraction_of_overlap": 0.5,
        "max_residual_um": 2,
        "quality_limits": {
            "max_residual_um": 0.5,
            "min_overlap_fraction": 0.8,
            "min_assignment_fraction": 0.9,
        },
        "qualified": False,
        "flags": ["excess_landmark_residual", "low_assignment_coverage"],
    }
    good = replace(reference, landmark_residuals_um=np.array([0.5, 0.5]))
    labels = np.zeros(4, dtype=int)
    assert score_reference(labels, means, good)["support"]["qualified"]
    partial = replace(good, labels=np.array([0, -1, -1, 0]))
    assert score_reference(labels, means, partial)["support"]["flags"] == ["low_reference_overlap"]
    empty = replace(good, labels=np.full(4, -1))
    support = score_reference(labels, means, empty)["support"]
    assert support["assigned_fraction_of_overlap"] is None
    assert not support["qualified"]


@pytest.mark.parametrize("limits", [(-1, 1, 1), (1, 0, 1), (1, 1, 1.01), (np.nan, 1, 1)])
def test_invalid_quality_limits_are_rejected(limits: tuple[float, float, float]) -> None:
    with pytest.raises(ValueError):
        QualityLimits(*limits)


def test_synthetic_ctf_screen_qualifies_each_reference_independently(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exercise the screening entry point using only planted orientations."""
    from scripts import screen_measured_parent_reconstruction as screen

    variants = screen.OrientationRelationship.from_kurdjumov_sachs_correspondence(
        parent_phase=AUSTENITE, child_phase=screen.FERRITE
    ).generate_variants()
    parent = _orientations([20])[0]
    children = OrientationSet.from_quaternions(
        [
            parent.rotation.compose(v.parent_to_child_rotation.inverse()).quaternion
            for v in variants[:6]
        ],
        crystal_frame=screen.FERRITE.crystal_frame,
        specimen_frame=_SPECIMEN,
        phase=screen.FERRITE,
    )
    for phase_id, filename in enumerate((screen.MEASURED, screen.CHILD, screen.EXTERNAL), 1):
        eulers = children.as_bunge_euler() if phase_id == 2 else np.tile([20, 0, 0], (6, 1))
        header = (
            "Channel Text File\nJobMode\tGrid\nXCells\t6\nYCells\t2\nXStep\t1\nYStep\t1\n"
            "Phases\t3\n"
            "3.66;3.66;3.66\t90;90;90\tParent\t11\t225\n"
            "2.86;2.86;2.86\t90;90;90\tChild\t11\t229\n"
            "3.66;3.66;3.66\t90;90;90\tExternal\t11\t225\n"
            "Phase\tX\tY\tBands\tError\tEuler1\tEuler2\tEuler3\tMAD\tBC\tBS\n"
        )
        rows = "".join(
            f"{phase_id}\t{x}\t{y}\t10\t0\t{a}\t{b}\t{c}\t0.4\t180\t200\n"
            for y in range(2) for x, (a, b, c) in enumerate(eulers)
        )
        (tmp_path / filename).write_text(header + rows, encoding="utf-8")
    fit = {
        "child_landmarks_um": [[0, 0], [5, 0]],
        "reference_landmarks_um": [[0, 0], [5, 0]],
        "quality_limits": {
            "max_residual_um": 0.25, "min_overlap_fraction": 1, "min_assignment_fraction": 1,
        },
    }
    registration = tmp_path / "landmarks.json"
    registration.write_text(json.dumps({
        "measured_parent": fit,
        "external_agreement": {**fit, "child_landmarks_um": [[0, 1], [5, -1]]},
    }), encoding="utf-8")
    assert screen.main([str(tmp_path), "--registration", str(registration)]) == 0
    reports = [
        json.loads(line.split("Registered scores ")[1])
        for line in capsys.readouterr().out.splitlines() if "Registered scores " in line
    ]
    assert len(reports) == 12
    for report in reports:
        assert report["measured_parent"]["support"]["qualified"]
        assert report["external_agreement"]["support"]["flags"] == ["excess_landmark_residual"]
