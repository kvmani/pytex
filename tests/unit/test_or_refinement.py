from __future__ import annotations

import numpy as np
import pytest

from pytex.core import OrientationRelationship
from pytex.core._or_fitting import _symmetry_reduced_angle_between_deg
from pytex.experimental import refine_orientation_relationship_from_boundaries
from tests.unit.test_or_identification import _microstructure
from tests.unit.test_parent_grain_reconstruction import _phases


def test_refinement_recovers_gt_rotation_from_ks_nominal() -> None:
    parent_phase, child_phase, _ = _phases()
    children, edges = _microstructure(
        OrientationRelationship.from_greninger_troiano_correspondence
    )
    nominal = OrientationRelationship.from_kurdjumov_sachs_correspondence(
        parent_phase=parent_phase, child_phase=child_phase
    )
    report = refine_orientation_relationship_from_boundaries(children, edges, nominal)
    assert report.converged
    # Exact GT boundaries: the refined rotation reproduces them exactly. The
    # distances come from the skew part of the residual rotation, not arccos of
    # its trace (a ~1e-6 deg floor), and the entrywise residual is smooth at an
    # exact fit, so they read about 1e-13 deg on every platform.
    assert report.refined_mean_distance_deg == pytest.approx(0.0, abs=1e-9)
    assert float(np.max(report.edge_distances_deg)) == pytest.approx(0.0, abs=1e-9)
    # The refined rotation IS the GT rotation (symmetry-reduced), recovered
    # from boundaries alone starting 2.4 deg away at KS.
    true_gt = OrientationRelationship.from_greninger_troiano_correspondence(
        parent_phase=parent_phase, child_phase=child_phase
    )
    distance_to_truth = _symmetry_reduced_angle_between_deg(
        report.relationship.parent_to_child_rotation.as_matrix(),
        true_gt.parent_to_child_rotation.as_matrix(),
        child_operators=child_phase.symmetry.operators,
        parent_operators=parent_phase.symmetry.operators,
    )
    assert distance_to_truth == pytest.approx(0.0, abs=1e-9)
    # The reported update matches the documented KS-GT separation.
    assert report.rotation_update_deg == pytest.approx(2.404, abs=0.01)
    assert report.initial_mean_distance_deg > 1.0
    assert report.relationship.name == "kurdjumov_sachs_refined"


def test_refinement_with_noise_stays_near_truth_and_describes() -> None:
    parent_phase, child_phase, _ = _phases()
    children, edges = _microstructure(
        OrientationRelationship.from_kurdjumov_sachs_correspondence, noise_deg=0.3
    )
    nominal = OrientationRelationship.from_nishiyama_wassermann_correspondence(
        parent_phase=parent_phase, child_phase=child_phase
    )
    report = refine_orientation_relationship_from_boundaries(children, edges, nominal)
    true_ks = OrientationRelationship.from_kurdjumov_sachs_correspondence(
        parent_phase=parent_phase, child_phase=child_phase
    )
    distance_to_truth = _symmetry_reduced_angle_between_deg(
        report.relationship.parent_to_child_rotation.as_matrix(),
        true_ks.parent_to_child_rotation.as_matrix(),
        child_operators=child_phase.symmetry.operators,
        parent_operators=parent_phase.symmetry.operators,
    )
    # Boundary noise limits the fit; the refined rotation must still be far
    # closer to the true KS than the NW nominal (2.86 deg away) is.
    assert distance_to_truth < 0.5
    assert report.refined_mean_distance_deg < 1.0
    assert report.refined_mean_distance_deg < report.initial_mean_distance_deg
    text = report.describe()
    for expected in (
        "Boundary-based refinement",
        "no parent orientations",
        "symmetry-reduced",
        "Experimental surface",
    ):
        assert expected in text


def test_refinement_input_validation() -> None:
    parent_phase, child_phase, _ = _phases()
    children, _edges = _microstructure(
        OrientationRelationship.from_kurdjumov_sachs_correspondence
    )
    nominal = OrientationRelationship.from_kurdjumov_sachs_correspondence(
        parent_phase=parent_phase, child_phase=child_phase
    )
    with pytest.raises(ValueError, match="at least one edge"):
        refine_orientation_relationship_from_boundaries(
            children, np.empty((0, 2), dtype=np.int64), nominal
        )
    with pytest.raises(ValueError, match="self-edges"):
        refine_orientation_relationship_from_boundaries(
            children, np.array([[0, 0]]), nominal
        )
    with pytest.raises(ValueError, match="must reference"):
        refine_orientation_relationship_from_boundaries(
            children, np.array([[0, 99]]), nominal
        )


@pytest.mark.parametrize("seed", [2, 5, 9])
def test_refinement_does_not_depend_on_the_stored_child_branch(seed: int) -> None:
    """Re-storing children as symmetric equivalents must not move the refined OR.

    The least-squares step depended on which of several coincident coset
    decompositions the assignment picked, and that followed the stored
    branches: on a measured martensite map one re-branching converged 0.8
    degrees away. Boundaries are now canonicalized under child symmetry first.

    Canonicalizing gives the same representative only to rounding, so the
    refinement must also not amplify rounding: with arccos distances, a
    cancelling residual and SciPy's default stopping tolerances, re-branching
    moved the mean distance by 1.7e-6 deg on Ubuntu Python 3.13 and Windows CI.
    It now agrees to about 1e-10 deg, and the bounds below hold it there.
    """

    from pytex.core import OrientationSet

    children, edges = _microstructure(
        OrientationRelationship.from_kurdjumov_sachs_correspondence, noise_deg=0.7, seed=seed
    )
    parent_phase, child_phase, _ = _phases()
    nominal = OrientationRelationship.from_kurdjumov_sachs_correspondence(
        parent_phase=parent_phase, child_phase=child_phase
    )
    reference = refine_orientation_relationship_from_boundaries(children, edges, nominal)
    operators = children.symmetry.operators
    rng = np.random.default_rng(seed + 50)
    for _ in range(3):
        rebranched = OrientationSet.from_matrices(
            np.einsum(
                "nij,njk->nik",
                children.as_matrices(),
                operators[rng.integers(0, len(operators), len(children))],
            ),
            crystal_frame=children.crystal_frame,
            specimen_frame=children.specimen_frame,
            symmetry=children.symmetry,
            phase=children.phase,
        )
        report = refine_orientation_relationship_from_boundaries(rebranched, edges, nominal)
        shift = _symmetry_reduced_angle_between_deg(
            report.relationship.parent_to_child_rotation.as_matrix(),
            reference.relationship.parent_to_child_rotation.as_matrix(),
            child_operators=operators,
            parent_operators=parent_phase.symmetry.operators,
        )
        assert shift < 1e-7
        assert report.refined_mean_distance_deg == pytest.approx(
            reference.refined_mean_distance_deg, abs=1e-8
        )
