"""Lattice parameters from a measured pattern, end to end.

Private part of :mod:`pytex.diffraction.xrd_lattice_parameter`, which re-exports
its public names.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType

from pytex.core.lattice import Phase
from pytex.diffraction._lattice_parameter_fit import determine_lattice_parameters
from pytex.diffraction._lattice_parameter_le_bail import determine_lattice_parameters_le_bail
from pytex.diffraction._lattice_parameter_model import (
    ExtrapolationFunction,
    LatticeMethod,
    SystematicTerm,
)
from pytex.diffraction._lattice_parameter_result import LatticeParameterResult
from pytex.diffraction.xrd import RadiationSpec
from pytex.diffraction.xrd_indexing import PeakIndexing, index_peaks
from pytex.diffraction.xrd_instrument import InstrumentBroadening
from pytex.diffraction.xrd_measurement import MeasuredPowderPattern
from pytex.diffraction.xrd_peaks import (
    PeakTable,
    detect_and_fit_peaks,
)


def determine_lattice_parameters_from_pattern(
    measured: MeasuredPowderPattern,
    phase: Phase,
    *,
    method: LatticeMethod = "cohen",
    extrapolation: ExtrapolationFunction = "nelson_riley",
    radiation: RadiationSpec | None = None,
    instrument: InstrumentBroadening | None = None,
    systematic: SystematicTerm = "zero",
    tolerance_deg: float = 0.3,
    max_index: int = 6,
    prominence_sigma: float = 5.0,
    minimum_two_theta_deg: float | None = None,
    indexing_passes: int = 3,
    phase_name: str | None = None,
) -> tuple[LatticeParameterResult, PeakIndexing | None]:
    """Run the whole pipeline: detect, fit, index, determine, re-index, repeat.

    Purpose
    -------
    Provide the single call an operator makes, without hiding the stages: the
    indexing is returned alongside the result so the reflection assignment and
    its figures of merit can be inspected, which is where a wrong answer is
    visible.

    Method
    ------
    Detection and fitting
    (:func:`~pytex.diffraction.xrd_peaks.detect_and_fit_peaks`), then indexing
    (:func:`~pytex.diffraction.xrd_indexing.index_peaks`), then determination
    -- and then **indexing again against the cell just determined**.

    That last step is not a refinement flourish; without it the tool would
    require the answer in advance. Indexing matches a measured angle to a
    calculated one within a fixed tolerance, and a starting cell wrong by a
    fraction ``e`` misplaces a reflection by ``Delta(2 theta) = 2 e tan(theta)``
    -- which grows without bound towards back-reflection. A cell wrong by three
    parts in a thousand, well within the range of a real alloy against a
    tabulated composition, misplaces a reflection at 121 degrees by 0.6
    degrees. The high-angle reflections then fall outside the tolerance and are
    silently dropped, and those are precisely the reflections that carry almost
    all of the precision. The first pass indexes whatever it can, the
    determination corrects the cell, and the second pass recovers the rest.

    Passes stop early once the indexed count stops growing.

    Parameters
    ----------
    measured
        The measured pattern.
    phase
        The candidate phase.
    method
        ``"cohen"``, ``"average"`` or ``"le_bail"``.
    extrapolation
        Systematic-error function for the position methods.
    radiation
        Falls back to ``measured.radiation``.
    instrument
        Calibrated resolution function, used for detection and fitting.
    systematic
        Le Bail systematic term. Ignored by the position methods.
    tolerance_deg
        Indexing tolerance, applied on every pass.
    max_index
        Largest index enumerated.
    prominence_sigma
        Detection threshold in noise standard deviations.
    minimum_two_theta_deg
        Discard reflections below this angle. Applied *after* the indexing
        passes converge, never during them: a first pass against a wrong
        starting cell indexes the low-angle reflections, which are exactly the
        ones a floor discards, so applying both at once can leave nothing at
        all.
    indexing_passes
        Maximum index-then-determine passes. One disables re-indexing, which
        is worth doing only to see what it was worth.
    phase_name
        Name for the report.

    Returns
    -------
    tuple[LatticeParameterResult, PeakIndexing | None]
        The determination, and the indexing behind it. The indexing is
        ``None`` for ``"le_bail"``, which never forms a peak list.

    Raises
    ------
    ValueError
        Propagated from any stage; the message names the stage that failed.
    """

    result, indexing, _table, _passes = lattice_parameter_pipeline(
        measured,
        phase,
        method=method,
        extrapolation=extrapolation,
        radiation=radiation,
        instrument=instrument,
        systematic=systematic,
        tolerance_deg=tolerance_deg,
        max_index=max_index,
        prominence_sigma=prominence_sigma,
        minimum_two_theta_deg=minimum_two_theta_deg,
        indexing_passes=indexing_passes,
        phase_name=phase_name,
    )
    return (result, indexing)


def lattice_parameter_pipeline(
    measured: MeasuredPowderPattern,
    phase: Phase,
    *,
    method: LatticeMethod = "cohen",
    extrapolation: ExtrapolationFunction = "nelson_riley",
    radiation: RadiationSpec | None = None,
    instrument: InstrumentBroadening | None = None,
    systematic: SystematicTerm = "zero",
    tolerance_deg: float = 0.3,
    max_index: int = 6,
    prominence_sigma: float = 5.0,
    minimum_two_theta_deg: float | None = None,
    indexing_passes: int = 3,
    phase_name: str | None = None,
) -> tuple[
    LatticeParameterResult,
    PeakIndexing | None,
    PeakTable | None,
    tuple[Mapping[str, float | bool], ...],
]:
    """Run the lattice-parameter pipeline and keep every intermediate result.

    Purpose
    -------
    :func:`determine_lattice_parameters_from_pattern` returns the answer and
    the final indexing. A report that is to be *checked* needs the rest of the
    chain as well: the peaks that detection found (a missed or spurious peak is
    where a wrong cell starts), and what each index-then-determine pass
    achieved (a pass that recovered high-angle reflections is the evidence
    that re-indexing mattered). This is the same computation, returning those
    stages instead of discarding them.

    When and where to use it
    ------------------------
    Behind an explainable report -- the workbench's lattice-parameter operation
    uses it to show each stage. For the answer alone, call
    :func:`determine_lattice_parameters_from_pattern`, which delegates here.

    Parameters
    ----------
    measured, phase, method, extrapolation, radiation, instrument, systematic,
    tolerance_deg, max_index, prominence_sigma, minimum_two_theta_deg,
    indexing_passes, phase_name
        As for :func:`determine_lattice_parameters_from_pattern`.

    Returns
    -------
    tuple
        ``(result, indexing, peak_table, passes)``. ``indexing`` and
        ``peak_table`` are ``None`` for ``"le_bail"``, which forms no peak
        list. ``passes`` holds one read-only mapping per index-then-determine
        pass, with keys ``pass``, ``indexed_count``, ``unindexed_count``,
        ``a_angstrom``, ``c_angstrom``, ``figure_of_merit_m``,
        ``mean_absolute_delta_two_theta_deg`` and ``accepted`` -- whether the
        pass indexed more reflections than the one before and so replaced it.

    Raises
    ------
    ValueError
        Propagated from any stage; the message names the stage that failed.
    """

    if indexing_passes < 1:
        raise ValueError("determine_lattice_parameters_from_pattern needs at least one pass.")
    if method == "le_bail":
        return (
            determine_lattice_parameters_le_bail(
                measured,
                phase,
                radiation=radiation,
                instrument=instrument,
                systematic=systematic,
                max_index=max_index,
            ),
            None,
            None,
            (),
        )

    def record(
        number: int, candidate: PeakIndexing, determined: LatticeParameterResult, accepted: bool
    ) -> Mapping[str, float | bool]:
        return MappingProxyType(
            {
                "pass": float(number),
                "indexed_count": float(candidate.indexed_count),
                "unindexed_count": float(len(candidate.unindexed_peaks)),
                "a_angstrom": float(determined.a),
                "c_angstrom": float(determined.c),
                "figure_of_merit_m": float(candidate.figure_of_merit_m()[0]),
                "mean_absolute_delta_two_theta_deg": float(
                    candidate.mean_absolute_delta_two_theta_deg
                ),
                "accepted": accepted,
            }
        )

    table: PeakTable = detect_and_fit_peaks(
        measured,
        radiation=radiation,
        instrument=instrument,
        prominence_sigma=prominence_sigma,
    )
    # The angular floor is deliberately *not* applied inside the loop. The
    # first pass indexes only what a wrong starting cell allows, which is the
    # low-angle reflections -- precisely the ones a floor discards. Applying
    # both at once lets them cancel each other out and leave nothing to
    # determine a cell from. The loop therefore converges on the full set, and
    # the floor is applied once at the end.
    indexing = index_peaks(
        table,
        phase,
        radiation=radiation,
        tolerance_deg=tolerance_deg,
        max_index=max_index,
        phase_name=phase_name,
    )
    result = determine_lattice_parameters(
        indexing, phase, method=method, extrapolation=extrapolation
    )
    passes: list[Mapping[str, float | bool]] = [record(1, indexing, result, True)]
    for number in range(2, indexing_passes + 1):
        # The atomic basis travels with the new cell. Dropping it (the unit cell
        # holds its own copy of the lattice, so it cannot simply be kept) would
        # remove the centring and structure-factor absences from the prediction:
        # a face-centred cell would then predict its forbidden mixed-parity lines,
        # which re-indexing reports as strong lines that went unobserved, and
        # every calculated intensity after the first pass would ignore the basis.
        determined = result.to_lattice()
        working = replace(
            phase,
            lattice=determined,
            unit_cell=(
                None if phase.unit_cell is None else replace(phase.unit_cell, lattice=determined)
            ),
        )
        retried = index_peaks(
            table,
            working,
            radiation=radiation,
            tolerance_deg=tolerance_deg,
            max_index=max_index,
            phase_name=phase_name,
        )
        if retried.indexed_count <= indexing.indexed_count:
            # Recorded against the cell it was indexed with, and marked as not
            # taken: a pass that found nothing new is what ends the loop, and
            # the report should show that it ran rather than only that it
            # stopped.
            passes.append(record(number, retried, result, False))
            break
        indexing = retried
        # The determination itself keeps using the *original* phase: only its
        # symmetry and its reference lattice matter there, and swapping in the
        # working cell would make the reported strain relative to a moving
        # target rather than to the phase the operator chose.
        result = determine_lattice_parameters(
            indexing, phase, method=method, extrapolation=extrapolation
        )
        passes.append(record(number, indexing, result, True))
    if minimum_two_theta_deg is not None:
        result = determine_lattice_parameters(
            indexing,
            phase,
            method=method,
            extrapolation=extrapolation,
            minimum_two_theta_deg=minimum_two_theta_deg,
        )
    return (result, indexing, table, tuple(passes))
