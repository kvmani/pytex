"""Contracts for kernels, pole figures, ODFs, crystal maps and texture reports.

Private part of :mod:`pytex.contracts`, which re-exports its public names.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import numpy as np

from pytex._contract_crystal import (
    _deserialize_crystal_plane,
    _deserialize_phase,
    _deserialize_symmetry,
    _serialize_crystal_plane,
    _serialize_phase,
    _serialize_symmetry,
)
from pytex._contract_frames import (
    _as_float_list,
    _as_int_list,
    _base_payload,
    _deserialize_acquisition_geometry,
    _deserialize_calibration_record,
    _deserialize_measurement_quality,
    _deserialize_provenance,
    _deserialize_reference_frame,
    _require_schema,
    _serialize_acquisition_geometry,
    _serialize_calibration_record,
    _serialize_measurement_quality,
    _serialize_provenance,
    _serialize_reference_frame,
)
from pytex._contract_orientations import _deserialize_orientation_set, _serialize_orientation_set
from pytex.ebsd import CrystalMap, CrystalMapPhase, TextureReport
from pytex.texture import (
    ODF,
    ODF_COMPONENT_FIT_SCHEMA,
    HarmonicBasisTerm,
    HarmonicODF,
    InversePoleFigure,
    KernelSpec,
    ODFComponentFit,
    ODFInversionReport,
    PoleFigure,
    PoleFigureDefocusCalibration,
    PoleFigureSampling,
    TextureComponent,
)


def _serialize_kernel(kernel: KernelSpec) -> dict[str, Any]:
    return {
        **_base_payload("pytex.texture.kernel_spec"),
        "name": kernel.name,
        "halfwidth_deg": kernel.halfwidth_deg,
    }


def _deserialize_kernel(payload: dict[str, Any]) -> KernelSpec:
    _require_schema(payload, "pytex.texture.kernel_spec")
    return KernelSpec(name=str(payload["name"]), halfwidth_deg=float(payload["halfwidth_deg"]))


def _serialize_odf_component_fit(fit: ODFComponentFit) -> dict[str, Any]:
    return {
        **_base_payload(ODF_COMPONENT_FIT_SCHEMA),
        "components": [
            {
                "name": component.name,
                "bunge_euler_deg": list(component.bunge_euler_deg),
                "miller_label": component.miller_label,
                "notes": component.notes,
            }
            for component in fit.components
        ],
        "fractions": _as_float_list(fit.fractions),
        "random_fraction": fit.random_fraction,
        "kernel": _serialize_kernel(fit.kernel),
        "observed_density": _as_float_list(fit.observed_density),
        "predicted_density": _as_float_list(fit.predicted_density),
        "solver_message": fit.solver_message,
    }


def _deserialize_odf_component_fit(payload: dict[str, Any]) -> ODFComponentFit:
    _require_schema(payload, ODF_COMPONENT_FIT_SCHEMA)
    return ODFComponentFit(
        components=tuple(
            TextureComponent(
                name=component["name"],
                bunge_euler_deg=tuple(component["bunge_euler_deg"]),
                miller_label=component.get("miller_label", ""),
                notes=component.get("notes", ""),
            )
            for component in payload["components"]
        ),
        fractions=np.asarray(payload["fractions"], dtype=np.float64),
        random_fraction=payload["random_fraction"],
        kernel=_deserialize_kernel(payload["kernel"]),
        observed_density=np.asarray(payload["observed_density"], dtype=np.float64),
        predicted_density=np.asarray(payload["predicted_density"], dtype=np.float64),
        solver_message=payload.get("solver_message", ""),
    )


def _require_pole_figure_sampling(value: Any) -> PoleFigureSampling:
    """Validate a serialized ``sampling`` tag before it reaches the constructor.

    The tag decides which resampling estimator is correct, so an unrecognized
    value must fail at the contract boundary rather than be silently coerced to
    a default that would change the science.
    """

    if value not in ("scattered_poles", "sampled_density"):
        raise ValueError(
            "Pole-figure payload 'sampling' must be 'scattered_poles' or 'sampled_density'; "
            f"got {value!r}."
        )
    return cast("PoleFigureSampling", value)


def _serialize_pole_figure(pole_figure: PoleFigure) -> dict[str, Any]:
    return {
        **_base_payload("pytex.texture.pole_figure"),
        "pole": _serialize_crystal_plane(pole_figure.pole),
        "sample_directions": _as_float_list(pole_figure.sample_directions),
        "intensities": _as_float_list(pole_figure.intensities),
        "specimen_frame": _serialize_reference_frame(pole_figure.specimen_frame),
        "antipodal": pole_figure.antipodal,
        "includes_symmetry_family": pole_figure.includes_symmetry_family,
        "sampling": pole_figure.sampling,
        "sample_symmetry": None
        if pole_figure.sample_symmetry is None
        else _serialize_symmetry(pole_figure.sample_symmetry),
        "provenance": _serialize_provenance(pole_figure.provenance),
    }


def _deserialize_pole_figure(payload: dict[str, Any]) -> PoleFigure:
    _require_schema(payload, "pytex.texture.pole_figure")
    return PoleFigure(
        pole=_deserialize_crystal_plane(payload["pole"]),
        sample_directions=np.asarray(payload["sample_directions"], dtype=np.float64),
        intensities=np.asarray(payload["intensities"], dtype=np.float64),
        specimen_frame=_deserialize_reference_frame(payload["specimen_frame"]),
        antipodal=bool(payload["antipodal"]),
        # Added after the first contract version; older payloads described
        # family pole figures, which is the default.
        includes_symmetry_family=bool(payload.get("includes_symmetry_family", True)),
        # Also added later. Older payloads predate the distinction and came
        # overwhelmingly from `from_orientations`, so the pole-cloud reading is
        # the faithful default for them.
        sampling=_require_pole_figure_sampling(payload.get("sampling", "scattered_poles")),
        sample_symmetry=None
        if payload.get("sample_symmetry") is None
        else _deserialize_symmetry(payload["sample_symmetry"]),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_pole_figure_defocus_calibration(
    calibration: PoleFigureDefocusCalibration,
) -> dict[str, Any]:
    return {
        **_base_payload("pytex.texture.pole_figure_defocus_calibration"),
        "pole": _serialize_crystal_plane(calibration.pole),
        "tilt_deg": _as_float_list(calibration.tilt_deg),
        "defocus_factors": _as_float_list(calibration.defocus_factors),
        "ring_intensities": _as_float_list(calibration.ring_intensities),
        "azimuthal_relative_std": _as_float_list(calibration.azimuthal_relative_std),
        "ring_counts": _as_int_list(calibration.ring_counts),
        "reference_tilt_deg": calibration.reference_tilt_deg,
        "reference_intensity": calibration.reference_intensity,
        "background": calibration.background,
        "reducer": calibration.reducer,
        "synthetic": calibration.synthetic,
        "provenance": _serialize_provenance(calibration.provenance),
    }


def _deserialize_pole_figure_defocus_calibration(
    payload: dict[str, Any],
) -> PoleFigureDefocusCalibration:
    _require_schema(payload, "pytex.texture.pole_figure_defocus_calibration")
    return PoleFigureDefocusCalibration(
        pole=_deserialize_crystal_plane(payload["pole"]),
        tilt_deg=np.asarray(payload["tilt_deg"], dtype=np.float64),
        defocus_factors=np.asarray(payload["defocus_factors"], dtype=np.float64),
        ring_intensities=np.asarray(payload["ring_intensities"], dtype=np.float64),
        azimuthal_relative_std=np.asarray(payload["azimuthal_relative_std"], dtype=np.float64),
        ring_counts=np.asarray(payload["ring_counts"], dtype=np.int64),
        reference_tilt_deg=float(payload["reference_tilt_deg"]),
        reference_intensity=float(payload["reference_intensity"]),
        background=float(payload.get("background", 0.0)),
        reducer=cast(Any, payload.get("reducer", "mean")),
        synthetic=bool(payload.get("synthetic", False)),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_inverse_pole_figure(ipf: InversePoleFigure) -> dict[str, Any]:
    return {
        **_base_payload("pytex.texture.inverse_pole_figure"),
        "sample_direction": _as_float_list(ipf.sample_direction),
        "crystal_directions": _as_float_list(ipf.crystal_directions),
        "intensities": _as_float_list(ipf.intensities),
        "crystal_frame": _serialize_reference_frame(ipf.crystal_frame),
        "specimen_frame": _serialize_reference_frame(ipf.specimen_frame),
        "antipodal": ipf.antipodal,
        "crystal_symmetry": None
        if ipf.crystal_symmetry is None
        else _serialize_symmetry(ipf.crystal_symmetry),
        "provenance": _serialize_provenance(ipf.provenance),
    }


def _deserialize_inverse_pole_figure(payload: dict[str, Any]) -> InversePoleFigure:
    _require_schema(payload, "pytex.texture.inverse_pole_figure")
    return InversePoleFigure(
        sample_direction=np.asarray(payload["sample_direction"], dtype=np.float64),
        crystal_directions=np.asarray(payload["crystal_directions"], dtype=np.float64),
        intensities=np.asarray(payload["intensities"], dtype=np.float64),
        crystal_frame=_deserialize_reference_frame(payload["crystal_frame"]),
        specimen_frame=_deserialize_reference_frame(payload["specimen_frame"]),
        antipodal=bool(payload["antipodal"]),
        crystal_symmetry=None
        if payload.get("crystal_symmetry") is None
        else _deserialize_symmetry(payload["crystal_symmetry"]),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_odf(odf: ODF) -> dict[str, Any]:
    return {
        **_base_payload("pytex.texture.odf"),
        "orientations": _serialize_orientation_set(odf.orientations),
        "weights": _as_float_list(odf.weights),
        "kernel": _serialize_kernel(odf.kernel),
        "specimen_symmetry": None
        if odf.specimen_symmetry is None
        else _serialize_symmetry(odf.specimen_symmetry),
        "provenance": _serialize_provenance(odf.provenance),
    }


def _deserialize_odf(payload: dict[str, Any]) -> ODF:
    _require_schema(payload, "pytex.texture.odf")
    return ODF(
        orientations=_deserialize_orientation_set(payload["orientations"]),
        weights=np.asarray(payload["weights"], dtype=np.float64),
        kernel=_deserialize_kernel(payload["kernel"]),
        specimen_symmetry=None
        if payload.get("specimen_symmetry") is None
        else _deserialize_symmetry(payload["specimen_symmetry"]),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_odf_inversion_report(report: ODFInversionReport) -> dict[str, Any]:
    return {
        **_base_payload("pytex.texture.odf_inversion_report"),
        "odf": _serialize_odf(report.odf),
        "residual_norm": report.residual_norm,
        "objective_history": _as_float_list(report.objective_history),
        "iterations": report.iterations,
        "converged": report.converged,
        "regularization": report.regularization,
        "observation_count": report.observation_count,
        "dictionary_size": report.dictionary_size,
        "relative_residual_norm": report.relative_residual_norm,
        "mean_absolute_error": report.mean_absolute_error,
        "max_absolute_error": report.max_absolute_error,
        "predicted_intensities": _as_float_list(report.predicted_intensities),
        "dictionary_coverage_ratio": report.dictionary_coverage_ratio,
        "provenance": _serialize_provenance(report.provenance),
    }


def _deserialize_odf_inversion_report(payload: dict[str, Any]) -> ODFInversionReport:
    _require_schema(payload, "pytex.texture.odf_inversion_report")
    return ODFInversionReport(
        odf=_deserialize_odf(payload["odf"]),
        residual_norm=float(payload["residual_norm"]),
        objective_history=np.asarray(payload["objective_history"], dtype=np.float64),
        iterations=int(payload["iterations"]),
        converged=bool(payload["converged"]),
        regularization=float(payload["regularization"]),
        observation_count=int(payload["observation_count"]),
        dictionary_size=int(payload["dictionary_size"]),
        relative_residual_norm=float(payload["relative_residual_norm"]),
        mean_absolute_error=float(payload["mean_absolute_error"]),
        max_absolute_error=float(payload["max_absolute_error"]),
        predicted_intensities=np.asarray(payload["predicted_intensities"], dtype=np.float64),
        dictionary_coverage_ratio=float(payload["dictionary_coverage_ratio"]),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_harmonic_odf(odf: HarmonicODF) -> dict[str, Any]:
    return {
        **_base_payload("pytex.texture.harmonic_odf"),
        "coefficients": _as_float_list(odf.coefficients),
        "basis_terms": [
            {
                "degree": term.degree,
                "sample_order": term.sample_order,
                "crystal_order": term.crystal_order,
                "component": term.component,
            }
            for term in odf.basis_terms
        ],
        "basis_transform": _as_float_list(odf.basis_transform),
        "quadrature_orientations": _serialize_orientation_set(odf.quadrature_orientations),
        "quadrature_weights": _as_float_list(odf.quadrature_weights),
        "quadrature_basis_values": _as_float_list(odf.quadrature_basis_values),
        "degree_bandlimit": odf.degree_bandlimit,
        "crystal_symmetry": None
        if odf.crystal_symmetry is None
        else _serialize_symmetry(odf.crystal_symmetry),
        "specimen_symmetry": None
        if odf.specimen_symmetry is None
        else _serialize_symmetry(odf.specimen_symmetry),
        "phase": None if odf.phase is None else _serialize_phase(odf.phase),
        "pole_kernel": _serialize_kernel(odf.pole_kernel),
        "even_degrees_only": odf.even_degrees_only,
        "provenance": _serialize_provenance(odf.provenance),
    }


def _deserialize_harmonic_odf(payload: dict[str, Any]) -> HarmonicODF:
    _require_schema(payload, "pytex.texture.harmonic_odf")
    return HarmonicODF(
        coefficients=np.asarray(payload["coefficients"], dtype=np.float64),
        basis_terms=tuple(
            HarmonicBasisTerm(
                degree=int(term["degree"]),
                sample_order=int(term["sample_order"]),
                crystal_order=int(term["crystal_order"]),
                component=str(term["component"]),
            )
            for term in payload["basis_terms"]
        ),
        basis_transform=np.asarray(payload["basis_transform"], dtype=np.float64),
        quadrature_orientations=_deserialize_orientation_set(payload["quadrature_orientations"]),
        quadrature_weights=np.asarray(payload["quadrature_weights"], dtype=np.float64),
        quadrature_basis_values=np.asarray(payload["quadrature_basis_values"], dtype=np.float64),
        degree_bandlimit=int(payload["degree_bandlimit"]),
        crystal_symmetry=None
        if payload.get("crystal_symmetry") is None
        else _deserialize_symmetry(payload["crystal_symmetry"]),
        specimen_symmetry=None
        if payload.get("specimen_symmetry") is None
        else _deserialize_symmetry(payload["specimen_symmetry"]),
        phase=None if payload.get("phase") is None else _deserialize_phase(payload["phase"]),
        pole_kernel=_deserialize_kernel(payload["pole_kernel"]),
        even_degrees_only=bool(payload["even_degrees_only"]),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_crystal_map_phase(entry: CrystalMapPhase) -> dict[str, Any]:
    return {
        "phase_id": entry.phase_id,
        "name": entry.name,
        "symmetry": _serialize_symmetry(entry.symmetry),
        "phase": None if entry.phase is None else _serialize_phase(entry.phase),
        "aliases": list(entry.aliases),
        "provenance": _serialize_provenance(entry.provenance),
    }


def _deserialize_crystal_map_phase(payload: dict[str, Any]) -> CrystalMapPhase:
    phase = None if payload.get("phase") is None else _deserialize_phase(payload["phase"])
    symmetry = phase.symmetry if phase is not None else _deserialize_symmetry(payload["symmetry"])
    return CrystalMapPhase(
        phase_id=int(payload["phase_id"]),
        name=str(payload["name"]),
        symmetry=symmetry,
        phase=phase,
        aliases=tuple(str(value) for value in payload.get("aliases", ())),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_crystal_map(crystal_map: CrystalMap) -> dict[str, Any]:
    return {
        **_base_payload("pytex.ebsd.crystal_map"),
        "coordinates": _as_float_list(crystal_map.coordinates),
        "orientations": _serialize_orientation_set(crystal_map.orientations),
        "map_frame": _serialize_reference_frame(crystal_map.map_frame),
        "phase_entries": [
            _serialize_crystal_map_phase(entry) for entry in crystal_map.phase_entries
        ],
        "phase_ids": None if crystal_map.phase_ids is None else _as_int_list(crystal_map.phase_ids),
        "grid_shape": None
        if crystal_map.grid_shape is None
        else [int(value) for value in crystal_map.grid_shape],
        "grid_kind": crystal_map.grid_kind,
        "row_lengths": None
        if crystal_map.row_lengths is None
        else [int(value) for value in crystal_map.row_lengths],
        "step_sizes": None
        if crystal_map.step_sizes is None
        else [float(value) for value in crystal_map.step_sizes],
        "properties": {
            name: _as_float_list(values)
            for name, values in cast("Mapping[str, np.ndarray]", crystal_map.properties).items()
        },
        "acquisition_geometry": None
        if crystal_map.acquisition_geometry is None
        else _serialize_acquisition_geometry(crystal_map.acquisition_geometry),
        "calibration_record": None
        if crystal_map.calibration_record is None
        else _serialize_calibration_record(crystal_map.calibration_record),
        "measurement_quality": None
        if crystal_map.measurement_quality is None
        else _serialize_measurement_quality(crystal_map.measurement_quality),
        "provenance": _serialize_provenance(crystal_map.provenance),
    }


def _deserialize_crystal_map(payload: dict[str, Any]) -> CrystalMap:
    _require_schema(payload, "pytex.ebsd.crystal_map")
    return CrystalMap(
        coordinates=np.asarray(payload["coordinates"], dtype=np.float64),
        orientations=_deserialize_orientation_set(payload["orientations"]),
        map_frame=_deserialize_reference_frame(payload["map_frame"]),
        phase_entries=tuple(
            _deserialize_crystal_map_phase(entry) for entry in payload.get("phase_entries", ())
        ),
        phase_ids=None
        if payload.get("phase_ids") is None
        else np.asarray(payload["phase_ids"], dtype=np.int64),
        grid_shape=None
        if payload.get("grid_shape") is None
        else tuple(int(value) for value in payload["grid_shape"]),
        grid_kind=payload.get("grid_kind"),
        row_lengths=None
        if payload.get("row_lengths") is None
        else tuple(int(value) for value in payload["row_lengths"]),
        step_sizes=None
        if payload.get("step_sizes") is None
        else tuple(float(value) for value in payload["step_sizes"]),
        properties={
            str(name): np.asarray(values, dtype=np.float64)
            for name, values in payload.get("properties", {}).items()
        },
        acquisition_geometry=None
        if payload.get("acquisition_geometry") is None
        else _deserialize_acquisition_geometry(payload["acquisition_geometry"]),
        calibration_record=None
        if payload.get("calibration_record") is None
        else _deserialize_calibration_record(payload["calibration_record"]),
        measurement_quality=None
        if payload.get("measurement_quality") is None
        else _deserialize_measurement_quality(payload["measurement_quality"]),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_texture_report(report: TextureReport) -> dict[str, Any]:
    return {
        **_base_payload("pytex.ebsd.texture_report"),
        "odf": _serialize_odf(report.odf),
        "pole_figures": [
            _serialize_pole_figure(pole_figure) for pole_figure in report.pole_figures
        ],
        "inverse_pole_figures": [
            _serialize_inverse_pole_figure(ipf) for ipf in report.inverse_pole_figures
        ],
        "provenance": _serialize_provenance(report.provenance),
    }


def _deserialize_texture_report(payload: dict[str, Any]) -> TextureReport:
    _require_schema(payload, "pytex.ebsd.texture_report")
    return TextureReport(
        odf=_deserialize_odf(payload["odf"]),
        pole_figures=tuple(
            _deserialize_pole_figure(pole_figure) for pole_figure in payload.get("pole_figures", ())
        ),
        inverse_pole_figures=tuple(
            _deserialize_inverse_pole_figure(ipf) for ipf in payload.get("inverse_pole_figures", ())
        ),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )
