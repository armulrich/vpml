"""Plan paired spatial-scale tests against immutable kinetic references."""
from math import isfinite, pi
from pathlib import Path

from vpml.io.atomic import atomic_write
from vpml.io.serialization import canonical_json_bytes, json_digest, read_json

from .manifest import read_manifest, rescale_case, validate_manifest


# Match the historical states.npy reference protocol (including the prefilter).
LANDAU_NUMERICS = dict(nx=1024, nv=8192, dt=0.01, block_steps=100,
                       batched_v_prefilter=True)


def _positive_choices(values, name):
    if not isinstance(values, list) or not values or any(
        type(x) not in (int, float) or not isfinite(x) or x <= 0 for x in values
    ) or len(set(values)) != len(values):
        raise ValueError(f"{name} must contain distinct finite positive values")
    return values


def _landau_case(k0, epsilon):
    return {"fundamental": k0, "domain_length": 2 * pi / k0, "epsilon": epsilon,
            "modes": [k0], "mode_weights": [1.0], "relative_phases": [0.0],
            "shape_normalization": 1.0}


def _entry(reference_id, source, family, k0, strength, mode_count, seed):
    return dict(case_id=reference_id, reference_id=reference_id, source=source,
                family=family, k0=k0, strength=strength, mode_count=mode_count, seed=seed)


def build_reference_suite(design, gaussian, landau):
    """Return an evaluation index and two native manifests of missing cases.

    A changed fundamental has a different physical domain. Reuse requires both
    the domain and complete initial condition to match the archived record.
    """
    if set(design) != {"wavenumbers", "validation_seeds", "strengths", "landau_epsilon"}:
        raise ValueError("Unrecognized wavenumber-transfer design")
    wavenumbers = _positive_choices(design["wavenumbers"], "wavenumbers")
    strengths = _positive_choices(design["strengths"], "strengths")
    seeds = design["validation_seeds"]
    if not isinstance(seeds, list) or not seeds or any(
        type(s) is not int or s < 0 for s in seeds
    ) or len(set(seeds)) != len(seeds):
        raise ValueError("validation_seeds must contain distinct nonnegative integers")
    epsilon, = _positive_choices([design["landau_epsilon"]], "landau_epsilon")
    validate_manifest(gaussian)
    originals = {c["case_id"]: c for c in gaussian["cases"]}
    selected = {}
    for c in gaussian["cases"]:
        if c["seed"] in seeds and c["split"] == "validation" and c["strength"] in strengths:
            key = (c["seed"], c["strength"])
            if key in selected:
                raise ValueError("The requested validation seed identifies several shapes")
            selected[key] = c
    entries, missing_gaussian, missing_landau = [], [], []
    for seed in seeds:
        for strength in strengths:
            if (seed, strength) not in selected:
                raise ValueError(f"No validation case for seed {seed}, strength {strength}")
            for k0 in wavenumbers:
                case = rescale_case(selected[seed, strength], k0, gaussian["amplitudes"])
                ref_id = case["case_id"]
                if ref_id in originals:
                    if originals[ref_id]["split"] != "validation":
                        raise ValueError("An evaluation shape occurs outside the validation split")
                    source = "gaussian_validation"
                else:
                    source = "gaussian_generated"
                    missing_gaussian.append(case)
                entries.append(_entry(ref_id, source, "gaussian", k0, strength, case["mode_count"], seed))

    for k0 in wavenumbers:
        spec = _landau_case(k0, epsilon)
        matches = [c for c in landau["cases"] if all(c.get(k) == v for k, v in spec.items())]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous archived reference for k0={k0}")
        if matches:
            ref_id, source = matches[0]["case_id"], "landau_archive"
        else:
            ref_id, source = "cosine_" + json_digest(spec)[:24], "landau_generated"
            missing_landau.append(dict(spec, case_id=ref_id))
        entries.append(_entry(ref_id, source, "landau", k0, epsilon, 1, None))
    extra_gaussian = dict(gaussian, cases=missing_gaussian)
    if missing_gaussian:
        validate_manifest(extra_gaussian)
    extra_landau = dict(numerics=LANDAU_NUMERICS, cases=missing_landau)
    sources = dict(gaussian_validation=gaussian, gaussian_generated=extra_gaussian,
                   landau_archive=landau, landau_generated=extra_landau)
    if len({e["case_id"] for e in entries}) != len(entries):
        raise ValueError("Duplicate case identity in benchmark")
    suite = dict(schema_version=1, design=design, cases=entries,
                 manifest_sha256={source: json_digest(m) for source, m in sources.items()},
                 training_wavenumbers=sorted({c["k0"] for c in gaussian["cases"] if c["split"] == "train"}))
    return suite, extra_gaussian, extra_landau


def _publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        atomic_write(path, lambda handle: handle.write(canonical_json_bytes(data, newline=True)), replace=False)
    except FileExistsError:
        if read_json(path) != data:
            raise ValueError(f"Existing manifest differs: {path}")


def prepare_suite(design_path, gaussian_path, landau_path, root):
    suite, gaussian, landau = build_reference_suite(
        read_json(design_path), read_manifest(gaussian_path), read_json(landau_path))
    root = Path(root)
    _publish(root / "gaussian/manifest.json", gaussian)
    _publish(root / "landau-manifest.json", landau)
    _publish(root / "suite.json", suite)
    return suite
