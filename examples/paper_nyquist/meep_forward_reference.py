"""Optional Meep 1.30.0 forward control for the supplementary S2 reconstruction.

Requires an actual PyMeep environment; the unrelated PyPI package named `meep`
is not a substitute. This script is not executed by the BeamZ notebook. It uses
the same explicit seed/layer-center choices as run_metalens_s2.py.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from parameters import S2Config, symmetric_controls


def main():
    import meep as mp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--layer-center-y-um", type=float, required=True)
    parser.add_argument("--source-span-um", type=float, default=5.2)
    parser.add_argument("--output", type=Path, default=Path("meep_s2_forward.json"))
    args = parser.parse_args()
    cfg = S2Config(
        seed=args.seed,
        layer_center_y_um=args.layer_center_y_um,
        source_span_um=args.source_span_um,
    )
    cfg.validate()
    controls = symmetric_controls(cfg)
    material = mp.MaterialGrid(
        mp.Vector3(cfg.control_shape_yx[1], cfg.control_shape_yx[0]),
        mp.Medium(epsilon=1),
        mp.Medium(epsilon=6),
        weights=controls.T.ravel(),
    )
    focus = mp.Vector3(0, cfg.focal_y_um)
    sim = mp.Simulation(
        cell_size=mp.Vector3(cfg.width / 1e-6, cfg.height / 1e-6),
        boundary_layers=[mp.PML(cfg.pml_um)],
        resolution=100,
        Courant=cfg.courant,
        geometry=[
            mp.Block(
                center=mp.Vector3(0, cfg.layer_center_y_um),
                size=mp.Vector3(cfg.design_width_um, cfg.design_height_um, mp.inf),
                material=material,
            )
        ],
        sources=[
            mp.Source(
                mp.GaussianSource(
                    frequency=cfg.frequency_c_over_a,
                    fwidth=cfg.frequency_width_c_over_a,
                    cutoff=cfg.cutoff,
                ),
                component=mp.Ez,
                center=mp.Vector3(0, cfg.source_y_um),
                size=mp.Vector3(cfg.source_span_um, 0),
            )
        ],
    )
    decay = mp.stop_when_fields_decayed(
        cfg.decay_window_a_over_c, mp.Ez, focus, cfg.decay_energy_ratio
    )
    samples = []

    def record(s):
        samples.append(
            (float(s.meep_time()), float(np.real(s.get_field_point(mp.Ez, focus))))
        )

    def stop(s):
        decayed = decay(s)
        return (
            s.meep_time() >= cfg.minimum_time_a_over_c and decayed
        ) or s.meep_time() >= cfg.maximum_time_a_over_c

    sim.run(record, until=stop)
    times, fields = np.asarray(samples).T
    dt = cfg.dtau
    # At t=0 the field is zero; retaining it does not change Eq S5.
    result = dict(
        meep_version=str(getattr(mp, "__version__", "unknown")),
        configuration=cfg.__dict__,
        time_a_over_c=times[-1],
        steps=int(round(times[-1] / dt)),
        objective_s5=float(0.5 * np.sum(fields**2) * dt),
        reconstruction=True,
        fields_are_authors_data=False,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    np.savez(
        args.output.with_suffix(".npz"),
        times_a_over_c=times,
        ez=fields,
        controls_yx=controls,
    )
    print(args.output)


if __name__ == "__main__":
    main()
