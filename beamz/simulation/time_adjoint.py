"""Finite-horizon discrete time adjoint with configurable overlap sampling.

Design-region electric fields or fine-step increments are retained at selected steps. A single
reverse scan synthesizes monitor forcing, transposes the source-free Yee/CPML
step, and accumulates dJ/deps = -lambda_E * (E_new-E_old)/eps. No AD traverses
either time loop. JAX differentiates the objective/material map and transposes
single linear update and observation operators. Source supports and CPML must
stay outside the design, as enforced by TopologyProblem. No terminal decay
approximation is made at stride one. Larger strides use weighted sampled
overlap quadrature, with finite-window and aliasing errors to be validated.
See arxiv.org/abs/2607.08159, section 4; this implementation samples the discrete
increment form or its finite-horizon summation-by-parts field/dual-difference form.
"""

import jax
import jax.numpy as jnp
import numpy as np

from beamz.simulation import kernels
from beamz.simulation.execute import build_step_context, forward_step
from beamz.simulation.observe import (
    _accumulate_dft,
    monitor_dft_should_accumulate,
    sample_recorder_fields,
)
from beamz.simulation.spectral_adjoint import (
    SpectralAdjoint,
    build_adjoint_transition,
)


class TimeDomainAdjoint(SpectralAdjoint):
    """Share monitor VJP plumbing/material maps with the spectral backend.

    Forward storage and reverse accumulation below replace both spectral loops.
    The inherited restrictions keep the first implementation on the validated
    lossless, nonperiodic, full-run rectangular-DFT topology subset.
    """

    supports_recorders = True

    def _monitor_data(self, state):
        return (*super()._monitor_data(state), state.recorded_fields)

    def _monitor_state(self, data):
        return super()._monitor_state(data[:3])._replace(recorded_fields=data[3])

    def _backward_data(self, density, beta, history, cotangents):
        return self._backward(
            density, beta, history, cotangents[0], cotangents[1], cotangents[3]
        )

    def _validate(self):
        if self.program.config.is_3d:
            raise ValueError("The time backend currently supports 2D simulations only.")
        if self.problem.sampling_stride > self.program.config.num_steps:
            raise ValueError("sampling_stride must not exceed the number of timesteps.")
        if self.problem.overlap_form == "field" and any(
            np.any(np.asarray(getattr(self.problem._initial, name)))
            for name in self.e_names
        ):
            raise ValueError(
                "Field overlap currently requires zero initial electric fields."
            )
        super()._validate()

    def _build_forward(self):
        problem, program = self.problem, self.program
        ctx = build_step_context(program)
        kernel = kernels.select_update_kernel(ctx)
        indices = tuple(jnp.asarray(idx) for idx in self.design_indices)
        stride = problem.sampling_stride
        field_form = problem.overlap_form == "field"
        steps = program.config.num_steps
        samples = (steps + stride - 1) // stride

        def run(density, beta):
            coefficients = problem._coefficients(density, beta)

            def step(state, _):
                after = forward_step(
                    state,
                    ctx=ctx,
                    coeffs=coefficients,
                    program=program,
                    update_kernel=kernel,
                    observation_time=problem._initial.t
                    + (state.current_step + 1).astype(jnp.float32) * ctx.dt_scalar,
                )
                # Store E_(i+1) for field overlap, or the fine-step increment.
                delta = tuple(
                    (
                        getattr(after, name)
                        if field_form
                        else getattr(after, name) - getattr(state, name)
                    ).ravel()[idx]
                    for name, idx in zip(self.e_names, indices, strict=True)
                )
                return after, delta

            if stride == 1:
                return jax.lax.scan(step, problem._initial, None, length=steps)

            # Allocate only coarse storage. Never form a full history and slice
            # it afterwards: that would retain the original peak allocation.
            history = tuple(
                jnp.zeros((samples, idx.size), dtype=jnp.float32) for idx in indices
            )

            def sampled_step(carry, _):
                state, history = carry
                after, delta = step(state, None)
                i = state.current_step
                history = jax.lax.cond(
                    i % stride == 0,
                    lambda h: tuple(
                        a.at[i // stride].set(d) for a, d in zip(h, delta, strict=True)
                    ),
                    lambda h: h,
                    history,
                )
                return (after, history), None

            return jax.lax.scan(
                sampled_step, (problem._initial, history), None, length=steps
            )[0]

        self._forward = jax.jit(run)

    def _checked_forward(self, density, beta):
        state, history = self._forward(density, beta)
        self.last_diagnostics = {
            "backend": "time",
            "overlap_form": self.problem.overlap_form,
            "history_representation": "electric_field"
            if self.problem.overlap_form == "field"
            else "electric_increment",
            "requested_sampling_stride": self.problem.requested_sampling_stride,
            "declared_max_frequency_hz": self.problem.sampling_max_frequency,
            "sampling_safety_factor": self.problem.sampling_safety_factor,
            "declared_nyquist_stride": self.problem.nyquist_stride,
            "sampling_within_declared_bound": None
            if self.problem.sampling_max_frequency is None
            else 2
            * self.problem.sampling_max_frequency
            * self.problem.sampling_safety_factor
            * self.problem.sampling_stride
            * self.program.config.dt
            <= 1 + 1e-12,
            "sampling_stride": self.problem.sampling_stride,
            "gradient_is_approximate": self.problem.sampling_stride > 1,
            "sampled_timesteps": history[0].shape[0],
            "sample_interval_seconds": self.problem.sampling_stride
            * self.program.config.dt,
            "last_sample_weight": (self.program.config.num_steps - 1)
            % self.problem.sampling_stride
            + 1,
            "quadrature": "left_rectangle_with_partial_tail",
            "forward_timesteps": self.program.config.num_steps,
            "adjoint_solves": 0,
            "recorded_trace_bytes": sum(
                v.size * v.dtype.itemsize for v in state.recorded_fields
            ),
            "dft_frequencies": sum(m.freq_count for m in self.program.monitors),
            "stored_design_history_values": sum(v.size for v in history),
            "stored_design_history_bytes": sum(
                v.size * v.dtype.itemsize for v in history
            ),
        }
        return state, history

    def _build_adjoint(self):
        problem, program = self.problem, self.program
        initial = problem._initial
        stride = problem.sampling_stride
        field_form = problem.overlap_form == "field"
        ctx = build_step_context(program)
        zero, scales, transition = build_adjoint_transition(
            problem, self.names, self.e_names, dtype=jnp.float32
        )
        indices = tuple(jnp.asarray(idx) for idx in self.design_indices)
        dft_zero = (
            jnp.zeros_like(initial.dft_vec_re),
            jnp.zeros_like(initial.dft_vec_im),
            jnp.zeros_like(initial.dft_weight_sum),
        )

        def observation(physics, i):
            # Identical phase rounding, gather weights, masks, physical scaling
            # and final-step gating to ordinary monitor accumulation.
            values = {
                name: v / scale
                for name, v, scale in zip(
                    self.names,
                    physics[: len(self.names)],
                    scales[: len(self.names)],
                    strict=True,
                )
            }
            fields = tuple(
                values.get(name, jnp.zeros_like(getattr(initial, name)))
                for name in ("ex", "ey", "ez", "hx", "hy", "hz")
            )
            t = initial.t + (i + 1).astype(jnp.float32) * ctx.dt_scalar
            data = dft_zero
            for mon in program.monitors:
                if mon.dft_enabled and mon.freq_count and mon.dft_point_count:
                    enabled = monitor_dft_should_accumulate(
                        True,
                        i,
                        t,
                        mon.dft_t_start,
                        mon.dft_t_end,
                        mon.dft_record_interval,
                    )
                    data = jax.lax.cond(
                        enabled,
                        lambda carry, mon=mon: _accumulate_dft(
                            mon, carry, fields, t, ctx.dt_scalar
                        ),
                        lambda carry: carry,
                        data,
                    )
            samples = [
                jnp.zeros(v.shape[1:], dtype=v.dtype) for v in initial.recorded_fields
            ]
            public_fields = dict(
                zip(("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"), fields, strict=True)
            )
            for mon in program.monitors:
                if mon.recorder_index >= 0:
                    for index, value in zip(
                        mon.field_buffer_indices,
                        sample_recorder_fields(mon, public_fields),
                        strict=True,
                    ):
                        samples[index] = value
            return (*data[:2], tuple(samples))

        def run(coefficients, material, history, grad_re, grad_im, grad_recorded):
            transpose_step = jax.linear_transpose(
                lambda x: transition(x, coefficients), zero
            )

            def reverse(carry, data):
                dual, gradient, future_e = carry
                i = data
                forcing = jax.linear_transpose(lambda x: observation(x, i), zero)(
                    (grad_re, grad_im, tuple(v[i] for v in grad_recorded))
                )[0]
                dual = tuple(a + b for a, b in zip(dual, forcing, strict=True))

                current_e = tuple(
                    lam.ravel()[idx]
                    for lam, idx in zip(dual[: len(self.e_names)], indices, strict=True)
                )
                # Summation by parts with E_0=0 and lambda_T=0:
                # -sum lambda_i*(E_(i+1)-E_i)/eps
                # = sum E_(i+1)*(lambda_(i+1)-lambda_i)/eps.
                # future_e is lambda_(i+1), NOT A.T*lambda_(i+1).
                # Initializing it to zero retains the final boundary term.
                factor = (
                    tuple(a - b for a, b in zip(future_e, current_e, strict=True))
                    if field_form
                    else tuple(-v for v in current_e)
                )

                def accumulate(gradient):
                    # This is a quadrature of the exact discrete sensitivity,
                    # not a coarse finite difference of forward E. A sample at
                    # i represents [i, min(i+k, T)); sum of weights is exactly T.
                    delta = tuple(v[i // stride] for v in history)
                    weight = jnp.minimum(stride, program.config.num_steps - i)
                    return tuple(
                        g + weight * f * d / eps
                        for g, f, d, eps in zip(
                            gradient, factor, delta, material, strict=True
                        )
                    )

                if stride == 1:
                    gradient = accumulate(gradient)
                else:
                    gradient = jax.lax.cond(
                        i % stride == 0, accumulate, lambda g: g, gradient
                    )
                return (
                    transpose_step(dual)[0],
                    gradient,
                    current_e if field_form else (),
                ), None

            (_, gradient, _), _ = jax.lax.scan(
                reverse,
                (
                    zero,
                    tuple(jnp.zeros_like(v) for v in material),
                    tuple(jnp.zeros_like(v) for v in material) if field_form else (),
                ),
                jnp.arange(program.config.num_steps),
                reverse=True,
            )
            return gradient

        self._reverse = jax.jit(run)

    def _backward(self, density, beta, history, grad_re, grad_im, grad_recorded=None):
        coefficients = self.problem._coefficients(density, beta)
        if grad_recorded is None:
            grad_recorded = tuple(
                jnp.zeros_like(v) for v in self.problem._initial.recorded_fields
            )
        cotangent = self._reverse(
            coefficients,
            self._material_map(density, beta),
            history,
            grad_re,
            grad_im,
            grad_recorded,
        )
        self.last_diagnostics.update(
            adjoint_solves=1, adjoint_timesteps=self.program.config.num_steps
        )
        return self._pullback(density, beta, cotangent)
