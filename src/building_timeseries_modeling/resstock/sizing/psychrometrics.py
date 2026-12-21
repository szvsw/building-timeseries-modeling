"""Float32 tensor translation of pinned Manual S psychrometrics.

Iterations preserve individual convergence masks and upstream stopping rules;
loops run over solver iterations, never buildings. Units F/psi/cfm/Btu per hour.
Source: HPXMLtoOpenStudio psychrometrics.rb and MathTools.Iterate.
"""

from collections.abc import Callable

import torch
from torch import Tensor


def psat(t):
    t = t + 459.67
    ice = torch.exp(
        -1.0214165e4 / t
        - 4.8932428
        + t * (-5.3765794e-3 + t * (1.9202377e-7 + t * (3.5575832e-10 - 9.0344688e-14 * t)))
        + 4.1635019 * torch.log(t)
    )
    water = torch.exp(
        -1.0440397e4 / t
        - 1.1294650e1
        + t * (-2.7022355e-2 + t * (1.2890360e-5 - 2.4780681e-9 * t))
        + 6.5459673 * torch.log(t)
    )

    return torch.where(t < 491.67, ice, water)


def humidity(t, rh, p):
    pw = rh * psat(t)
    return 0.62198 * pw / (p - pw)


def humidity_wetbulb(t, wb, p):
    pw = psat(wb)
    ws = (18.02 / 28.97) * pw / (p - pw)
    return ((1055 - (0.9991 - 0.4495) * wb) * ws - 0.2399 * (t - wb)) / (
        1055 + 0.4495 * t - 0.9991 * wb
    )


def enthalpy_c(t, w):
    return 1000 * (1.006 * t + w * (2501 + 1.86 * t))


def dewpoint_c(p, w):
    pw = p * w / (18.02 / 28.97 + w)
    alpha = torch.log(pw)
    t = 100.45 + 33.193 * alpha + 2.319 * alpha**2 + 0.17074 * alpha**3 + 1.2063 * pw**0.1984
    t = torch.where(t < 32, 90.12 + 26.142 * alpha + 0.8927 * alpha**2, t)
    return (t - 32) / 1.8


def massflow(t, p, cfm, w):
    pair = (18.02 / 28.97) * p / (18.02 / 28.97 + w)
    density = pair * 0.185 / (1.9858 / 28.97) / (t + 459.67)
    return cfm * density * (27.2155422 / 3600)


def iterate(x0, f0, x1, f1, x2, f2, count):
    """Vectorized source quadratic/secant update, including history selection."""
    done = ((x0 - x1).abs() < 1e-5 * x0.abs().clamp_min(1e-9)) & (count != 1) | (f0 == 0)
    mode = torch.full_like(x0, min(count, 3), dtype=torch.int64)
    same1, same2 = x0 == x1, x0 == x2
    swap = (mode == 3) & same1
    x1, f1 = torch.where(swap, x2, x1), torch.where(swap, f2, f1)
    mode = torch.where((mode == 3) & (same1 | same2), 2, mode)
    c = ((f2 - f0) / (x2 - x0) - (f1 - f0) / (x1 - x0)) / (x2 - x1)
    b = (f1 - f0) / (x1 - x0) - (x1 + x0) * c
    a = f0 - (b + c * x0) * x0
    disc = b**2 - 4 * a * c
    fallback = (c.abs() < 1e-9) | (((a + (b + c * x1) * x1 - f1) / f1).abs() > 1e-9) | (disc < 0)
    mode = torch.where((mode == 3) & fallback, 2, mode)
    root = (-b + disc.clamp_min(0).sqrt()) / (2 * c)
    other = -root - b / c
    root = torch.where((root - x0).abs() > (other - x0).abs(), other, root)
    root = torch.where(disc == 0, -b / (2 * c), root)
    history = (mode == 3) & (f2 * f0 > 0) & ((f1 * f0 <= 0) | (f2.abs() > f1.abs()))
    x2, f2 = torch.where(history, x1, x2), torch.where(history, f1, f2)
    slope = (f1 - f0) / (x1 - x0)
    mode = torch.where((mode == 2) & (slope == 0), 1, mode)
    xnew = torch.where(mode == 3, root, x0 - f0 / slope)
    xnew = torch.where(mode == 1, torch.where(x0.abs() > 1e-9, x0 * 1.1, 0.1), xnew)
    x2, f2 = torch.where(mode != 3, x1, x2), torch.where(mode != 3, f1, f2)
    return xnew, done, x0, f0, x2, f2


def _solve(initial: Tensor, residual: Callable[[Tensor], Tensor]) -> Tensor:
    """Source iterative solve, sharing history/individual convergence rules."""
    value = initial
    x1 = x2 = value
    f1 = f2 = residual(value)
    active = torch.ones_like(value, dtype=torch.bool)
    for count in range(1, 51):
        new, done, nx1, nf1, nx2, nf2 = iterate(value, residual(value), x1, f1, x2, f2, count)
        active = active & ~done
        value = torch.where(active, new, value)
        x1, f1, x2, f2 = (
            torch.where(active, n, o) for n, o in ((nx1, x1), (nf1, f1), (nx2, x2), (nf2, f2))
        )
        if not active.any():
            return value
    raise ValueError("Climate psychrometric calculation did not converge")


def wetbulb(t: Tensor, rh: Tensor, p: Tensor) -> Tensor:
    """Pinned Twb_fT_R_P, F/fraction/psi; vectorized over hourly observations."""
    boiling = _solve(torch.full_like(p, 212), lambda x: p - psat(x))
    initial = torch.minimum(t, boiling - 0.1).clamp_min(0)
    w = humidity(t, rh, p)
    result = _solve(initial, lambda x: w - humidity_wetbulb(t, x, p))
    return torch.minimum(result, t)


def coil_ao(t: Tensor, p: Tensor, q: Tensor, cfm: Tensor, shr: Tensor, win: Tensor) -> Tensor:
    mfr = massflow(t, p, cfm, win)
    tin = (t - 32) / 1.8
    dh = q * 0.2930710701722222 / mfr
    hin = enthalpy_c(tin, win)
    wout = ((hin - (1 - shr) * dh) / 1000 - 1.006 * tin) / (2501 + 1.86 * tin)
    hout = hin - dh
    tout = (hout / 1000 - wout * 2501) / (1.006 + wout * 1.86)
    slope = (win - wout) / (tin - tout)
    tadp = dewpoint_c(p, wout)
    step, last = torch.full_like(q, 5), torch.full_like(q, 100)
    active = torch.ones_like(q, dtype=torch.bool)
    wadp = torch.zeros_like(q)
    for i in range(100):
        if i:
            tadp = torch.where(active, tadp + step, tadp)
        wadp = torch.where(active, humidity_wetbulb(tadp * 1.8 + 32, tadp * 1.8 + 32, p), wadp)
        error = ((win - wadp) / (tin - tadp) - slope) / slope
        change = ((error > 0) & (last < 0)) | ((error < 0) & (last > 0))
        step = torch.where(active & change, -step / 2, step)
        last = torch.where(active, error, last)
        active = active & (error.abs() > 0.001) & (shr != 1)
        if not active.any():
            break
    hadp = enthalpy_c(tadp, wadp)
    return -((hout - hadp) / (hin - hadp)).clamp_min(0.01).log() * mfr


def coil_shr(t: Tensor, p: Tensor, q: Tensor, cfm: Tensor, ao: Tensor, win: Tensor) -> Tensor:
    mfr = massflow(t, p, cfm, win)
    bf = (-ao / mfr).exp()
    tin = (t - 32) / 1.8
    hin = enthalpy_c(tin, win)
    hadp = hin - (q * 0.2930710701722222 / mfr) / (1 - bf)
    tadp = dewpoint_c(p, win)
    x1, x2 = tadp, tadp
    wadp = humidity(tadp * 1.8 + 32, 1.0, p)
    e1 = e2 = hadp - enthalpy_c(tadp, wadp)
    active = torch.ones_like(q, dtype=torch.bool)
    for i in range(1, 51):
        wadp = torch.where(active, humidity(tadp * 1.8 + 32, 1.0, p), wadp)
        error = hadp - enthalpy_c(tadp, wadp)
        new, done, nx1, ne1, nx2, ne2 = iterate(tadp, error, x1, e1, x2, e2, i)
        update = active & ~done
        tadp = torch.where(update, new, tadp)
        x1, e1, x2, e2 = (
            torch.where(update, n, o) for n, o in ((nx1, x1), (ne1, e1), (nx2, x2), (ne2, e2))
        )
        active = update
        if not active.any():
            break
    if active.any():
        raise ValueError("Manual S coil SHR did not converge")
    return torch.where(
        hin != hadp, ((enthalpy_c(tin, wadp) - hadp) / (hin - hadp)).clamp_max(1), 1.0
    )
