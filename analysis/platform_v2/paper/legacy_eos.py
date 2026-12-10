"""Residual-Helmholtz equations of state and the property formulas used in this study.

Conventions (Span-Wagner style):  delta = rho / rhor,  tau = Tr / T,  and every model provides

    alphar(delta, tau) -> (a, a_d, a_dd, a_t, a_tt, a_dt)

Units follow the model's R.  LJ fluid: R = 1, T in eps/kB, rho in sigma^-3, energy per particle in
eps ("molar mass" 1).  Real fluids: SI with R = 8.314462618 J/mol/K, molar densities in mol/m^3.
"""
import numpy as np

R_GAS = 8.31446261815324
SQ2 = np.sqrt(2.0)


def _flat(*arrs):
    a = np.broadcast_arrays(*[np.asarray(x, dtype=float) for x in arrs])
    return [x.ravel() for x in a], a[0].shape


class TholLJ:
    def __init__(self):
        raise NotImplementedError("The Thol LJ reference requires the original research archive.")


_CUBIC = {
    "vdW": (27 / 64, 1 / 8, 0.0, 0.0),
    "SRK": (0.4274802335579846, 0.08664035, 1.0, 0.0),
    "PR": (0.45723552892138, 0.07779607390389, 2.0, -1.0),
}


class Cubic:
    """vdW / SRK / PR in residual-Helmholtz form, with optional constant volume translation.

    Reducing state: Tr = Tc, rhor = Pc/(R Tc).  The Soave alpha function is used for SRK and PR.
    c is a constant volume translation (v -> v + c) in the model's volume units.
    """
    def __init__(self, kind, Tc, Pc, omega, c=0.0, R=R_GAS):
        assert kind in _CUBIC
        self.kind, self.Tc, self.Pc, self.omega, self.R = kind, float(Tc), float(Pc), float(omega), R
        self.Oa, self.Ob, self.u, self.w = _CUBIC[kind]
        self.Tr = self.Tc
        self.rhor = self.Pc / (R * self.Tc)
        if kind == "PR":
            self.m = 0.37464 + 1.54226 * omega - 0.26992 * omega * omega
        elif kind == "SRK":
            self.m = 0.480 + 1.574 * omega - 0.176 * omega * omega
        else:
            self.m = 0.0
        self.c = c
        self.cstar = c * self.rhor

    @property
    def name(self):
        base = {"vdW": "vdW", "SRK": "SRK", "PR": "PR"}[self.kind]
        return base if self.c == 0 else base + "+c"

    # ---- Soave alpha and its tau-derivatives (al = alpha, al1 = d/dtau, al2 = d2/dtau2)
    def _soave(self, tau):
        if self.kind == "vdW":
            z = np.zeros_like(tau)
            return 1.0 + z, z.copy(), z.copy()
        m = self.m
        g = 1.0 + m * (1.0 - tau ** -0.5)
        g1 = 0.5 * m * tau ** -1.5
        g2 = -0.75 * m * tau ** -2.5
        return g * g, 2 * g * g1, 2 * (g1 * g1 + g * g2)

    def alphar(self, delta, tau):
        (d0, t), shape = _flat(delta, tau)
        cs = self.cstar
        d = d0 / (1.0 - cs * d0)                       # untranslated density
        f1 = 1.0 / (1.0 - cs * d0) ** 2
        f2 = 2.0 * cs / (1.0 - cs * d0) ** 3
        x = self.Ob * d
        D = 1.0 + self.u * x + self.w * x * x
        if self.w == 0.0:
            I = np.log1p(self.u * x) / self.u if self.u != 0.0 else x
        else:
            q = np.sqrt(self.u * self.u - 4 * self.w)
            I = np.log((2.0 + (self.u + q) * x) / (2.0 + (self.u - q) * x)) / q
        al, al1, al2 = self._soave(t)
        k = self.Oa / self.Ob
        A, A1, A2 = k * t * al, k * (al + t * al1), k * (2 * al1 + t * al2)
        a = -np.log1p(-x) - A * I
        ax = 1.0 / (1.0 - x) - A / D
        axx = 1.0 / (1.0 - x) ** 2 + A * (self.u + 2 * self.w * x) / D ** 2
        at, att, axt = -A1 * I, -A2 * I, -A1 / D
        ar = self.Ob * ax
        arr = self.Ob ** 2 * axx
        art = self.Ob * axt
        # Translation: alpha^r_translated(delta) = alpha^r(delta/(1-c delta)) - ln(1 - c delta); the
        # logarithm restores the ideal-gas part of the pressure.  Chain rule: f' = 1/(1-c delta)^2.
        one_m = 1.0 - cs * d0
        a_t = a - np.log(one_m)
        ar_t = ar * f1 + cs / one_m
        arr_t = arr * f1 ** 2 + ar * f2 + cs * cs / one_m ** 2
        art_t = art * f1
        return tuple(v.reshape(shape) for v in (a_t, ar_t, arr_t, at, att, art_t))

    # ---- exact density roots of the UNtranslated cubic at (T, p)
    def rho_roots(self, T, p):
        R, b = self.R, self.Ob * self.R * self.Tc / self.Pc
        aT = self.Oa * R * R * self.Tc ** 2 / self.Pc * self._soave(self.Tc / T)[0]
        u, w = self.u, self.w
        co = [-(p * w * b ** 3 + R * T * w * b * b + aT * b),
              p * (w - u) * b * b - R * T * u * b + aT,
              p * (u - 1) * b - R * T,
              p]
        r = np.roots(co)
        real = sorted(z.real for z in r if abs(z.imag) < 1e-9 * max(1.0, abs(z)) and z.real > 0)
        return [x for x in real if x < 1.0 / b], 1.0 / b

    def B2(self, T):
        """Second virial coefficient b - a(T)/(RT) in the model's volume units (translation: +c)."""
        al = self._soave(np.asarray(self.Tc / T, float))[0]
        return self.Ob * self.R * self.Tc / self.Pc * (1.0 - self.Oa / self.Ob * al * self.Tc / T) + self.c


def props(model, T, rho, Tc, Pc, cvig=1.5):
    """Thermodynamic properties at given (T, rho), made dimensionless with the FLUID's Tc and Pc.

    Returned (all dimensionless): Z; ur, hr, sr = residual internal energy/(R Tc), enthalpy/(R Tc)
    and entropy/R, the latter two at the same (T, p); cvr, cpr, cv, cp in units of R (cv, cp total
    with cvig = 1.5 and cpig = cvig + 1); kappa = kappa_T * Pc; ap = alpha_p * Tc;
    muJT = mu_JT * Pc / Tc; w2 = w^2 * M/(R Tc); gam = (dp/dT)_rho * Tc / Pc; Grun = Grueneisen; mur = mu^R/(R Tc)
    with mu^R referred to the ideal gas at the same (T, rho).
    """
    R = model.R
    (T, rho), shape = _flat(T, rho)
    d = rho / model.rhor
    tau = model.Tr / T
    a, ar, arr, at, att, art = model.alphar(d, tau)
    Z = 1.0 + d * ar
    W = 1.0 + 2 * d * ar + d * d * arr
    X = 1.0 + d * ar - tau * d * art
    out = {
        "Z": Z, "W": W, "X": X,
        "ur": (T / Tc) * tau * at,
        "sr": tau * at - a + np.log(Z),
        "cvr": -tau * tau * att,
        "kappa": (Pc / (R * Tc)) / (rho * (T / Tc) * W),
        "ap": X / ((T / Tc) * W),
        "gam": rho * R * X * Tc / Pc,
    }
    out["hr"] = out["ur"] + (T / Tc) * (Z - 1.0)
    out["mur"] = (T / Tc) * (a + d * ar)        # residual chemical potential /(R Tc), ideal gas at same (T, rho)
    out["cv"] = cvig + out["cvr"]
    out["cp"] = out["cv"] + X * X / W
    out["cpr"] = out["cp"] - cvig - 1.0
    out["muJT"] = (X / W - 1.0) * Pc / (Tc * rho * out["cp"] * R)
    out["w2"] = (T / Tc) * W * out["cp"] / out["cv"]
    out["Grun"] = X / out["cv"]
    out["lnZ"] = np.log(Z)
    return {k: v.reshape(shape) for k, v in out.items()}


def lnphi(model, T, rho):
    """ln(fugacity coefficient) = g^R/(RT) = alpha^r + delta*alpha_d - ln Z."""
    d = np.asarray(rho, float) / model.rhor
    a, ar = model.alphar(d, model.Tr / np.asarray(T, float))[:2]
    return a + d * ar - np.log1p(d * ar)
