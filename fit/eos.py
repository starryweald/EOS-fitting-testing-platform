"""Pure-fluid Peng-Robinson family; SI molar units throughout."""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import brentq

R = 8.31446261815324
SQ2 = math.sqrt(2)


class ModelFailure(RuntimeError):
    pass


class PR:
    def __init__(self, fluid: dict, coefficients):
        self.f = fluid
        self.c = np.asarray(coefficients, dtype=float)
        if self.c.shape != (3,) or not np.isfinite(self.c).all():
            raise ValueError("PR correction requires three finite coefficients")
        tc, pc = fluid["Tc"], fluid["Pc"]
        self.ac = 0.457235529 * R*R*tc*tc/pc
        self.bc = 0.077796074 * R*tc/pc
        self.b = self.bc*math.exp(self.c[2])
        self.k = 0.37464+1.54226*fluid["omega"]-0.26992*fluid["omega"]**2

    def attraction(self, T):
        tc = self.f["Tc"]
        tr = T/tc
        s = math.sqrt(tr)
        f = 1+self.k*(1-s)
        if f <= 0:
            raise ModelFailure("Soave alpha factor outside valid domain")
        fp = -self.k*s/(2*T)
        fpp = self.k*s/(4*T*T)
        x = 1-tr
        g = 2*math.log(f)+self.c[0]*x+self.c[1]*x*x
        gp = 2*fp/f-self.c[0]/tc-2*self.c[1]*x/tc
        gpp = 2*(fpp/f-(fp/f)**2)+2*self.c[1]/(tc*tc)
        a = self.ac*math.exp(g)
        return a, a*gp, a*(gpp+gp*gp)

    def L(self, rho):
        z = self.b*rho
        if z < 0 or z >= 1:
            raise ModelFailure("density reaches excluded-volume pole")
        return math.log((1+(1+SQ2)*z)/(1+(1-SQ2)*z))/(2*SQ2*self.b)

    def pressure(self, T, rho):
        a, _, _ = self.attraction(T)
        z = self.b*rho
        if z >= 1 or rho <= 0:
            raise ModelFailure("density outside PR domain")
        return R*T*rho/(1-z)-a*rho*rho/(1+2*z-z*z)

    def pressure_derivatives(self, T, rho):
        a, ap, _ = self.attraction(T)
        z = self.b*rho
        if rho <= 0 or z >= 1:
            raise ModelFailure("density outside PR domain")
        d = 1+2*z-z*z
        dpdrho = R*T/(1-z)**2-2*a*rho*(1+z)/d**2
        dpdT = R*rho/(1-z)-ap*rho*rho/d
        return dpdrho, dpdT

    def energy_cv(self, T, rho, cv0):
        a, ap, app = self.attraction(T)
        L = self.L(rho)
        return (T*ap-a)*L, cv0+T*app*L

    def z_roots(self, T, p):
        if T <= 0 or p <= 0:
            raise ModelFailure("T and p must be positive")
        a, _, _ = self.attraction(T)
        A = a*p/(R*T)**2
        B = self.b*p/(R*T)
        roots = np.roots([1, -(1-B), A-3*B*B-2*B, -(A*B-B*B-B**3)])
        found = sorted(float(z.real) for z in roots if abs(z.imag) < 1e-8 and z.real > B*(1+1e-10))
        if not found:
            raise ModelFailure("no physical compressibility root")
        return found, A, B

    @staticmethod
    def lnphi(z, A, B):
        return z-1-math.log(z-B)-A/(2*SQ2*B)*math.log((z+(1+SQ2)*B)/(z+(1-SQ2)*B))

    def density_tp(self, T, p, phase):
        roots, A, B = self.z_roots(T, p)
        if phase == "Liquid":
            z = roots[0]
        elif phase in ("Gas", "Vapor"):
            z = roots[-1]
        elif len(roots) == 1:
            z = roots[0]
        else:
            z = min(roots, key=lambda q: self.lnphi(q, A, B))
        return p/(z*R*T)

    def saturation(self, T):
        if T >= self.f["Tc"]:
            raise ModelFailure("saturation requested at or above reference Tc")
        def gap(logp):
            roots, A, B = self.z_roots(T, math.exp(logp))
            if len(roots) < 2:
                raise ModelFailure("no distinct vapor and liquid roots")
            return self.lnphi(roots[0], A, B)-self.lnphi(roots[-1], A, B)
        upper = min(self.f["Pc"]*0.999, R*T/(self.b)*0.5)
        candidates = np.linspace(math.log(max(1e-8, upper*1e-8)), math.log(upper), 95)
        prev = None
        for q in candidates:
            try:
                value = gap(q)
            except ModelFailure:
                continue
            if prev is not None and value*prev[1] <= 0:
                lp = brentq(gap, prev[0], q, xtol=1e-11)
                p = math.exp(lp)
                roots, _, _ = self.z_roots(T, p)
                return p, p/(roots[0]*R*T), p/(roots[-1]*R*T)
            prev = (q, value)
        # Near the critical point a logarithmic pressure scan can miss the entire
        # three-root interval. Bound it by dp/d(rho)=0 in y=b*rho.
        attraction = self.attraction(T)[0]
        k = attraction/(R*T*self.b)
        turning = np.roots([1-2*k, -4+2*k, 2+2*k, 4-2*k, 1])
        y = sorted(r.real for r in turning if abs(r.imag)<1e-10 and 0<r.real<1)
        if len(y)==2:
            pmax, pmin = (self.pressure(T, value/self.b) for value in y)
            low = max(pmin, 1e-12*pmax, 1e-12)
            width = pmax-low
            if width>0:
                lo, hi = math.log(low+width*1e-5), math.log(pmax-width*1e-5)
                if lo<hi and gap(lo)*gap(hi)<=0:
                    p = math.exp(brentq(gap,lo,hi,xtol=1e-13))
                    roots, _, _ = self.z_roots(T,p)
                    return p,p/(roots[0]*R*T),p/(roots[-1]*R*T)
        raise ModelFailure("saturation bracket not found")

    def predict(self, point, cv0=None):
        T = point["T"]
        prop = point["property"]
        if prop == "B2":
            return self.b - self.attraction(T)[0]/(R*T)
        if prop == "p":
            return self.pressure(T, point["rho_input"])
        if prop == "p_sat":
            return self.saturation(T)[0]
        if prop in ("rho_sat_l", "rho_sat_l_molar"):
            rho = self.saturation(T)[1]
            return rho*self.f["M"] if prop == "rho_sat_l" else rho
        if prop in ("rho_mass", "rho_molar"):
            rho = self.density_tp(T, point["p_input"], point["phase"])
            return rho*self.f["M"] if prop == "rho_mass" else rho
        if prop in ("cp", "cv", "speed_sound"):
            rho = point.get("rho_input") or self.density_tp(T, point["p_input"], point["phase"])
            cv = self.energy_cv(T, rho, cv0)[1]
            if cv <= 0:
                raise ModelFailure("nonpositive heat capacity")
            if prop == "cv":
                return cv
            dpdrho, dpdT = self.pressure_derivatives(T, rho)
            if dpdrho <= 0:
                raise ModelFailure("nonpositive isothermal pressure derivative")
            if prop == "cp":
                return cv + T*dpdT**2/(rho*rho*dpdrho)
            w2 = (dpdrho+T*dpdT*dpdT/(rho*rho*cv))/self.f["M"]
            if cv <= 0 or w2 <= 0:
                raise ModelFailure("nonpositive heat capacity or sound speed squared")
            return math.sqrt(w2)
        raise ValueError(f"unsupported property {prop}")
