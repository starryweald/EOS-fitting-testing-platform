"""Pure-fluid EOS interfaces; all SI quantities are molar. LJ uses explicit reduced units."""
import ast
import math
import warnings
import numpy as np
import sympy as sp
from scipy.integrate import quad, IntegrationWarning
from scipy.optimize import brentq, least_squares

T, rho, tau, delta = sp.symbols("T rho tau delta", positive=True)
R_SI = 8.31446261815324

class Unsupported(ValueError): pass
class NumericalFailure(ValueError): pass

def finite(x):
    x = float(x)
    if not math.isfinite(x): raise NumericalFailure("Non-finite result")
    return x

def expression(text, symbols, parameters=None):
    """Restricted AST parser; never eval/sympify user text."""
    if len(text) > 12000: raise ValueError("Expression too long")
    tree = ast.parse(text, mode="eval")
    if len(list(ast.walk(tree))) > 2000: raise ValueError("Expression too complex")
    names = dict(symbols)
    for key, value in (parameters or {}).items():
        if key in names: raise ValueError("Parameter shadows variable: " + key)
        names[key] = sp.Rational(str(finite(value)))
    functions = {"log": sp.log, "exp": sp.exp, "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos}
    def visit(n):
        if isinstance(n, ast.Expression): return visit(n.body)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float): return sp.Rational(str(finite(n.value)))
        if isinstance(n, ast.Name) and n.id in names: return names[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            return visit(n.operand) * (-1 if isinstance(n.op, ast.USub) else 1)
        if isinstance(n, ast.BinOp):
            a, b = visit(n.left), visit(n.right)
            if isinstance(n.op, ast.Add): return a+b
            if isinstance(n.op, ast.Sub): return a-b
            if isinstance(n.op, ast.Mult): return a*b
            if isinstance(n.op, ast.Div): return a/b
            if isinstance(n.op, ast.Pow):
                if b.is_number and abs(float(b)) > 100: raise ValueError("Exponent too large")
                return a**b
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in functions and len(n.args)==1 and not n.keywords:
            return functions[n.func.id](visit(n.args[0]))
        raise ValueError("Unsupported expression syntax: "+type(n).__name__)
    return visit(tree)

class EOS:
    def __init__(self, card):
        self.card = card
        self.id = card["id"]
        self.R = float(card.get("R", R_SI))
        self.units = card["unit_system"]
        if self.units not in ("SI_molar", "LJ_reduced"): raise ValueError("Unknown unit system")
        if self.R <= 0: raise ValueError("R must be positive")
        self.domain = card["domain"]
        self.last_numeric = {}
    def inside(self, t, d):
        return self.domain["T"][0] <= t <= self.domain["T"][1] and self.domain["rho"][0] <= d <= self.domain["rho"][1]
    def p(self,t,d): raise NotImplementedError
    def ar(self,t,d): raise Unsupported("Residual Helmholtz closure not supplied")
    def derivatives(self,t,d): raise NotImplementedError
    def properties(self,t,d):
        if t<=0 or d<=0: raise ValueError("Positive temperature and density required")
        p = self.p(t,d)
        dpd, dpt = self.derivatives(t,d)
        out = {"p":p, "Z":p/(d*self.R*t), "dpdrho":dpd, "dpdT":dpt}
        if dpd != 0: out["kappa_T"] = 1/(d*dpd)
        return out
    def mu_reduced(self,t,d):
        return math.log(d) + self.ar(t,d) + self.p(t,d)/(d*self.R*t)
    def roots(self,t,p,bounds=None,grid=400):
        lo,hi = bounds or self.domain["rho"]
        if not (0<lo<hi): raise ValueError("Positive density bounds required")
        points = np.geomspace(lo,hi,grid)
        found=[]
        for a,b in zip(points[:-1],points[1:]):
            try:
                fa,fb=self.p(t,a)-p,self.p(t,b)-p
                if fa==0: root=float(a)
                elif fa*fb<0: root=brentq(lambda d:self.p(t,d)-p,a,b,xtol=1e-12,rtol=1e-12)
                else: continue
                if abs(self.p(t,root)-p)>1e-7*max(abs(p),self.R*t*root,1e-15): continue
                if not any(abs(root-x["rho"])<1e-7*max(root,1e-20) for x in found):
                    slope=self.derivatives(t,root)[0]
                    found.append({"rho":root,"dpdrho":slope,"mechanically_stable":slope>0})
            except (ValueError,OverflowError,ZeroDivisionError): continue
        return found
    def density(self,t,p,branch="stable",grid=400):
        roots = [r for r in self.roots(t,p,grid=grid) if r["mechanically_stable"]]
        if not roots: raise NumericalFailure("No mechanically stable root in configured search interval")
        if branch=="gas": selected=roots[0]
        elif branch=="liquid": selected=roots[-1]
        elif branch=="stable":
            if len(roots)==1: selected=roots[0]
            else:
                energies=[self.mu_reduced(t,r["rho"]) for r in roots]
                order=np.argsort(energies)
                if abs(energies[order[0]]-energies[order[1]])<1e-7:
                    raise NumericalFailure("Coexistence: density not unique at T,p")
                selected=roots[int(order[0])]
        else: raise ValueError("branch must be gas/liquid/stable")
        return dict(selected,roots=roots,branch=branch,global_stability="minimum among discovered roots" if branch=="stable" else "branch requested; not globally certified")
    def coexistence(self,t,guess,options):
        lo,hi=self.domain["rho"]
        split=float(options["split_density"])
        if not lo<guess[0]<split<guess[1]<hi: raise ValueError("Initial densities must bracket split_density inside domain")
        pscale=self.R*t*split
        def residual(x):
            dv,dl=np.exp(x)
            return [(self.p(t,dv)-self.p(t,dl))/pscale,
                    self.mu_reduced(t,dv)-self.mu_reduced(t,dl)]
        fit=least_squares(residual,np.log(guess),bounds=(np.log([lo,split]),np.log([split,hi])),
                          xtol=1e-12,ftol=1e-12,gtol=1e-12,max_nfev=1000)
        dv,dl=map(float,np.exp(fit.x))
        err=float(np.max(np.abs(residual(fit.x))))
        gap=(dl-dv)/max(dl,dv)
        slopes=[self.derivatives(t,d)[0] for d in (dv,dl)]
        p=self.p(t,dv)
        if not fit.success or err>options.get("residual_tolerance",1e-7) or gap<options.get("min_relative_gap",1e-4) or min(slopes)<=0 or p<=0:
            raise NumericalFailure(f"Rejected coexistence: residual={err}, gap={gap}, slopes={slopes}")
        # Discrete common-tangent test over the entire configured density interval.
        mu=self.mu_reduced(t,dv)
        densities=np.geomspace(lo,hi,500)
        excess=[d*(math.log(d)+self.ar(t,d))-mu*d+p/(self.R*t) for d in densities]
        minimum=float(min(excess))
        if minimum < -options.get("tangent_tolerance",1e-6)*max(dl,1e-20):
            raise NumericalFailure(f"Common tangent violated on validation grid: {minimum}")
        return {"p_sat":p,"rho_v":dv,"rho_l":dl,"residual":err,"relative_gap":gap,
                "slopes":slopes,"tangent_grid_min":minimum,"stability_scope":"500-point density grid; not a proof","nfev":fit.nfev}

class SymbolicEOS(EOS):
    def __init__(self,card):
        super().__init__(card)
        self.kind=card["kind"]
        rconst=sp.Rational(str(self.R))
        params=dict(card.get("parameters",{}),R=self.R)
        self.ar_expr=None
        self.a0_expr=None
        if self.kind=="pvt":
            pexpr=expression(card["expression"],{"T":T,"rho":rho,"v":1/rho},params)
            if card.get("residual_expression"):
                self.ar_expr=expression(card["residual_expression"],{"T":T,"rho":rho},params)
                difference=sp.simplify(pexpr-rho*rconst*T*(1+rho*sp.diff(self.ar_expr,rho)))
                if difference != 0:
                    # Numerical closure test, recorded; no symbolic equality claimed.
                    for tt,dd in card.get("closure_check_points",[]):
                        if abs(float(difference.subs({T:tt,rho:dd})))>1e-8*max(abs(float(pexpr.subs({T:tt,rho:dd}))),1):
                            raise ValueError("PVT and residual_expression are inconsistent")
                    if not card.get("closure_check_points"): raise ValueError("Nonzero closure difference; supply check points or correct formula")
            self.closure=card.get("closure")
            if self.closure=="integrate_ideal_limit":
                integrand=sp.cancel((pexpr/(rho*rconst*T)-1)/rho)
                limit=sp.limit(pexpr/(rho*rconst*T),rho,0,dir="+")
                if sp.simplify(limit-1)!=0: raise ValueError("Ideal-gas low density limit is not 1")
                self.integrand=sp.lambdify((T,rho),integrand,"math")
                self.integrand_zero=sp.lambdify(T,sp.limit(integrand,rho,0,dir="+"),"math")
                self.integrand_T=sp.lambdify((T,rho),sp.diff(integrand,T),"math")
                self.integrand_TT=sp.lambdify((T,rho),sp.diff(integrand,T,2),"math")
        elif self.kind=="helmholtz":
            tr,dr=float(card["T_red"]),float(card["rho_red"])
            if min(tr,dr)<=0: raise ValueError("Reducing scales must be positive")
            ar=expression(card["alpha_r"],{"tau":tau,"delta":delta},params)
            self.ar_expr=ar.subs({tau:tr/T,delta:rho/dr})
            if card.get("alpha_0"):
                self.a0_expr=expression(card["alpha_0"],{"tau":tau,"delta":delta},params).subs({tau:tr/T,delta:rho/dr})
                if sp.simplify(rho*sp.diff(self.a0_expr,rho)-1)!=0: raise ValueError("alpha_0 must satisfy rho*d(alpha_0)/d(rho)=1")
            pexpr=rho*rconst*T*(1+rho*sp.diff(self.ar_expr,rho))
        else: raise ValueError("Unknown expression kind")
        self._p=sp.lambdify((T,rho),pexpr,"math")
        self._pd=sp.lambdify((T,rho),sp.diff(pexpr,rho),"math")
        self._pt=sp.lambdify((T,rho),sp.diff(pexpr,T),"math")
        self._pdd=sp.lambdify((T,rho),sp.diff(pexpr,rho,2),"math")
        self.thermal={}
        if self.ar_expr is not None:
            self._ar=sp.lambdify((T,rho),self.ar_expr,"math")
            ur=-rconst*T*T*sp.diff(self.ar_expr,T)
            cvr=sp.diff(ur,T)
            self.thermal={"u_res":sp.lambdify((T,rho),ur,"math"),"cv_res":sp.lambdify((T,rho),cvr,"math")}
            if self.a0_expr is not None:
                a=self.ar_expr+self.a0_expr
                u=-rconst*T*T*sp.diff(a,T)
                self.thermal.update(u=sp.lambdify((T,rho),u,"math"),
                                    cv=sp.lambdify((T,rho),sp.diff(u,T),"math"),
                                    s=sp.lambdify((T,rho),-rconst*(a+T*sp.diff(a,T)),"math"))
        self.structure={}
        if card.get("compute_structure_diagnostics", True):
            try:
                z=pexpr/(rho*rconst*T)
                self.structure["ideal_limit"]=str(sp.limit(z,rho,0,dir="+"))
                self.structure["B2"]=str(sp.limit(sp.diff(z,rho),rho,0,dir="+"))
                self.structure["B3"]=str(sp.limit(sp.diff(z,rho,2)/2,rho,0,dir="+"))
            except Exception as e: self.structure["error"]=str(e)
    def p(self,t,d): return finite(self._p(t,d))
    def derivatives(self,t,d): return finite(self._pd(t,d)),finite(self._pt(t,d))
    def ar(self,t,d):
        if self.ar_expr is not None: return finite(self._ar(t,d))
        if getattr(self,"closure",None)!="integrate_ideal_limit": return super().ar(t,d)
        tol=self.card.get("quadrature_tolerance",1e-9)
        with warnings.catch_warnings():
            warnings.simplefilter("error",IntegrationWarning)
            value,error=quad(lambda x:self.integrand(t,x) if x else self.integrand_zero(t),0,d,epsabs=tol,epsrel=tol,limit=200)
        self.last_numeric={"quadrature_error_estimate":error,"quadrature_tolerance":tol}
        if error>10*tol*max(1,abs(value)): raise NumericalFailure("Residual integral did not meet tolerance")
        return finite(value)
    def properties(self,t,d):
        out=super().properties(t,d)
        for name,fun in self.thermal.items(): out[name]=finite(fun(t,d))
        if self.ar_expr is None and getattr(self,"closure",None)=="integrate_ideal_limit":
            tol=self.card.get("quadrature_tolerance",1e-9)
            with warnings.catch_warnings():
                warnings.simplefilter("error",IntegrationWarning)
                at,et=quad(lambda x:self.integrand_T(t,x),0,d,epsabs=tol,epsrel=tol,limit=200)
                att,ett=quad(lambda x:self.integrand_TT(t,x),0,d,epsabs=tol,epsrel=tol,limit=200)
            if et>10*tol*max(1,abs(at)) or ett>10*tol*max(1,abs(att)): raise NumericalFailure("Thermal quadrature tolerance failed")
            out["u_res"]=finite(-self.R*t*t*at)
            out["cv_res"]=finite(-self.R*(2*t*at+t*t*att))
            self.last_numeric={"quadrature_T_error":et,"quadrature_TT_error":ett,"quadrature_tolerance":tol}
        if "cv" in out and out["dpdrho"]!=0:
            out["cp"]=out["cv"]+t*out["dpdT"]**2/(d*d*out["dpdrho"])
            out["h"]=out["u"]+out["p"]/d
            mass=self.card.get("molar_mass")
            if mass and out["cv"]!=0:
                w2=(out["dpdrho"]+t*out["dpdT"]**2/(d*d*out["cv"]))/mass
                if w2>=0: out["speed_sound"]=math.sqrt(w2)
        return out

class CoolPropEOS(EOS):
    def __init__(self,card):
        super().__init__(card)
        if self.units!="SI_molar": raise ValueError("CoolProp backend needs SI_molar")
        import CoolProp.CoolProp as CP
        self.CP=CP
        self.fluid=card["fluid"]
        self.backend=card.get("backend","HEOS")
        self.state=CP.AbstractState(self.backend,self.fluid)
    def properties(self,t,d):
        C=self.CP
        self.state.update(C.DmolarT_INPUTS,d,t)
        q=self.state.Q()
        if 0<q<1: raise Unsupported("Bulk two-phase state requires separate coexistence analysis")
        getters={"p":self.state.p,"Z":self.state.compressibility_factor,"u":self.state.umolar,
                 "h":self.state.hmolar,"s":self.state.smolar,"cv":self.state.cvmolar,"cp":self.state.cpmolar,
                 "speed_sound":self.state.speed_sound}
        out={k:finite(f()) for k,f in getters.items()}
        out["dpdrho"]=finite(self.state.first_partial_deriv(C.iP,C.iDmolar,C.iT))
        out["dpdT"]=finite(self.state.first_partial_deriv(C.iP,C.iT,C.iDmolar))
        if out["dpdrho"]!=0: out["kappa_T"]=1/(d*out["dpdrho"])
        return out
    def p(self,t,d): return self.properties(t,d)["p"]
    def derivatives(self,t,d):
        o=self.properties(t,d); return o["dpdrho"],o["dpdT"]
    def ar(self,t,d):
        self.state.update(self.CP.DmolarT_INPUTS,d,t)
        return finite(self.state.alphar())
    def saturation(self,t):
        C=self.CP
        self.state.update(C.QT_INPUTS,0,t)
        p,dl,hl=self.state.p(),self.state.rhomolar(),self.state.hmolar()
        self.state.update(C.QT_INPUTS,1,t)
        dv,hv=self.state.rhomolar(),self.state.hmolar()
        return {"p_sat":finite(p),"rho_l":finite(dl),"rho_v":finite(dv),"latent_heat":finite(hv-hl),"solver":"CoolProp "+self.backend}

def make_eos(card):
    for k in ("id","version","source","parameter_source","unit_system","domain"):
        if k not in card: raise ValueError("Missing model metadata: "+k)
    return CoolPropEOS(card) if card["kind"]=="coolprop" else SymbolicEOS(card)
