"""Unified EOS adapters. SI molar quantities; LJ uses R=M=1."""
from pathlib import Path
import sys, math, functools
import numpy as np
from scipy.optimize import root, least_squares, brentq
ROOT=Path(__file__).resolve().parent
sys.path.append(str(ROOT.parent/'platform_v2'))
sys.path.insert(1,str(ROOT.parent/'platform_v3'))
from core import EOS, make_eos, Unsupported, NumericalFailure, expression
from run import card
from paper.legacy_eos import TholLJ,Cubic
import CoolProp.CoolProp as CP
sys.path.insert(0,str(ROOT))
R=8.31446261815324

@functools.lru_cache(None)
def fluid_info(fluid):
    if fluid=='LJ':
        tc,dc,pc=lj_critical()
        return dict(Tc=tc,rhoc=dc,Pc=pc,M=1.,R=1.,omega=-.042286)
    return dict(Tc=CP.PropsSI('Tcrit',fluid),rhoc=CP.PropsSI('rhomolar_critical',fluid),Pc=CP.PropsSI('Pcrit',fluid),M=CP.PropsSI('molar_mass',fluid),R=R,omega=CP.PropsSI('acentric',fluid))

def lj_pressure(t,d):
    a=TholLJ().alphar(d/.31,1.32/t)
    return d*t*(1+d/.31*a[1])

@functools.lru_cache(None)
def lj_critical():
    m=TholLJ()
    def equations(x):
        t,d=x;z=d/.31
        a=m.alphar(z,1.32/t);w=1+2*z*a[1]+z*z*a[2]
        h=1e-5
        def W(q):
            b=m.alphar(q/.31,1.32/t);return 1+2*q/.31*b[1]+(q/.31)**2*b[2]
        return [float(w),float((W(d+h)-W(d-h))/(2*h))]
    fit=root(equations,[1.32,.31])
    if not fit.success or np.max(np.abs(equations(fit.x)))>1e-6:raise NumericalFailure('LJ critical solve failed')
    t,d=map(float,fit.x);return t,d,float(lj_pressure(t,d))

class RK(Cubic):
    def __init__(self,**kw):
        super().__init__('SRK',**kw)
    def _soave(self,tau):
        return np.sqrt(tau),.5/np.sqrt(tau),-.25/tau**1.5

@functools.lru_cache(maxsize=20000)
def ideal(fluid,t):
    if fluid=='LJ':return dict(cv=1.5,u=1.5*t)
    s=CP.AbstractState('HEOS',fluid)
    s.update(CP.DmolarT_INPUTS,1e-8,t)
    return dict(cv=s.cp0molar()-R,u=R*t*s.tau()*s.dalpha0_dTau())

def enrich(o,t,d,gas,mass):
    p,pd,pt=o['p'],o['dpdrho'],o['dpdT']
    o['Z']=p/(gas*t*d)
    if 'u_res' in o:o['h_res']=o['u_res']+p/d-gas*t
    if pd!=0:
        o['kappa_T']=1/(d*pd);o['alpha_p']=pt/(d*pd)
    if 'cv' in o and o['cv']>0 and pd!=0:
        o['cp']=o['cv']+t*pt*pt/(d*d*pd)
        w2=(pd+t*pt*pt/(d*d*o['cv']))/mass
        if w2>=0:o['speed_sound']=math.sqrt(w2);o['speed_sound_squared']=w2
        if o['cp']!=0:o['muJT']=(t*o['alpha_p']-1)/(d*o['cp'])
        o['Grun']=pt/(d*o['cv'])
    o['gamma']=pt
    if 'u' in o:o['h']=o['u']+p/d
    return {k:float(v) for k,v in o.items() if math.isfinite(float(v))}

class Analytic(EOS):
    def __init__(self,name,fluid):
        info=fluid_info(fluid);self.fluid=fluid;self.info=info
        self.R=info['R'];self.mass=info['M'];self.id=name
        self.parameters=dict(info);self.structure={}
        tc,pc,dc=info['Tc'],info['Pc'],info['rhoc']
        if name.startswith('LJ'):
            self.model=TholLJ();lt,ld,lp=lj_critical()
            if fluid=='LJ':ets,volume=1.,1.
            else:
                ets=tc/lt
                volume=lp*self.R*ets/pc if name=='LJ-TcPc' else ld/dc
            self.model.Tr=1.32*ets;self.model.rhor=.31/volume;self.model.R=self.R
            hi=1.7/volume
            self.parameters.update(epsilon_over_k=ets,molar_volume_scale=volume,sigma_m=(volume/6.02214076e23)**(1/3) if fluid!='LJ' else 1,critical_T=lt*ets,critical_rho=ld/volume,critical_p=lp*self.R*ets/volume)
        else:
            kw=dict(Tc=tc,Pc=pc,omega=info['omega'],R=self.R)
            self.model=RK(**kw) if name=='RK' else Cubic(name,**kw)
            hi=.999/(self.model.Ob*self.R*tc/pc)
        self.domain={'T':[tc*.3,tc*10],'rho':[max(dc*1e-10,1e-12),hi]}
        self.card={'molar_mass':self.mass}
    def terms(self,t,d):
        z=np.asarray(d)/self.model.rhor;tau=self.model.Tr/t
        a,ad,add,at,att,adt=self.model.alphar(z,tau)
        return z,tau,a,ad,add,at,att,adt
    def p(self,t,d):
        z,_,_,ad,*_=self.terms(t,d);return float(d*self.R*t*(1+z*ad))
    def ar(self,t,d):return float(self.terms(t,d)[2])
    def derivatives(self,t,d):
        z,tau,a,ad,add,at,att,adt=self.terms(t,d)
        return float(self.R*t*(1+2*z*ad+z*z*add)),float(d*self.R*(1+z*ad-z*tau*adt))
    def properties(self,t,d):
        if not self.inside(t,d):raise Unsupported('outside_domain')
        z,tau,a,ad,add,at,att,adt=self.terms(t,d)
        p=d*self.R*t*(1+z*ad);pd=self.R*t*(1+2*z*ad+z*z*add);pt=d*self.R*(1+z*ad-z*tau*adt)
        ig=ideal(self.fluid,t);ur=self.R*t*tau*at;cvr=-self.R*tau*tau*att
        return enrich(dict(p=p,dpdrho=pd,dpdT=pt,u_res=ur,cv_res=cvr,u=ur+ig['u'],cv=cvr+ig['cv'],mu_res=self.R*t*(a+z*ad)),t,d,self.R,self.mass)
    def tangent(self,t,ds,mu,p):
        ar=self.terms(t,ds)[2]
        return ds*(np.log(ds)+ar)-mu*ds+p/(self.R*t)

class User(EOS):
    def __init__(self,spec,fluid,hybrid=True,compute_structure_diagnostics=True):
        import re,copy
        if spec.get('internal_variables'):raise Unsupported('unsupported_equation: internal variables require an explicit registered solver and implicit derivatives')
        if spec.get('kind')=='helmholtz' and spec.get('alpha_0') and spec.get('cv0_expression'):
            raise ValueError('Conflicting ideal conventions: supply alpha_0 or cv0_expression')
        prepared=copy.deepcopy(spec)
        if prepared.get('real_unit_system','SI_molar')!='SI_molar':raise ValueError('Real-fluid input requires SI_molar units')
        if prepared.get('coordinate')=='molar_volume' and prepared['kind']=='pvt':
            prepared['expression']=re.sub(r'\bv\b','(1/rho)',prepared['expression'])
        required=prepared.get('required_parameters',[])
        limiter=prepared.get('rho_limit_parameter')
        prepared['required_parameters']=[]
        prepared.pop('rho_limit_parameter',None)
        c=card(prepared,fluid)
        for name,formula in prepared.get('parameter_expressions',{}).items():
            c['parameters'][name]=float(expression(formula,{},c['parameters']))
        c['parameters'].update(prepared.get('fluid_parameters',{}).get(fluid,{}))
        if c['kind']=='helmholtz':
            c['T_red']=c['parameters'].get('T_red',c['T_red']);c['rho_red']=c['parameters'].get('rho_red',c['rho_red'])
        if any(k not in c['parameters'] for k in required):raise ValueError('Missing parameters for '+fluid)
        if limiter:c['domain']['rho'][1]=min(c['domain']['rho'][1],.999/c['parameters'][limiter])
        c['compute_structure_diagnostics']=compute_structure_diagnostics
        self.base=make_eos(c);self.id=spec['id'];self.domain=self.base.domain;self.R=self.base.R
        self.card=self.base.card;self.fluid=fluid;self.info=fluid_info(fluid);self.mass=self.info['M'];self.hybrid=hybrid
        self.parameters=self.card['parameters'];self.structure=self.base.structure
        self.cv0_expression=spec.get('cv0_expression')
        self.u0_expression=spec.get('u0_expression')
    def p(self,t,d):return self.base.p(t,d)
    def ar(self,t,d):return self.base.ar(t,d)
    def derivatives(self,t,d):return self.base.derivatives(t,d)
    def properties(self,t,d):
        if not self.inside(t,d):raise Unsupported('outside_domain')
        o=self.base.properties(t,d)
        if self.cv0_expression:
            if 'cv_res' in o:o['cv']=o['cv_res']+float(expression(self.cv0_expression,{'T':t},self.parameters))
            if self.u0_expression and 'u_res' in o:o['u']=o['u_res']+float(expression(self.u0_expression,{'T':t},self.parameters))
        elif self.hybrid:
            ig=ideal(self.fluid,t)
            if 'cv' not in o and 'cv_res' in o:o['cv']=o['cv_res']+ig['cv']
            if 'u' not in o and 'u_res' in o:o['u']=o['u_res']+ig['u']
        try:o['mu_res']=self.R*t*(self.ar(t,d)+o['Z']-1)
        except Unsupported:pass
        return enrich(o,t,d,self.R,self.mass)

def _saturation(model,t,guess):
    lo,hi=model.domain['rho'];dv,dl=guess
    dv=max(lo*10,min(dv,hi*.25));dl=min(dl,hi*.98)
    if not lo<dv<dl<hi:raise NumericalFailure('No initial density interval')
    split=math.sqrt(dv*dl);scale=model.R*t*split
    ds=np.geomspace(lo,hi,240)
    if hasattr(model,'info'):
        center=model.info['rhoc']
        local=np.linspace(.55*center,1.45*center,1025)
        ds=np.unique(np.r_[ds,local[(local>lo)&(local<hi)]])
    if isinstance(model,Analytic):
        z,ta,a,ad,add,*_=model.terms(t,ds);slopes=model.R*t*(1+2*z*ad+z*z*add)
    else:slopes=np.array([model.derivatives(t,d)[0] for d in ds])
    spins=[]
    for i in range(len(ds)-1):
        if slopes[i]*slopes[i+1]<0:spins.append(brentq(lambda d:model.derivatives(t,d)[0],ds[i],ds[i+1]))
    if isinstance(model,Analytic) and model.id=='PR':
        b=model.model.Ob*model.R*model.info['Tc']/model.info['Pc']
        attraction=model.model.Oa*model.R**2*model.info['Tc']**2/model.info['Pc']*model.model._soave(model.info['Tc']/t)[0]
        k=attraction/(model.R*t*b)
        turning=np.roots([1-2*k,-4+2*k,2+2*k,4-2*k,1])
        exact=sorted(float(q.real)/b for q in turning if abs(q.imag)<1e-10 and 0<q.real<1 and lo<q.real/b<hi)
        if len(exact)==2:spins=exact
    if len(spins)<2:raise NumericalFailure('No resolved two-spinodal interval at this temperature')
    vapor_hi=spins[0]*(1-1e-7);liquid_lo=spins[-1]*(1+1e-7)
    dv=min(max(dv,lo*1.01),vapor_hi*.99);dl=max(min(dl,hi*.999),liquid_lo*1.001)
    def residual(x):
        v,l=np.exp(x)
        if isinstance(model,Analytic):
            ds=np.array([v,l]);z,ta,a,ad,*_=model.terms(t,ds);ps=ds*model.R*t*(1+z*ad);mus=np.log(ds)+a+1+z*ad
            return [(ps[0]-ps[1])/scale,mus[0]-mus[1]]
        return [(model.p(t,v)-model.p(t,l))/scale,model.mu_reduced(t,v)-model.mu_reduced(t,l)]
    def jacobian(x):
        v,l=np.exp(x)
        if isinstance(model,Analytic):
            z,ta,a,ad,add,*_=model.terms(t,np.array([v,l]));pd=model.R*t*(1+2*z*ad+z*z*add);pv,pl=pd
        else:pv,pl=[model.derivatives(t,d)[0] for d in [v,l]]
        return [[v*pv/scale,-l*pl/scale],[pv/(model.R*t),-pl/(model.R*t)]]
    fit=least_squares(residual,np.log([dv,dl]),jac=jacobian,bounds=(np.log([lo,liquid_lo]),np.log([vapor_hi,hi])),max_nfev=250,xtol=1e-10,ftol=1e-10,gtol=1e-10)
    # Near criticality the gradient can vanish before the coexistence equations
    # are accurate. Polish the equations themselves, accepting only stable roots.
    polished=root(residual,fit.x,jac=jacobian,tol=1e-11)
    v,l=np.exp(polished.x)
    if lo<v<vapor_hi and liquid_lo<l<hi and max(abs(np.asarray(residual(polished.x))))<max(abs(np.asarray(residual(fit.x)))):
        fit.x=polished.x
    dv,dl=np.exp(fit.x);err=max(abs(np.asarray(residual(fit.x))));p=model.p(t,dv)
    if not fit.success or err>1e-6 or (dl-dv)/dl<1e-4 or p<=0 or min(model.derivatives(t,d)[0] for d in [dv,dl])<=0:raise NumericalFailure('Coexistence residual/stability/gap failed')
    ds=np.geomspace(lo,hi,160);mu=model.mu_reduced(t,dv)
    excess=model.tangent(t,ds,mu,p) if hasattr(model,'tangent') else [d*(math.log(d)+model.ar(t,d))-mu*d+p/(model.R*t) for d in ds]
    if min(excess)<-1e-5*dl:raise NumericalFailure('Common tangent violated')
    result=dict(p_sat=p,rho_v=float(dv),rho_l=float(dl),residual=float(err),pressure_gap=float(model.p(t,dv)-model.p(t,dl)),chemical_potential_gap=float(model.mu_reduced(t,dv)-model.mu_reduced(t,dl)),vapor_slope=float(model.derivatives(t,dv)[0]),liquid_slope=float(model.derivatives(t,dl)[0]),initial_vapor_density=float(guess[0]),initial_liquid_density=float(guess[1]))
    try:result['latent_heat']=model.properties(t,dv)['h']-model.properties(t,dl)['h']
    except (ValueError,KeyError):
        try:result['latent_heat']=model.properties(t,dv)['h_res']-model.properties(t,dl)['h_res']
        except (ValueError,KeyError):pass
    return result

def critical(model):
    tc,dc=model.info['Tc'],model.info['rhoc'];hi=model.domain['rho'][1]
    def residual(x):
        t,d=np.exp(x);h=d*2e-4
        pd=model.derivatives(t,d)[0]
        pdd=(model.derivatives(t,d+h)[0]-model.derivatives(t,d-h)[0])/(2*h)
        return [pd/(model.R*t),pdd*d/(model.R*t)]
    f=least_squares(residual,np.log([tc,min(dc,hi*.5)]),bounds=(np.log([tc*.5,max(dc*.05,model.domain['rho'][0]*2)]),np.log([tc*2,hi*.99])),max_nfev=150,xtol=1e-11,gtol=1e-11,ftol=1e-11)
    t,d=np.exp(f.x);e=max(abs(np.asarray(residual(f.x))))
    if not f.success or e>1e-5:raise NumericalFailure('critical residual failed')
    return dict(Tc=float(t),rhoc=float(d),Pc=model.p(t,d),residual=float(e),search='local critical root; not uniqueness proof')

def models(spec,fluid,hybrid=True):
    return [User(spec,fluid,hybrid)]+[Analytic(n,fluid) for n in ['vdW','RK','SRK','PR','LJ-TcPc','LJ-Tcrhoc']]
# Vectorized density bracketing for analytic backends; bracketed roots are refined individually.
def _analytic_roots(self,t,p,bounds=None,grid=160):
    from scipy.optimize import brentq
    lo,hi=bounds or self.domain['rho'];ds=np.geomspace(lo,hi,max(grid,160))
    z,ta,a,ad,*_=self.terms(t,ds);fs=ds*self.R*t*(1+z*ad)-p;found=[]
    for i in range(len(ds)-1):
        if not np.isfinite(fs[i:i+2]).all() or fs[i]*fs[i+1]>0:continue
        try:
            d=brentq(lambda d:self.p(t,d)-p,ds[i],ds[i+1],xtol=1e-11,rtol=1e-11)
            pd=self.derivatives(t,d)[0]
            if abs(self.p(t,d)-p)<=1e-7*max(abs(p),1) and not any(abs(d-r['rho'])<1e-7*max(d,1) for r in found):found.append(dict(rho=d,dpdrho=pd,mechanically_stable=pd>0))
        except (ValueError,ArithmeticError):pass
    return found
Analytic.roots=_analytic_roots



_LJ_SAT_CACHE={}
def saturation(model,t,guess):
    if isinstance(model,Analytic) and model.id.startswith('LJ'):
        eps=model.parameters['epsilon_over_k'];vol=model.parameters['molar_volume_scale'];ts=round(t/eps,10)
        if ts not in _LJ_SAT_CACHE:
            try:_LJ_SAT_CACHE[ts]=_saturation(Analytic('LJ-TcPc','LJ'),ts,(max(.0001,.08*(ts/1.32)**8),min(1.1,.31+.6*max(1-ts/1.32,.0001)**.33)))
            except Exception as e:_LJ_SAT_CACHE[ts]=e
        co=_LJ_SAT_CACHE[ts]
        if isinstance(co,Exception):raise co
        return {k:v*(model.R*eps/vol if k=='p_sat' else 1/vol if k in ['rho_l','rho_v'] else model.R*eps if k=='latent_heat' else 1) for k,v in co.items()}
    return _saturation(model,t,guess)
