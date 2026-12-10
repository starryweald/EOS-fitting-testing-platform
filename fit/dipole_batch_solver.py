"""Dimensionless PR plus dipole Helmholtz EOS, vectorized over independent states."""
import numpy as np

R = 8.31446261815324
S = np.sqrt(2.)
HI = 1-1e-12

def pressure(t,a,h,x):
    return t*x/(1-x)-a*x*x/(1+2*x-x*x)+h/t*x**3*(2+x)/(1+x)**2

def slope(t,a,h,x):
    return t/(1-x)**2-2*a*x*(1+x)/(1+2*x-x*x)**2+2*h/t*x*x*(3+3*x+x*x)/(1+x)**3

def potential(t,a,h,x,y):
    L = np.log1p(2*S*x/(1+(1-S)*x))/(2*S)
    return np.log(x)-np.log1p(-x)-a/t*L+h/t**2*x*x/(1+x)+y/(t*x)

def spin(t,a,h):
    # Bracket stationary points; a missing van der Waals loop is reported for coexistence.
    grid=np.unique(np.r_[np.linspace(0,1,89), .2530766, HI])[:-1]
    signs=slope(t[:,None],a[:,None],h[:,None],grid)<0
    start=np.argmax(signs,axis=1)
    stop=len(grid)-1-np.argmax(signs[:,::-1],axis=1)
    multiple=np.sum(np.diff(signs.astype(int),axis=1)==1,axis=1)>1
    loop=signs.any(axis=1)
    def refine(l,r,descending):
        for _ in range(32):
            m=(l+r)/2
            left=(slope(t,a,h,m)>0)==descending
            l,r=np.where(left,m,l),np.where(left,r,m)
        return (l+r)/2
    left=refine(grid[np.maximum(start-1,0)],grid[start],True)
    right=refine(grid[stop],grid[np.minimum(stop+1,len(grid)-1)],False)
    return np.where(loop,left,HI),np.where(loop,right,0),loop,multiple

def root_x(t,a,h,y,lo,hi):
    # Safeguarded Newton in density with a residual check; ideal estimate resolves dilute roots.
    x=np.clip(y/t,lo,hi)
    for _ in range(56):
        f=pressure(t,a,h,x)-y
        done=np.abs(f)<2e-13*np.maximum.reduce([np.abs(t*x/(1-x)),y,np.full_like(x,1e-100)])
        if done.all(): break
        lo,hi=np.where(f<0,x,lo),np.where(f>=0,x,hi)
        trial=x-f/slope(t,a,h,x)
        x=np.where(done,x,np.where((trial>lo)&(trial<hi),trial,(lo+hi)/2))
    return x

def density(t,a,h,y,phase):
    l,r,loop,complex_loop=spin(t,a,h)
    gas_ok=(~loop)|(y<=pressure(t,a,h,l))
    liq_ok=loop&(y>=pressure(t,a,h,r))
    gas=root_x(t,a,h,y,np.zeros_like(t),l)
    liq=root_x(t,a,h,y,r,np.full_like(t,HI))
    choose_liq=liq_ok&(~gas_ok|(phase=="Liquid")|
              ((phase!="Gas")&(phase!="Vapor")&(potential(t,a,h,liq,y)<potential(t,a,h,gas,y))))
    x=np.where(choose_liq,liq,gas)
    good=(gas_ok|liq_ok)&~complex_loop&(slope(t,a,h,x)>0)&(np.abs(pressure(t,a,h,x)-y)<1e-8*np.maximum(t*x/(1-x),y))
    return np.where(good,x,np.nan)

def saturation(t,a,h):
    l,r,loop,multiple=spin(t,a,h)
    ymax=pressure(t,a,h,l)
    ymin=pressure(t,a,h,r)
    low=np.log(np.maximum(ymin,1e-90))
    high=np.log(np.maximum(ymax,1e-90))
    u=np.clip(np.log(.0778)+6*(1-1/t),low,high)
    for _ in range(55):
        y=np.exp(u)
        g=root_x(t,a,h,y,np.zeros_like(t),l)
        b=root_x(t,a,h,y,r,np.full_like(t,HI))
        gap=potential(t,a,h,b,y)-potential(t,a,h,g,y)
        done=np.abs(gap)<1e-9
        valid=loop&~multiple&(high>=low)
        if (done|~valid).all():break
        low,high=np.where(gap>0,u,low),np.where(gap<0,u,high)
        trial=u-gap/(y/t*(1/b-1/g))
        u=np.where(done,u,np.where((trial>low)&(trial<high),trial,(low+high)/2))
    ok=loop&~multiple&done&(b-g>1e-6)&(slope(t,a,h,b)>0)&(slope(t,a,h,g)>0)
    for x in (b,g):
        ok &= np.abs(pressure(t,a,h,x)-y)<1e-8*np.maximum(t*x/(1-x),y)
    return np.where(ok,y,np.nan),np.where(ok,b,np.nan)

def predict(d,lam,*,capture_pressure=False):
    t=d.t.to_numpy(); k=d.k.to_numpy(); h=lam*d.q2.to_numpy()
    b=d.b.to_numpy(); tc=d.tc.to_numpy(); M=d.M.to_numpy()
    s=1+k*(1-np.sqrt(t)); A=.457235529/.077796074
    a=A*s*s
    prop=d.property.to_numpy(); phase=d.phase.to_numpy()
    sat=np.isin(prop,["p_sat","rho_sat_l","rho_sat_l_molar"])
    p=d.p_input.to_numpy(); x=b*d.rho_input.to_numpy()
    solve=~sat&~np.isfinite(x)
    x[solve]=density(t[solve],a[solve],h[solve],p[solve]*b[solve]/(R*tc[solve]),phase[solve])
    y=pressure(t,a,h,x); L=np.log1p(2*S*x/(1+(1-S)*x))/(2*S)
    cv=d.cv0.to_numpy()+R*A*k*(1+k)/(2*np.sqrt(t))*L-2*R*h/t**2*x*x/(1+x)
    yx=slope(t,a,h,x)
    yt=x/(1-x)+A*k*s/np.sqrt(t)*x*x/(1+2*x-x*x)-h/t**2*x**3*(2+x)/(1+x)**2
    cp=cv+R*t*(yt/x)**2/yx
    sound=np.sqrt(R*tc/M*(yx+R*t*(yt/x)**2/cv))
    result=np.select([prop=="rho_mass",prop=="rho_molar",prop=="p",prop=="cv",prop=="cp",prop=="speed_sound"],
                     [M*x/b,x/b,y*R*tc/b,cv,cp,sound],default=np.nan)
    thermal=np.isin(prop,["cv","cp","speed_sound"])
    result[thermal&((cv<=0)|(yx<=0))]=np.nan
    if sat.any():
        # Duplicate temperatures from many sources share a single equilibrium calculation.
        args,inv=np.unique(np.column_stack([t[sat],a[sat],h[sat]]),axis=0,return_inverse=True)
        ps,xl=saturation(*args.T)
        result[sat]=np.where(prop[sat]=="p_sat",ps[inv]*R*tc[sat]/b[sat],
                    xl[inv]/b[sat]*np.where(prop[sat]=="rho_sat_l",M[sat],1))
    accepted = np.where((s>0)&(result>0)&(np.isnan(x)|((x>0)&(x<1))),result,np.nan)
    if capture_pressure:
        direct_pressure = (prop=="p") & np.isfinite(d.rho_input.to_numpy()) & (s>0) & (x>0) & (x<1)
        return accepted, np.where(direct_pressure, result, np.nan)
    return accepted
