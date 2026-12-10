from pathlib import Path
p=Path(__file__).parent/'models.py';s=p.read_text(encoding='utf-8')
s=s.replace('def saturation(model,t,guess):','def _saturation(model,t,guess):')
s=s.replace("v,l=np.exp(x)\n        return [(model.p(t,v)-model.p(t,l))/scale,model.mu_reduced(t,v)-model.mu_reduced(t,l)]", """v,l=np.exp(x)
        if isinstance(model,Analytic):
            ds=np.array([v,l]);z,ta,a,ad,*_=model.terms(t,ds);ps=ds*model.R*t*(1+z*ad);mus=np.log(ds)+a+1+z*ad
            return [(ps[0]-ps[1])/scale,mus[0]-mus[1]]
        return [(model.p(t,v)-model.p(t,l))/scale,model.mu_reduced(t,v)-model.mu_reduced(t,l)]
    def jacobian(x):
        v,l=np.exp(x)
        if isinstance(model,Analytic):
            z,ta,a,ad,add,*_=model.terms(t,np.array([v,l]));pd=model.R*t*(1+2*z*ad+z*z*add);pv,pl=pd
        else:pv,pl=[model.derivatives(t,d)[0] for d in [v,l]]
        return [[v*pv/scale,-l*pl/scale],[pv/(model.R*t),-pl/(model.R*t)]]""")
s=s.replace('fit=least_squares(residual,np.log([dv,dl]),bounds=', 'fit=least_squares(residual,np.log([dv,dl]),jac=jacobian,bounds=')
s+='''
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
'''
p.write_text(s,encoding='utf-8')
