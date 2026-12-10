"""Independent analytic vdW and ideal-gas benchmarks for actual native operators."""
import math,unittest
from models import User,fluid_info,R,saturation
from handoff import predict,outcome
from capabilities import assess


def pvt(closed=True,ideal=True):
    spec=dict(id='analytic_vdw_benchmark',kind='pvt',version='1',source='analytic test fixture',parameter_source='fixed SI test constants',
              parameters={'a':.14,'b':3.2e-5},expression='R*T*rho/(1-b*rho)-a*rho**2',
              required_parameters=['a','b'],rho_limit_parameter='b',domain={'T':[1.,5000.],'rho':[1e-10,31000.]})
    if closed:spec['residual_expression']='-log(1-b*rho)-a*rho/(R*T)'
    if ideal:spec.update(cv0_expression='1.5*R',u0_expression='1.5*R*T')
    return spec


class CapabilityTests(unittest.TestCase):
    def test_analytic_pressure_derivatives_caloric_and_sound(self):
        model=User(pvt(),'Argon',hybrid=False,compute_structure_diagnostics=False)
        for t,rho in [(300.,100.),(180.,8000.)]:
            a,b=.14,3.2e-5
            pressure=R*t*rho/(1-b*rho)-a*rho*rho
            pd=R*t/(1-b*rho)**2-2*a*rho
            pt=R*rho/(1-b*rho)
            cv=1.5*R
            cp=cv+t*pt*pt/(rho*rho*pd)
            sound=math.sqrt((pd+t*pt*pt/(rho*rho*cv))/fluid_info('Argon')['M'])
            values=model.properties(t,rho)
            for name,expected in [('p',pressure),('dpdrho',pd),('dpdT',pt),('cv',cv),('cp',cp),('speed_sound',sound)]:
                self.assertAlmostEqual(values[name]/expected,1.,places=10)
    def test_ideal_gas_limit_and_actual_cv0_operator(self):
        spec=pvt();spec['parameters']['a']=0.;spec['parameters']['b']=0.;spec.pop('rho_limit_parameter')
        model=User(spec,'Argon',hybrid=False,compute_structure_diagnostics=False)
        row=dict(T=300.,rho_input=20.,fluid='Argon',property='speed_sound',phase='Gas')
        expected=math.sqrt((5/3)*R*300/fluid_info('Argon')['M'])
        self.assertAlmostEqual(predict(model,row)/expected,1.,places=11)
        self.assertAlmostEqual(model.properties(300,20)['cp'],2.5*R,places=10)
    def test_pressure_only_keeps_pressure_and_rejects_caloric(self):
        data=assess(pvt(False,False),['Argon'],['p','rho_mass','cv','speed_sound','p_sat'],hybrid=False)
        rows={r['property']:r for r in data['capabilities']}
        self.assertEqual(rows['p']['native_probe']['status'],'executed')
        self.assertEqual(rows['rho_mass']['native_probe']['status'],'executed')
        for name in ['cv','speed_sound','p_sat']:self.assertEqual(rows[name]['status'],'unsupported_property')
    def test_b2_operator_matches_analytic_limit(self):
        spec=pvt();spec['virial_b2_expression']='b-a/(R*T)'
        model=User(spec,'Argon',hybrid=False,compute_structure_diagnostics=False)
        model.virial_b2_expression=spec['virial_b2_expression']
        for t in [100.,300.,1000.]:
            b2=predict(model,dict(T=t,property='B2',fluid='Argon'))
            self.assertAlmostEqual(b2,3.2e-5-.14/(R*t),places=14)
    def test_helmholtz_alpha0_is_actually_used(self):
        spec=dict(id='ideal_helmholtz',kind='helmholtz',alpha_r='0',alpha_0='log(delta)+2*log(tau)',parameters={},source='analytic test',parameter_source='ideal gas',version='1')
        model=User(spec,'Argon',hybrid=False,compute_structure_diagnostics=False)
        self.assertAlmostEqual(model.properties(300,10)['cv'],2*R,places=10)
    def test_internal_variables_and_outside_domain(self):
        spec=pvt();spec['internal_variables']=['association_fraction']
        self.assertEqual(assess(spec,['Argon'],['p'])['capabilities'][0]['status'],'unsupported_equation')
        model=User(pvt(),'Argon',hybrid=False,compute_structure_diagnostics=False)
        self.assertFalse(model.inside(6000.,10.))
        with self.assertRaises(ValueError):model.properties(6000.,10.)
        with self.assertRaisesRegex(ValueError,'outside_domain'):
            predict(model,dict(T=6000.,rho_input=10.,property='p',fluid='Argon'))
    def test_coexistence_at_analytic_vdw_critical_scaling(self):
        model=User(pvt(),'Argon',hybrid=False,compute_structure_diagnostics=False)
        tc=8*.14/(27*R*3.2e-5);dc=1/(3*3.2e-5)
        t=.8*tc
        result=saturation(model,t,(.1*dc,2*dc))
        v,l=result['rho_v'],result['rho_l']
        # Maxwell's equal-area integral has this independent closed form for vdW.
        vv,vl=1/v,1/l
        area=R*t*math.log((vv-3.2e-5)/(vl-3.2e-5))+.14*(1/vv-1/vl)-result['p_sat']*(vv-vl)
        self.assertLess(abs(area)/(R*t),1e-9)
        self.assertGreater(model.derivatives(t,v)[0],0)
        self.assertGreater(model.derivatives(t,l)[0],0)

if __name__=='__main__':unittest.main(verbosity=2)
