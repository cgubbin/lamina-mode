//! Thin-film design objective/gradient runner for an external optimiser.
use lamina_core::{AnalyticalMaterialHandle, AnalyticalMaterialRegion, AnalyticalTensorMaterialHandle,
    AnalyticalTensorStack, Channel, Constant, Constitutive, CoordinateInput, Coordinates,
    FiniteLayerIndex, InPlaneCoordinate, IncidentSide, Parameter, ProjectJonesAmplitudes,
    RealAxisEvaluator, Rotation, Scatter4, SpectralCoordinate, Stack, Transfer4};
use lamina_materials::PrincipalAxes;
use lamina_core::ScalarAlgebra;
use lamina_units::{Length,LengthUnit,InverseLengthUnit};
use ndarray::arr0;
use num_complex::Complex64 as C;

fn region(model: &str, layer: usize) -> AnalyticalMaterialRegion<C> {
    if layer%2 == 1 {
        return AnalyticalMaterialHandle::new(Constant::dielectric(1.45f64.powi(2))).into();
    }
    if model == "isotropic" {
        return AnalyticalMaterialHandle::new(Constant::dielectric(2.1f64.powi(2))).into();
    }
    let tensor = PrincipalAxes::uniaxial(Constant::dielectric(2.0f64.powi(2)),
                                        Constant::dielectric(2.3f64.powi(2)));
    Constitutive::oriented(AnalyticalTensorMaterialHandle::new(tensor),
        Rotation::from_optic_axis(std::f64::consts::PI/3.,
            if layer%4 == 0 {std::f64::consts::PI/4.} else {-std::f64::consts::PI/4.}))
}
fn stack(model: &str,n:usize,m:usize,x:&[f64]) -> AnalyticalTensorStack<C> {
    let air: AnalyticalMaterialRegion<C> = AnalyticalMaterialHandle::new(Constant::vacuum()).into();
    let mut builder = Stack::builder(air.clone(),air);
    for i in 0..n {
        let nominal = 1550./(4.*if i%2 == 0 {2.1} else {1.45});
        builder=builder.layer(region(model,i),Length::nanometres(nominal+10.*x[i%m]));
    }
    builder.finalise()
}
fn input(w:f64) -> CoordinateInput<f64,ndarray::Ix0> {
    CoordinateInput::intrinsic(Coordinates::new(
      SpectralCoordinate::VacuumWavelength(LengthUnit::Nanometre),
      InPlaneCoordinate::ParallelAngularWavenumber(InverseLengthUnit::PerCentimetre)),arr0(w),arr0(0.)).unwrap()
}
fn evaluate(model:&str,n:usize,m:usize,x:&[f64],transfer:bool) -> Result<(f64,Vec<f64>,Vec<[f64;2]>),Box<dyn std::error::Error>> {
    let s=stack(model,n,m,x);
    let waves=[1200.,1325.,1450.,1550.,1650.,1775.,1900.];
    // Pass regions at both sides, stop region 1450..1650 nm; uniform MSE weight.
    let targets=waves.map(|w:f64| (-((w-1550.)/180.).powi(8)).exp());
    let mut grad=vec![0.;m];let mut objective=0.;let mut spectra=vec![];
    for (w,target) in waves.iter().zip(targets) {
        let mut vals=[0.;2];
        for layer in 0..n {
            macro_rules! sample {($solver:expr)=>{{
                let response=RealAxisEvaluator::new($solver).evaluate_first(input(*w),&s,Channel::Coupled,
                    Parameter::LayerThickness(FiniteLayerIndex::new(layer)))?;
                let (solution,_)=response.into_parts();
                let jones=solution.entries().project_jones_amplitudes(solution.context(),IncidentSide::Left);
                let mut powers=[0.;2];let mut rates=[0.;2];
                for row in 0..2 {for column in 0..2 {
                    for (kind,j) in [jones.reflection(row,column).unwrap(),jones.transmission(row,column).unwrap()].iter().enumerate(){
                        let value=j.value()[()];let rate=j.first()[()];
                        powers[kind]+=0.5*value.norm_sqr();
                        rates[kind]+=(value.conj()*rate).re;
                    }
                }}
                (powers,rates)
            }}}
            let (powers,rates)=if transfer {sample!(Transfer4::new())} else {sample!(Scatter4::new())};
            assert!((powers[0]+powers[1]-1.).abs()<1e-8);
            vals=powers;
            grad[layer%m]+=2.*(powers[0]-target)*rates[0]*10./waves.len() as f64;
        }
        objective+=(vals[0]-target).powi(2)/waves.len() as f64;
        spectra.push(vals);
    }
    Ok((objective,grad,spectra))
}
fn main()->Result<(),Box<dyn std::error::Error>> {
    let args:Vec<_>=std::env::args().skip(1).collect();
    if args.first().map(String::as_str)==Some("check") {
        for model in ["isotropic","anisotropic"] {
            let n=8;let m=4;let x=[0.2,-0.3,0.1,0.4];
            let (value,g,s)=evaluate(model,n,m,&x,false)?;
            let (tv,tg,_)=evaluate(model,n,m,&x,true)?;
            assert!((tv-value).abs()<1e-10);
            for i in 0..m {assert!((tg[i]-g[i]).abs()<1e-9);}
            let mut a=x;let mut b=x;let direction=[0.3,-0.4,0.5,-0.2];let h=1e-3;
            for i in 0..m {a[i]+=h*direction[i];b[i]-=h*direction[i];}
            let fd=(evaluate(model,n,m,&a,false)?.0-evaluate(model,n,m,&b,false)?.0)/(2.*h);
            let exact:f64=g.iter().zip(direction).map(|(a,b)|a*b).sum();
            assert!((fd-exact).abs()<1e-7, "{model}: {fd} vs {exact}");
            let free:Vec<_>=(0..n).map(|i|x[i%m]).collect();
            let (fv,fg,_)=evaluate(model,n,n,&free,false)?;
            assert!((fv-value).abs()<1e-12);
            for i in 0..m {assert!((fg.iter().enumerate().filter(|(j,_)|j%m==i).map(|(_,v)|*v).sum::<f64>()-g[i]).abs()<1e-12);}
            println!("{model}: objective={value}, directional defect={}, shared-gradient checks pass; spectrum={s:?}",(fd-exact).abs());
        }
        return Ok(());
    }
    if args.first().map(String::as_str)==Some("spectrum") {
        let model=&args[1];let n=args[2].parse()?;let m=args[3].parse()?;
        let x:Vec<f64>=args[4..].iter().map(|x|x.parse().unwrap()).collect();
        assert_eq!(m,x.len());let s=stack(model,n,m,&x);
        println!("wavelength_nm,reflectance,transmittance,cross_transmittance");
        for i in 0..141 {
            let w=1200.+5.*i as f64;
            let result=RealAxisEvaluator::new(Scatter4::new()).evaluate(input(w),&s,Channel::Coupled)?;
            let (solution,_)=result.into_parts();
            let j=solution.entries().project_jones_amplitudes(solution.context(),IncidentSide::Left);
            let mut r=0.;let mut t=0.;let mut cross=0.;
            for row in 0..2 {for col in 0..2 {
                r+=0.5*j.reflection(row,col).unwrap().value()[()].norm_sqr();
                let v=0.5*j.transmission(row,col).unwrap().value()[()].norm_sqr();
                t+=v;if row!=col {cross+=v;}
            }}
            assert!((r+t-1.).abs()<1e-8);
            println!("{w},{r},{t},{cross}");
        }
        return Ok(());
    }
    let model=&args[0];assert!(matches!(model.as_str(),"isotropic"|"anisotropic"));
    let n=args[1].parse()?;let m=args[2].parse()?;assert!(m>0 && n%m==0);
    let x:Vec<f64>=args[3..].iter().map(|x|x.parse().unwrap()).collect();assert_eq!(m,x.len());
    let (value,grad,spectra)=evaluate(model,n,m,&x,false)?;
    print!("{value}");for g in grad {print!(" {g}");}for p in spectra {print!(" {} {}",p[0],p[1]);}println!();
    Ok(())
}
