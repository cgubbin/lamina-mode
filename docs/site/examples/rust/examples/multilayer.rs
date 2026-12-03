#[path = "support/bragg.rs"]
mod bragg;
use lamina_core::{Constant,CoordinateInput,Coordinates,InPlaneCoordinate,IncidentSide,
    MaterialStack,Polarisation,RealAxisEvaluator,Scatter2,SpectralCoordinate,Stack};
use lamina_units::{Length,LengthUnit,InverseLengthUnit};
use ndarray::arr0;
use num_complex::Complex64;
fn main() -> Result<(),Box<dyn std::error::Error>> {
    let widths: Vec<f64> = (0..8).map(|i| if i%2==0 {1550e-9/8.} else {1550e-9/(4.*1.45)}).collect();
    let waves: Vec<_> = (0..101).map(|i| Length::nanometres(1000.+i as f64*10.)).collect();
    let config = bragg::BraggConfig::alternating(4,[2.,1.45],waves.clone())?;
    let reference = bragg::reference_stack(&config,&widths);
    let air = Constant::new(1.,1.);
    let mut builder = Stack::from_materials(air,air);
    for (i,d) in widths.iter().enumerate() {
        builder=builder.material_layer(Constant::new(config.indices[i].powi(2),1.),Length::new(*d,LengthUnit::Metre));
    }
    let stack: MaterialStack<Complex64> = builder.finalise();
    println!("wavelength_nm,reflectance,transmittance,absorptance");
    for (i,w) in waves.iter().enumerate() {
        let sys=Coordinates::new(SpectralCoordinate::VacuumWavelength(LengthUnit::Nanometre),
          InPlaneCoordinate::ParallelAngularWavenumber(InverseLengthUnit::PerCentimetre));
        let input=CoordinateInput::intrinsic(sys,arr0(w.as_centimetres()*1e7),arr0(0.))?;
        let response=RealAxisEvaluator::new(Scatter2::new()).evaluate(input,&stack,Polarisation::TransverseElectric)?;
        let power=response.power(IncidentSide::Left)?;
        let (r,t,a)=(power.reflectance()[()],power.transmittance()[()],power.absorptance()[()]);
        assert!((r-reference[i][0]).abs()<1e-11 && (t-reference[i][1]).abs()<1e-11);
        assert!(a.abs()<1e-11 && (r+t-1.).abs()<1e-11);
        println!("{},{r},{t},{a}",w.as_centimetres()*1e7);
    }
    Ok(())
}
