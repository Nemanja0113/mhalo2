//! Example demonstrating GPU-accelerated proof generation with optimizations
//! 
//! This example shows how to use the optimized GPU acceleration features
//! to improve create_proof() performance.

use halo2_proofs::{
    circuit::SimpleFloorPlanner,
    plonk::{keygen_pk, keygen_vk, create_proof},
    poly::kzg::{
        commitment::{KZGCommitmentScheme, ParamsKZG},
        multiopen::ProverSHPLONK,
    },
    transcript::{Blake2bWrite, Challenge255, TranscriptWriterBuffer},
};
use halo2curves::bn256::Bn256;
use rand_core::OsRng;

#[cfg(feature = "gpu-accelerated")]
use halo2_proofs::icicle;

#[derive(Clone, Copy)]
struct MyCircuit;

impl<F: ff::Field> halo2_proofs::plonk::Circuit<F> for MyCircuit {
    type Config = ();
    type FloorPlanner = SimpleFloorPlanner;
    #[cfg(feature = "circuit-params")]
    type Params = ();

    fn without_witnesses(&self) -> Self {
        *self
    }

    fn configure(_meta: &mut halo2_proofs::plonk::ConstraintSystem<F>) -> Self::Config {}

    fn synthesize(
        &self,
        _config: Self::Config,
        _layouter: impl halo2_proofs::circuit::Layouter<F>,
    ) -> Result<(), halo2_proofs::plonk::Error> {
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize GPU acceleration for optimal performance
    #[cfg(feature = "gpu-accelerated")]
    {
        println!("Initializing GPU acceleration...");
        icicle::initialize_gpu_acceleration("CUDA")?;
        println!("GPU acceleration initialized successfully!");
        
        // Verify initialization
        if icicle::is_gpu_initialized() {
            println!("✓ GPU acceleration is ready");
        } else {
            println!("⚠ GPU acceleration not properly initialized");
        }
        
        // Show initial memory pool stats
        let (small, medium, large) = icicle::get_memory_pool_stats();
        println!("📈 Memory pool status: Small={}, Medium={}, Large={}", small, medium, large);
    }

    // Setup parameters
    let params: ParamsKZG<Bn256> = ParamsKZG::setup(20, OsRng);
    let vk = keygen_vk(&params, &MyCircuit)?;
    let pk = keygen_pk(&params, vk, &MyCircuit)?;

    // Create proof with GPU acceleration
    let mut transcript = Blake2bWrite::<_, _, Challenge255<_>>::init(vec![]);
    
    println!("Creating proof with optimized GPU acceleration...");
    let start = std::time::Instant::now();
    
    create_proof::<KZGCommitmentScheme<_>, ProverSHPLONK<_>, _, _, _, _>(
        &params,
        &pk,
        &[MyCircuit],
        &[&[]],
        OsRng,
        &mut transcript,
    )?;
    
    let elapsed = start.elapsed();
    println!("Proof created successfully in {:?}", elapsed);
    
    #[cfg(feature = "gpu-accelerated")]
    {
        println!("GPU acceleration optimizations applied:");
        println!("- Optimized stream creation (centralized and efficient)");
        println!("- GPU memory pool for efficient allocation/deallocation");
        println!("- Batch GPU operations for better utilization");
        println!("- Optimized memory allocation patterns");
        
        // Show final memory pool stats
        let (small, medium, large) = icicle::get_memory_pool_stats();
        println!("📈 Final memory pool status: Small={}, Medium={}, Large={}", small, medium, large);
    }

    Ok(())
}
