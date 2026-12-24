//! Linux process-residency probe for repeated BGEN opens.
//!
//! Run on a compute node with `cargo run --release -p g-genotype --example
//! bgen_index_memory -- /absolute/source.bgen`. RSS includes allocator-retained
//! pages, so eviction need not return its storage to the operating system.
//! The final snapshot includes the descriptors pinning the eviction fixtures.

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use g_genotype::{BGEN_INDEX_CACHE_CAPACITY, BgenReaderCore};

fn report_snapshot(stage: &str) -> std::io::Result<()> {
    let status = fs::read_to_string("/proc/self/status")?;
    let resident_kibibytes = status
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:")?.split_whitespace().next()?.parse::<u64>().ok())
        .ok_or_else(|| std::io::Error::other("Linux process status has no resident-memory value"))?;
    let descriptor_count = fs::read_dir("/proc/self/fd")?.count();
    println!(
        "{{\"stage\":\"{stage}\",\"resident_bytes\":{},\"open_descriptor_count\":{descriptor_count}}}",
        resident_kibibytes * 1024,
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let source_path = PathBuf::from(std::env::args_os().nth(1).ok_or("Pass one BGEN source path")?);
    report_snapshot("before_first_open")?;
    let started_at = Instant::now();
    let reader = BgenReaderCore::open(&source_path)?;
    assert!(reader.verified_index_generation().is_none());
    println!(
        "{{\"stage\":\"first_open\",\"elapsed_seconds\":{},\"variant_count\":{}}}",
        started_at.elapsed().as_secs_f64(),
        reader.variant_count(),
    );
    report_snapshot("first_reader_live")?;
    drop(reader);
    report_snapshot("probation_without_reader")?;

    // Report probation separately; neither the wait nor its fresh promotion
    // parse belongs to cached-reopen timing or retained-index snapshots.
    let probation_started_at = Instant::now();
    std::thread::sleep(Duration::from_secs(2));
    println!("{{\"stage\":\"probation_wait\",\"elapsed_seconds\":{}}}", probation_started_at.elapsed().as_secs_f64());
    let promotion_started_at = Instant::now();
    let generation = BgenReaderCore::open(&source_path)?.verified_index_generation();
    println!("{{\"stage\":\"promotion_parse\",\"elapsed_seconds\":{}}}", promotion_started_at.elapsed().as_secs_f64());
    let Some(generation) = generation else {
        // An oversized index bypasses admission. Reopening it would time full parses.
        report_snapshot("cache_bypassed")?;
        return Ok(());
    };
    report_snapshot("cache_without_reader")?;

    let started_at = Instant::now();
    for _iteration in 0..100 {
        let reader = BgenReaderCore::open(&source_path)?;
        assert_eq!(reader.verified_index_generation(), Some(generation));
        std::hint::black_box(reader);
    }
    println!("{{\"stage\":\"100_reopens\",\"elapsed_seconds\":{}}}", started_at.elapsed().as_secs_f64());
    report_snapshot("after_repeated_opens")?;

    let mut header = [0_u8; 24];
    header[0..4].copy_from_slice(&20_u32.to_le_bytes());
    header[4..8].copy_from_slice(&20_u32.to_le_bytes());
    header[16..20].copy_from_slice(b"bgen");
    header[20..24].copy_from_slice(&(2_u32 << 2).to_le_bytes());
    for slot in 0..BGEN_INDEX_CACHE_CAPACITY {
        let eviction_path =
            std::env::temp_dir().join(format!("g-bgen-index-memory-{}-{slot}.bgen", std::process::id()));
        fs::File::create_new(&eviction_path)?.write_all(&header)?;
        let eviction_result = BgenReaderCore::open(&eviction_path);
        fs::remove_file(&eviction_path)?;
        drop(eviction_result?);
    }
    report_snapshot("after_eviction")?;
    // Verify the miss only after the snapshot to keep the fresh parse out of RSS.
    assert!(BgenReaderCore::open(&source_path)?.verified_index_generation().is_none(), "index eviction failed");
    Ok(())
}
