//! Hardware detection for RusLlama (CPU-first, GPU slot reserved).

use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::{Arc, Barrier};
use std::time::Instant;
use sysinfo::{Disks, System};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpuInfo {
    pub brand: String,
    pub arch: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    /// SIMD / ISA features relevant to inference (e.g. avx2, fma, neon).
    pub features: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryInfo {
    pub total_gb: f64,
    pub available_gb: f64,
    /// Measured (or cached) sustained read bandwidth in GB/s.
    pub bandwidth_gbps: f64,
    pub bandwidth_measured: bool,
}

/// Reserved for the GPU phase. Always `None` for now.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuInfo {
    pub name: String,
    pub vram_gb: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub os: String,
    pub cpu: CpuInfo,
    pub memory: MemoryInfo,
    pub free_disk_gb: f64,
    pub gpu: Option<GpuInfo>,
    /// Multiplier applied to estimated tok/s, learned by `rusllama bench --calibrate`.
    #[serde(default = "one")]
    pub speed_calibration: f64,
}

fn one() -> f64 {
    1.0
}

impl CpuInfo {
    pub fn has(&self, feature: &str) -> bool {
        self.features.iter().any(|f| f == feature)
    }
}

const GB: f64 = 1024.0 * 1024.0 * 1024.0;

impl HardwareProfile {
    /// Detect hardware. Bandwidth is read from cache unless `refresh_bench` is set.
    pub fn detect(refresh_bench: bool) -> Self {
        let mut sys = System::new_all();
        sys.refresh_all();

        let logical = sys.cpus().len().max(1);
        let physical = sys.physical_core_count().unwrap_or(logical).max(1);
        let brand = sys
            .cpus()
            .first()
            .map(|c| c.brand().trim().to_string())
            .unwrap_or_else(|| "unknown".into());

        let cpu = CpuInfo {
            brand,
            arch: std::env::consts::ARCH.to_string(),
            physical_cores: physical,
            logical_cores: logical,
            features: detect_features(),
        };

        let total_gb = sys.total_memory() as f64 / GB;
        let available_gb = sys.available_memory() as f64 / GB;
        // sysinfo reports only *free* pages on macOS, ignoring inactive/cached
        // memory the OS reclaims instantly, so ask vm_stat instead.
        #[cfg(target_os = "macos")]
        let available_gb = macos_available_gb()
            .map(|v| v.max(available_gb))
            .unwrap_or(available_gb);

        let (bandwidth_gbps, measured) = bandwidth(physical, available_gb, refresh_bench);

        HardwareProfile {
            os: format!(
                "{} {}",
                match System::name() {
                    Some(n) if n == "Darwin" => "macOS".to_string(),
                    Some(n) => n,
                    None => std::env::consts::OS.to_string(),
                },
                System::os_version().unwrap_or_default()
            )
            .trim()
            .to_string(),
            cpu,
            memory: MemoryInfo {
                total_gb,
                available_gb,
                bandwidth_gbps,
                bandwidth_measured: measured,
            },
            free_disk_gb: free_disk_gb(),
            gpu: None,
            speed_calibration: load_calibration().unwrap_or(1.0),
        }
    }
}

// ---------- CPU features ----------

#[cfg(target_arch = "x86_64")]
fn detect_features() -> Vec<String> {
    let mut v = Vec::new();
    macro_rules! chk {
        ($($f:tt),* $(,)?) => {
            $( if std::arch::is_x86_feature_detected!($f) { v.push($f.to_string()); } )*
        };
    }
    chk!("sse4.2", "avx", "avx2", "fma", "f16c", "bmi2", "avx512f");
    v
}

#[cfg(target_arch = "aarch64")]
fn detect_features() -> Vec<String> {
    let mut v = vec!["neon".to_string()]; // mandatory on aarch64
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        v.push("dotprod".into());
    }
    v
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn detect_features() -> Vec<String> {
    Vec::new()
}

// ---------- Disk ----------

fn free_disk_gb() -> f64 {
    let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("/"));
    let disks = Disks::new_with_refreshed_list();
    disks
        .iter()
        .filter(|d| home.starts_with(d.mount_point()))
        .max_by_key(|d| d.mount_point().as_os_str().len())
        .or_else(|| disks.iter().next())
        .map(|d| d.available_space() as f64 / GB)
        .unwrap_or(0.0)
}

// ---------- Memory bandwidth micro-benchmark ----------

fn cache_path() -> Option<PathBuf> {
    dirs::cache_dir().map(|d| d.join("rusllama").join("bandwidth.json"))
}

#[derive(Serialize, Deserialize)]
struct BandwidthCache {
    bandwidth_gbps: f64,
    threads: usize,
}

fn bandwidth(threads: usize, available_gb: f64, refresh: bool) -> (f64, bool) {
    // Manual override (GB/s), handy for "what if" runs and testing.
    if let Some(v) = std::env::var("RUSLLAMA_BANDWIDTH").ok().and_then(|v| v.parse::<f64>().ok()) {
        if v > 0.0 {
            return (v, true);
        }
    }
    if !refresh {
        if let Some(c) = load_cache(threads) {
            return (c, true);
        }
    }
    match measure_bandwidth(threads, available_gb) {
        Some(bw) => {
            save_cache(bw, threads);
            (bw, true)
        }
        None => (20.0, false), // conservative fallback (dual-channel DDR4-ish)
    }
}

fn load_cache(threads: usize) -> Option<f64> {
    let s = std::fs::read_to_string(cache_path()?).ok()?;
    let c: BandwidthCache = serde_json::from_str(&s).ok()?;
    (c.threads == threads && c.bandwidth_gbps > 0.0).then_some(c.bandwidth_gbps)
}

fn save_cache(bw: f64, threads: usize) {
    if let Some(p) = cache_path() {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(s) = serde_json::to_string(&BandwidthCache {
            bandwidth_gbps: bw,
            threads,
        }) {
            let _ = std::fs::write(p, s);
        }
    }
}

/// Multi-threaded sequential-read benchmark over buffers much larger than cache.
/// Token generation on CPU is dominated by streaming weights from RAM, so a
/// read-only sweep is the right proxy.
pub fn measure_bandwidth(threads: usize, available_gb: f64) -> Option<f64> {
    let threads = threads.clamp(1, 16);
    // Keep the footprint modest: ≤ 64 MB/thread and ≤ 25% of available RAM.
    let budget = (available_gb * 0.25 * GB) as usize;
    let per_thread = (64usize << 20).min(budget / threads);
    if per_thread < (8 << 20) {
        return None;
    }
    let words = per_thread / 8;
    let passes = 6usize;
    let barrier = Arc::new(Barrier::new(threads));

    let handles: Vec<_> = (0..threads)
        .map(|_| {
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                let buf = vec![1u64; words];
                // warm-up pass (page-faults, TLB)
                let mut acc = buf.iter().fold(0u64, |a, &x| a.wrapping_add(x));
                barrier.wait();
                let t = Instant::now();
                for _ in 0..passes {
                    acc = acc.wrapping_add(buf.iter().fold(0u64, |a, &x| a.wrapping_add(x)));
                }
                let secs = t.elapsed().as_secs_f64();
                std::hint::black_box(acc);
                secs
            })
        })
        .collect();

    let mut slowest = 0f64;
    for h in handles {
        slowest = slowest.max(h.join().ok()?);
    }
    if slowest <= 0.0 {
        return None;
    }
    let bytes = (threads * per_thread * passes) as f64;
    Some(bytes / slowest / 1e9)
}


// ---------- macOS available memory ----------

#[cfg(target_os = "macos")]
fn macos_available_gb() -> Option<f64> {
    let out = std::process::Command::new("vm_stat").output().ok()?;
    parse_vm_stat(&String::from_utf8_lossy(&out.stdout))
}

/// Available ≈ free + inactive + speculative pages (what the OS can hand out
/// without swapping). Pure function so it can be unit-tested on any platform.
#[allow(dead_code)]
fn parse_vm_stat(text: &str) -> Option<f64> {
    let mut page_size = 4096f64;
    let (mut free, mut inactive, mut spec) = (0f64, 0f64, 0f64);
    let mut seen = false;
    for line in text.lines() {
        if let Some(i) = line.find("page size of ") {
            let n: String = line[i + 13..].chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(v) = n.parse::<f64>() {
                page_size = v;
            }
            continue;
        }
        let Some((key, val)) = line.split_once(':') else { continue };
        let v: f64 = match val.trim().trim_end_matches('.').parse() {
            Ok(v) => v,
            Err(_) => continue,
        };
        match key.trim() {
            "Pages free" => { free = v; seen = true; }
            "Pages inactive" => inactive = v,
            "Pages speculative" => spec = v,
            _ => {}
        }
    }
    seen.then(|| (free + inactive + spec) * page_size / GB)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibration_round_trip() {
        let dir = std::env::temp_dir().join(format!("rusllama-test-{}", std::process::id()));
        std::env::set_var("XDG_CACHE_HOME", &dir);
        std::env::set_var("HOME", &dir); // macOS uses $HOME/Library/Caches
        clear_calibration();
        assert_eq!(load_calibration(), None);
        save_calibration(0.62).unwrap();
        assert_eq!(load_calibration(), Some(0.62));
        save_calibration(500.0).unwrap(); // implausible values are ignored on load
        assert_eq!(load_calibration(), None);
        clear_calibration();
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn parses_vm_stat() {
        let sample = "Mach Virtual Memory Statistics: (page size of 4096 bytes)\n\
Pages free:                               100000.\n\
Pages active:                             900000.\n\
Pages inactive:                           800000.\n\
Pages speculative:                         50000.\n";
        let gb = parse_vm_stat(sample).unwrap();
        // (100000 + 800000 + 50000) * 4096 bytes ≈ 3.62 GiB
        assert!((gb - 3.62).abs() < 0.01, "got {gb}");
    }
}


// ---------- speed calibration (measured tok/s ÷ raw estimate) ----------

fn calibration_path() -> Option<PathBuf> {
    dirs::cache_dir().map(|d| d.join("rusllama").join("calibration.json"))
}

#[derive(Serialize, Deserialize)]
struct CalibrationFile {
    ratio: f64,
}

fn load_calibration() -> Option<f64> {
    let s = std::fs::read_to_string(calibration_path()?).ok()?;
    let c: CalibrationFile = serde_json::from_str(&s).ok()?;
    (c.ratio.is_finite() && c.ratio > 0.05 && c.ratio < 20.0).then_some(c.ratio)
}

pub fn save_calibration(ratio: f64) -> std::io::Result<PathBuf> {
    let p = calibration_path().ok_or_else(|| std::io::Error::new(std::io::ErrorKind::Other, "no cache dir"))?;
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&p, serde_json::to_string(&CalibrationFile { ratio })?)?;
    Ok(p)
}

pub fn clear_calibration() {
    if let Some(p) = calibration_path() {
        let _ = std::fs::remove_file(p);
    }
}
