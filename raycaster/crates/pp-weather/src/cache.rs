//! Bounded local disk + in-memory LRU TTL cache, shared HTTP client, commercial-mode helpers,
//! and singleflight request coalescing for `pp-weather`.

use serde::{de::DeserializeOwned, Serialize};
use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MAX_MEM_ENTRIES: usize = 512;
const MAX_MEM_BYTES: usize = 64 * 1024 * 1024; // 64 MiB cap prevents OOM in long-running pp-api
const DEFAULT_UA: &str = "PhotoPlanner/5.2 (+https://lightfinder.app; weather@lightfinder.app)";

struct MemEntry {
    inserted_at: Instant,
    last_access_seq: u64,
    bytes: Vec<u8>,
}

struct BoundedMemCache {
    entries: HashMap<String, MemEntry>,
    total_bytes: usize,
    access_seq: u64,
}

impl BoundedMemCache {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            total_bytes: 0,
            access_seq: 0,
        }
    }

    fn get(&mut self, full_key: &str, ttl_secs: u64) -> Option<Vec<u8>> {
        let now = Instant::now();
        let expired = match self.entries.get(full_key) {
            Some(e) => now.saturating_duration_since(e.inserted_at).as_secs() > ttl_secs,
            None => return None,
        };
        if expired {
            if let Some(removed) = self.entries.remove(full_key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.bytes.len());
            }
            return None;
        }
        self.access_seq = self.access_seq.wrapping_add(1);
        let seq = self.access_seq;
        if let Some(entry) = self.entries.get_mut(full_key) {
            entry.last_access_seq = seq;
            // Clone out so callers deserialize AFTER releasing the global mutex.
            return Some(entry.bytes.clone());
        }
        None
    }

    fn insert(&mut self, full_key: String, bytes: Vec<u8>) {
        if bytes.len() > MAX_MEM_BYTES / 4 {
            // Do not let a single giant payload evict the working set.
            return;
        }
        if let Some(old) = self.entries.remove(&full_key) {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes.len());
        }
        self.access_seq = self.access_seq.wrapping_add(1);
        let seq = self.access_seq;
        self.total_bytes += bytes.len();
        self.entries.insert(
            full_key,
            MemEntry {
                inserted_at: Instant::now(),
                last_access_seq: seq,
                bytes,
            },
        );
        while self.entries.len() > MAX_MEM_ENTRIES || self.total_bytes > MAX_MEM_BYTES {
            let lru_key = self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.last_access_seq)
                .map(|(k, _)| k.clone());
            if let Some(k) = lru_key {
                if let Some(removed) = self.entries.remove(&k) {
                    self.total_bytes = self.total_bytes.saturating_sub(removed.bytes.len());
                }
            } else {
                break;
            }
        }
    }

    #[cfg(test)]
    fn stats(&self) -> (usize, usize) {
        (self.entries.len(), self.total_bytes)
    }
}

static MEM_CACHE: OnceLock<Mutex<BoundedMemCache>> = OnceLock::new();
static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn mem_cache() -> &'static Mutex<BoundedMemCache> {
    MEM_CACHE.get_or_init(|| Mutex::new(BoundedMemCache::new()))
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_secs()
}

/// Shared pooled HTTP agent with TLS keep-alive, proper User-Agent, and sane deadlines.
pub fn http_client() -> ureq::Agent {
    static AGENT: OnceLock<ureq::Agent> = OnceLock::new();
    AGENT
        .get_or_init(|| {
            ureq::AgentBuilder::new()
                .user_agent(DEFAULT_UA)
                .timeout_connect(Duration::from_secs(4))
                .timeout_read(Duration::from_secs(10))
                .timeout(Duration::from_secs(15))
                .build()
        })
        .clone()
}

/// Shared HTTP agent with slightly longer deadline for large multi-MB GRIB2 / NetCDF4 S3 range reads.
pub fn http_client_bulk() -> ureq::Agent {
    static AGENT: OnceLock<ureq::Agent> = OnceLock::new();
    AGENT
        .get_or_init(|| {
            ureq::AgentBuilder::new()
                .user_agent(DEFAULT_UA)
                .timeout_connect(Duration::from_secs(4))
                .timeout_read(Duration::from_secs(12))
                .timeout(Duration::from_secs(25))
                .build()
        })
        .clone()
}

/// Bounded HTTP response reader preventing OOM on corrupted or unexpectedly huge upstream responses.
pub fn read_bounded(mut reader: impl Read, max_bytes: usize) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::new();
    let limit = (max_bytes as u64).saturating_add(1);
    reader.by_ref().take(limit).read_to_end(&mut out)?;
    if out.len() > max_bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("response exceeded max_bytes limit ({} bytes)", max_bytes),
        ));
    }
    Ok(out)
}

/// Returns true when running in strict commercial-license mode (`PHOTOPLANNER_COMMERCIAL_MODE=1|true`).
/// In commercial mode, non-commercial free endpoints (unkeyed `api.open-meteo.com`, academic IEM tiles)
/// are disabled in favor of public-domain (NOAA NODD/NWS/AWC) and CC-BY-4.0 (ECMWF/ECCC/MET Norway) sources.
pub fn is_commercial_mode() -> bool {
    std::env::var("PHOTOPLANNER_COMMERCIAL_MODE")
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false)
}

/// Redacts query secrets (`apikey=...`, `api_key=...`, `token=...`) from URLs/error strings before logging.
pub fn redact_secrets(msg: &str) -> String {
    let mut out = msg.to_string();
    for needle in ["apikey=", "api_key=", "token=", "key="] {
        let mut search_from = 0usize;
        while let Some(rel) = out[search_from..].find(needle) {
            let start = search_from + rel + needle.len();
            let end = out[start..]
                .find(|c: char| c == '&' || c == ' ' || c == '"' || c == '\'' || c == ')' || c == '\n')
                .map(|off| start + off)
                .unwrap_or(out.len());
            out.replace_range(start..end, "REDACTED");
            search_from = start + "REDACTED".len();
            if search_from >= out.len() {
                break;
            }
        }
    }
    out
}

/// Strictly validates an ISO `YYYY-MM-DD` date string (prevents URL query parameter injection).
pub fn validate_iso_date(date_str: &str) -> Option<chrono::NaiveDate> {
    if date_str.len() != 10 {
        return None;
    }
    let b = date_str.as_bytes();
    if b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    chrono::NaiveDate::parse_from_str(date_str, "%Y-%m-%d").ok()
}

/// Default cache root (`~/.cache/photoplanner/weather`, or `$PHOTOPLANNER_CACHE_DIR/weather`).
pub fn default_cache_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("PHOTOPLANNER_CACHE_DIR") {
        let p = PathBuf::from(custom);
        if !p.as_os_str().is_empty() {
            return p.join("weather");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home)
            .join(".cache")
            .join("photoplanner")
            .join("weather");
    }
    PathBuf::from("data").join("weather_cache").join("rust")
}

fn fnv1a_64(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub(crate) fn sanitize_key(key: &str) -> String {
    let mut needs_hash = key.is_empty() || key == "." || key == ".." || key.contains("..");
    let mut clean = String::with_capacity(key.len().min(120) + 18);
    for c in key.chars().take(120) {
        if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
            clean.push(c);
        } else {
            needs_hash = true;
            clean.push('_');
        }
    }
    if key.len() > 120 {
        needs_hash = true;
    }
    if needs_hash {
        clean.push_str(&format!("_{:016x}", fnv1a_64(key)));
    }
    if clean.is_empty() || clean == "." || clean == ".." {
        format!("k_{:016x}", fnv1a_64(key))
    } else {
        clean
    }
}

fn namespaced_mem_key(cache_dir: &Path, key: &str) -> String {
    format!("{}::{}", cache_dir.to_string_lossy(), key)
}

fn unique_tmp_path(cache_dir: &Path, safe_key: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    cache_dir.join(format!("{}.{}.{}.tmp", safe_key, pid, seq))
}

/// Process-wide singleflight coalescer so concurrent misses for the same cache key perform only one fetch.
struct FlightState {
    done: Mutex<bool>,
    cv: Condvar,
}

static SINGLEFLIGHT: OnceLock<Mutex<HashMap<String, Arc<FlightState>>>> = OnceLock::new();

fn singleflight_map() -> &'static Mutex<HashMap<String, Arc<FlightState>>> {
    SINGLEFLIGHT.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Runs `f` once for concurrent callers sharing `flight_key`, waking waiters once the leader finishes.
/// Waiters re-check cache via `check_cache` upon wakeup and fall back to calling `f` if the leader failed.
pub fn singleflight_cached<T, FC, FF>(flight_key: &str, check_cache: FC, fetch: FF) -> T
where
    FC: Fn() -> Option<T>,
    FF: FnOnce() -> T,
{
    if let Some(hit) = check_cache() {
        return hit;
    }

    let (leader, state) = {
        let mut map = match singleflight_map().lock() {
            Ok(g) => g,
            Err(_) => return fetch(),
        };
        if let Some(existing) = map.get(flight_key) {
            (false, Arc::clone(existing))
        } else {
            let st = Arc::new(FlightState {
                done: Mutex::new(false),
                cv: Condvar::new(),
            });
            map.insert(flight_key.to_string(), Arc::clone(&st));
            (true, st)
        }
    };

    if leader {
        struct Guard {
            key: String,
            state: Arc<FlightState>,
        }
        impl Drop for Guard {
            fn drop(&mut self) {
                if let Ok(mut map) = singleflight_map().lock() {
                    map.remove(&self.key);
                }
                if let Ok(mut done) = self.state.done.lock() {
                    *done = true;
                    self.state.cv.notify_all();
                }
            }
        }
        let _guard = Guard {
            key: flight_key.to_string(),
            state,
        };
        fetch()
    } else {
        if let Ok(mut done) = state.done.lock() {
            while !*done {
                let res = state.cv.wait_timeout(done, Duration::from_secs(16));
                match res {
                    Ok((g, timeout)) => {
                        done = g;
                        if timeout.timed_out() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        }
        if let Some(hit) = check_cache() {
            hit
        } else {
            fetch()
        }
    }
}

pub fn get_json<T: DeserializeOwned>(cache_dir: &Path, key: &str, ttl_secs: u64) -> Option<T> {
    let mem_key = namespaced_mem_key(cache_dir, key);
    let mem_bytes = mem_cache()
        .lock()
        .ok()
        .and_then(|mut guard| guard.get(&mem_key, ttl_secs));
    if let Some(bytes) = mem_bytes {
        if let Ok(val) = serde_json::from_slice::<T>(&bytes) {
            return Some(val);
        }
    }

    let now = now_epoch_secs();
    let path = cache_dir.join(format!("{}.json", sanitize_key(key)));
    let meta = fs::metadata(&path).ok()?;
    let modified = meta
        .modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_secs();
    if now.saturating_sub(modified) > ttl_secs {
        return None;
    }
    let bytes = fs::read(&path).ok()?;
    let val = serde_json::from_slice::<T>(&bytes).ok()?;
    if let Ok(mut guard) = mem_cache().lock() {
        guard.insert(mem_key, bytes);
    }
    Some(val)
}

pub fn put_json<T: Serialize>(cache_dir: &Path, key: &str, val: &T) {
    let Ok(bytes) = serde_json::to_vec(val) else {
        return;
    };
    let mem_key = namespaced_mem_key(cache_dir, key);
    if let Ok(mut guard) = mem_cache().lock() {
        guard.insert(mem_key, bytes.clone());
    }
    if fs::create_dir_all(cache_dir).is_ok() {
        let safe = sanitize_key(key);
        let path = cache_dir.join(format!("{}.json", safe));
        let tmp = unique_tmp_path(cache_dir, &safe);
        if fs::write(&tmp, &bytes).is_ok() {
            if fs::rename(&tmp, &path).is_err() {
                let _ = fs::remove_file(&tmp);
            }
        }
    }
}

pub fn get_bytes(cache_dir: &Path, key: &str, ttl_secs: u64) -> Option<Vec<u8>> {
    let mem_key = namespaced_mem_key(cache_dir, &format!("bytes::{}", key));
    if let Some(bytes) = mem_cache()
        .lock()
        .ok()
        .and_then(|mut guard| guard.get(&mem_key, ttl_secs))
    {
        return Some(bytes);
    }

    let now = now_epoch_secs();
    let path = cache_dir.join(sanitize_key(key));
    let meta = fs::metadata(&path).ok()?;
    let modified = meta
        .modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_secs();
    if now.saturating_sub(modified) > ttl_secs {
        return None;
    }
    let bytes = fs::read(&path).ok()?;
    if bytes.len() <= 2 * 1024 * 1024 {
        if let Ok(mut guard) = mem_cache().lock() {
            guard.insert(mem_key, bytes.clone());
        }
    }
    Some(bytes)
}

pub fn put_bytes(cache_dir: &Path, key: &str, bytes: &[u8]) {
    if bytes.len() <= 2 * 1024 * 1024 {
        let mem_key = namespaced_mem_key(cache_dir, &format!("bytes::{}", key));
        if let Ok(mut guard) = mem_cache().lock() {
            guard.insert(mem_key, bytes.to_vec());
        }
    }
    if fs::create_dir_all(cache_dir).is_ok() {
        let safe = sanitize_key(key);
        let path = cache_dir.join(&safe);
        let tmp = unique_tmp_path(cache_dir, &safe);
        if fs::write(&tmp, bytes).is_ok() {
            if fs::rename(&tmp, &path).is_err() {
                let _ = fs::remove_file(&tmp);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_redact_secrets_and_date_validation() {
        let err = "GET https://customer-api.open-meteo.com/v1/forecast?lat=37.7&apikey=super_secret_123&tz=auto failed";
        let red = redact_secrets(err);
        assert!(!red.contains("super_secret_123"));
        assert!(red.contains("apikey=REDACTED"));

        assert!(validate_iso_date("2026-12-03").is_some());
        assert!(validate_iso_date("2026-12-03&apikey=evil").is_none());
        assert!(validate_iso_date("2026-13-40").is_none());
    }

    #[test]
    fn test_sanitize_key_disambiguates_collisions_and_dots() {
        assert_ne!(sanitize_key("a/b"), sanitize_key("a_b"));
        assert_ne!(sanitize_key("."), ".");
        assert_ne!(sanitize_key(".."), "..");
    }

    #[test]
    fn test_bounded_mem_cache_evicts_lru_and_isolates_dirs() {
        let mut c = BoundedMemCache::new();
        for i in 0..(MAX_MEM_ENTRIES + 40) {
            c.insert(format!("dir1::k_{}", i), vec![0u8; 64]);
        }
        let (n, bytes) = c.stats();
        assert!(n <= MAX_MEM_ENTRIES);
        assert!(bytes <= MAX_MEM_BYTES);

        let d1 = std::env::temp_dir().join("pp_cache_iso_1");
        let d2 = std::env::temp_dir().join("pp_cache_iso_2");
        put_json(&d1, "same_key", &42u32);
        put_json(&d2, "same_key", &99u32);
        assert_eq!(get_json::<u32>(&d1, "same_key", 60), Some(42));
        assert_eq!(get_json::<u32>(&d2, "same_key", 60), Some(99));
        let _ = fs::remove_dir_all(&d1);
        let _ = fs::remove_dir_all(&d2);
    }

    #[test]
    fn test_read_bounded_rejects_oversized_payload() {
        let data = vec![1u8; 1024];
        assert!(read_bounded(&data[..], 1024).is_ok());
        assert!(read_bounded(&data[..], 512).is_err());
    }
}
