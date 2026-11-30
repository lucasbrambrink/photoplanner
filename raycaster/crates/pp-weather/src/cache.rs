//! Lightweight local disk + in-memory TTL cache for weather API & HRRR S3 responses.

use serde::{de::DeserializeOwned, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

type MemCacheMap = HashMap<String, (u64, Vec<u8>)>;

static MEM_CACHE: OnceLock<Mutex<MemCacheMap>> = OnceLock::new();

fn mem_cache() -> &'static Mutex<MemCacheMap> {
    MEM_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_secs()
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

fn sanitize_key(key: &str) -> String {
    key.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

pub fn get_json<T: DeserializeOwned>(cache_dir: &Path, key: &str, ttl_secs: u64) -> Option<T> {
    let now = now_epoch_secs();
    if let Ok(guard) = mem_cache().lock() {
        if let Some((ts, bytes)) = guard.get(key) {
            if now.saturating_sub(*ts) <= ttl_secs {
                if let Ok(val) = serde_json::from_slice::<T>(bytes) {
                    return Some(val);
                }
            }
        }
    }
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
        guard.insert(key.to_string(), (modified, bytes));
    }
    Some(val)
}

pub fn put_json<T: Serialize>(cache_dir: &Path, key: &str, val: &T) {
    let Ok(bytes) = serde_json::to_vec(val) else {
        return;
    };
    let now = now_epoch_secs();
    if let Ok(mut guard) = mem_cache().lock() {
        guard.insert(key.to_string(), (now, bytes.clone()));
    }
    if fs::create_dir_all(cache_dir).is_ok() {
        let path = cache_dir.join(format!("{}.json", sanitize_key(key)));
        let tmp = cache_dir.join(format!("{}.tmp", sanitize_key(key)));
        if fs::write(&tmp, &bytes).is_ok() {
            let _ = fs::rename(&tmp, &path);
        }
    }
}

pub fn get_bytes(cache_dir: &Path, key: &str, ttl_secs: u64) -> Option<Vec<u8>> {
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
    fs::read(&path).ok()
}

pub fn put_bytes(cache_dir: &Path, key: &str, bytes: &[u8]) {
    if fs::create_dir_all(cache_dir).is_ok() {
        let path = cache_dir.join(sanitize_key(key));
        let tmp = cache_dir.join(format!("{}.tmp", sanitize_key(key)));
        if fs::write(&tmp, bytes).is_ok() {
            let _ = fs::rename(&tmp, &path);
        }
    }
}
