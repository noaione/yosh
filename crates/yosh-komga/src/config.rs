//! The Komga connection settings, in their own file (not yosh's `state.json`).
//! The shell decides where the file lives (beside the exe when portable); this module
//! only reads and writes it. The API key is stored as plain text.

use std::path::Path;

use komga_api::{Client, Error};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct KomgaConfig {
    pub enabled: bool,
    /// The server as typed in a browser, e.g. `https://komga.example.com`.
    pub url: String,
    pub api_key: String,
    /// Keep Komga's reading progress in step with yosh: resume a book where the server says
    /// you were, send the page back as you read, and show the server's read state on cards.
    /// On by default; turn it off to leave your Komga progress untouched.
    pub sync_progress: bool,
}

impl Default for KomgaConfig {
    fn default() -> Self {
        Self { enabled: false, url: String::new(), api_key: String::new(), sync_progress: true }
    }
}

impl KomgaConfig {
    /// Missing or unreadable file → defaults (Komga off).
    pub fn load(path: &Path) -> Self {
        std::fs::read(path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
    }

    /// Best-effort atomic save (temp file + rename), like yosh's other config files.
    pub fn save(&self, path: &Path) {
        let Ok(json) = serde_json::to_vec_pretty(self) else { return };
        if let Some(dir) = path.parent()
            && std::fs::create_dir_all(dir).is_err()
        {
            return;
        }
        let tmp = path.with_extension("json.tmp");
        if std::fs::write(&tmp, json).is_ok() && std::fs::rename(&tmp, path).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }

    /// Whether there is enough to try connecting.
    pub fn is_usable(&self) -> bool {
        self.enabled && !self.url.trim().is_empty() && !self.api_key.trim().is_empty()
    }

    /// A client for these settings (does not touch the network).
    pub fn client(&self) -> Result<Client, Error> {
        Client::new(&self.url, &self.api_key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("yosh_komga_{}_{name}", std::process::id()))
    }

    #[test]
    fn save_and_load_round_trip() {
        let dir = tmp("rt");
        let path = dir.join("komga.json");
        let c = KomgaConfig { enabled: true, url: "https://k".into(), api_key: "abc".into(), sync_progress: false };
        c.save(&path);
        assert!(!KomgaConfig::load(&path).sync_progress, "the off switch is remembered");
        assert_eq!(KomgaConfig::load(&path), c);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn missing_or_corrupt_file_means_off() {
        assert_eq!(KomgaConfig::load(&tmp("absent.json")), KomgaConfig::default());
        let path = tmp("bad.json");
        std::fs::write(&path, b"{not json").unwrap();
        assert!(!KomgaConfig::load(&path).is_usable());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn partial_files_fill_in_defaults() {
        let path = tmp("partial.json");
        std::fs::write(&path, br#"{"url":"https://k"}"#).unwrap();
        let c = KomgaConfig::load(&path);
        assert_eq!(c.url, "https://k");
        assert!(!c.enabled && !c.is_usable());
        assert!(c.sync_progress, "progress sync is on unless switched off");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn usable_needs_url_key_and_enabled() {
        let mut c = KomgaConfig { enabled: true, url: "k".into(), api_key: "x".into(), ..Default::default() };
        assert!(c.is_usable());
        c.api_key = "  ".into();
        assert!(!c.is_usable());
    }
}
