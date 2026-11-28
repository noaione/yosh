//! Komga connection settings window + the shell's glue to `yosh-komga`.
//!
//! Self-contained: [`KomgaUi`] owns the form, the status line and the receiver of the
//! background "test connection" request, so `app.rs` only has to call `show`, `poll`,
//! `take_save` and `start_test_if_requested` once per frame. The UI strings are English
//! only for now (not in the i18n tables).

use std::sync::mpsc::{Receiver, TryRecvError, channel};

use yosh_engine::pool::Waker;
use yosh_komga::config::KomgaConfig;

#[derive(Default, Clone, PartialEq, Eq)]
pub enum Status {
    #[default]
    Idle,
    Testing,
    Ok(String),
    Err(String),
}

#[derive(Default)]
pub struct KomgaUi {
    pub open: bool,
    enabled: bool,
    sync_progress: bool,
    url: String,
    api_key: String,
    status: Status,
    save: bool,
    test: bool,
    rx: Option<Receiver<Result<String, String>>>,
}

impl KomgaUi {
    pub fn from_config(cfg: &KomgaConfig) -> Self {
        Self { enabled: cfg.enabled, sync_progress: cfg.sync_progress, url: cfg.url.clone(), api_key: cfg.api_key.clone(), ..Self::default() }
    }

    /// The form as a config (what Save writes).
    pub fn config(&self) -> KomgaConfig {
        KomgaConfig {
            enabled: self.enabled,
            url: self.url.trim().to_string(),
            api_key: self.api_key.trim().to_string(),
            sync_progress: self.sync_progress,
        }
    }

    pub fn show(&mut self, ctx: &egui::Context) {
        if !self.open {
            return;
        }
        let mut open = true;
        egui::Window::new("Komga")
            .id(egui::Id::new("komga_window"))
            .collapsible(false)
            .resizable(false)
            .open(&mut open)
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing = egui::vec2(8.0, 8.0);
                ui.checkbox(&mut self.enabled, "Enable Komga");
                ui.checkbox(&mut self.sync_progress, "Sync reading progress").on_hover_text(
                    "Resume books where Komga says you were, send the page back as you read, and show \
Komga's read state on cards. Off leaves your Komga progress untouched.",
                );
                ui.label("Server URL");
                ui.add(egui::TextEdit::singleline(&mut self.url).hint_text("https://komga.example.com").desired_width(320.0));
                ui.label("API key");
                ui.add(egui::TextEdit::singleline(&mut self.api_key).password(true).desired_width(320.0));
                ui.horizontal(|ui| {
                    if ui.button("Save").clicked() {
                        self.save = true;
                    }
                    let testing = self.status == Status::Testing;
                    if ui.add_enabled(!testing, egui::Button::new("Test connection")).clicked() {
                        self.test = true;
                    }
                });
                match &self.status {
                    Status::Idle => {}
                    Status::Testing => {
                        ui.label("Connecting…");
                    }
                    Status::Ok(msg) => {
                        ui.colored_label(egui::Color32::from_rgb(0x4c, 0xaf, 0x50), msg);
                    }
                    Status::Err(msg) => {
                        ui.colored_label(egui::Color32::from_rgb(0xe5, 0x39, 0x35), msg);
                    }
                }
                ui.label(egui::RichText::new("Stored as plain text in komga.json next to yosh's settings.").weak().small());
            });
        self.open = open;
    }

    /// The config to persist, once, after Save was clicked.
    pub fn take_save(&mut self) -> Option<KomgaConfig> {
        std::mem::take(&mut self.save).then(|| self.config())
    }

    /// Start a background connection test if one was requested; the result lands in
    /// [`poll`](Self::poll) and wakes the frame loop.
    pub fn start_test_if_requested(&mut self, wake: &Waker) {
        if !std::mem::take(&mut self.test) {
            return;
        }
        let cfg = self.config();
        let (tx, rx) = channel();
        self.rx = Some(rx);
        self.status = Status::Testing;
        let wake = wake.clone();
        std::thread::spawn(move || {
            let result = cfg
                .client()
                .and_then(|c| {
                    c.check()?;
                    c.libraries()
                })
                .map(|libs| format!("Connected — {} librar{}", libs.len(), if libs.len() == 1 { "y" } else { "ies" }))
                .map_err(|e| e.to_string());
            let _ = tx.send(result); // send first, then wake
            wake();
        });
    }

    /// Pick up a finished connection test; `true` when the status changed.
    pub fn poll(&mut self) -> bool {
        let Some(rx) = self.rx.take() else { return false };
        match rx.try_recv() {
            Ok(r) => {
                self.status = match r {
                    Ok(m) => Status::Ok(m),
                    Err(e) => Status::Err(e),
                };
                true
            }
            Err(TryRecvError::Empty) => {
                self.rx = Some(rx);
                false
            }
            Err(TryRecvError::Disconnected) => {
                self.status = Status::Err("connection test failed".into());
                true
            }
        }
    }
}
