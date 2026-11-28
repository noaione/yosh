//! egui chrome: open buttons, reading-mode toggles, page indicator, and the
//! library browse grid. Toggle buttons + grid clicks set request flags the app
//! consumes after the egui frame.

use std::path::PathBuf;

use yosh_engine::reader::SrViewState;
use yosh_engine::i18n::tr;

use crate::library::{LibCtx, Library, VolState, series_status, vol_state};

/// The Settings panel's add-on install row.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum AddonView {
    /// Installed and current, or put together by hand.
    #[default]
    Hidden,
    /// Not installed: the Install button.
    Install,
    /// yosh installed an older release: Update to this version.
    Update(String),
    /// Update asked for while loaded: it runs at the next start.
    Pending,
    /// A GPU here has no files in the add-on (set up on another PC or GPU).
    InstallForGpu,
    /// Installing: what it's doing and how far along (0..1).
    Running { text: String, frac: f32 },
}

/// Settings → AI upscaling → Storage: where the shared pack store is (`addon_store.rs`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StorageView {
    /// The folder the store's files are in, and its default path (the same unless moved).
    pub folder: String,
    pub root: String,
    pub moved: bool,
    /// Moved to a folder that's missing now (an unplugged drive).
    pub missing: bool,
    /// Its size in GB (0: unknown).
    pub gb: f32,
    /// A move or reset under way: what it's doing and how far along (0..1).
    pub running: Option<(String, f32)>,
    /// A move waits for the next start.
    pub pending: bool,
    /// The last move's or reset's error (empty: none).
    pub error: String,
    /// No install, move or reset is running.
    pub enabled: bool,
}

/// Which library the library view shows: the scanned local folder or the Komga server.
#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
pub enum LibrarySource {
    #[default]
    Local,
    Komga,
}

#[derive(Default)]
pub struct UiState {
    /// Komga connection window + form (see `komga.rs`).
    pub komga: crate::komga::KomgaUi,
    /// Path the user requested to open this frame (consumed by the app).
    pub pending_open: Option<PathBuf>,
    /// Library root the user requested to open/scan this frame.
    pub pending_library: Option<PathBuf>,
    /// Currently-open volume path, for display.
    pub opened: Option<PathBuf>,
    pub status: String,

    // Current mode labels, set by the app each frame for the toggle buttons.
    pub dir_label: &'static str,
    pub fit_label: &'static str,
    pub layout_label: &'static str,
    /// Whether the page-turn transition is on (for the "Turn:" button label).
    pub transition_on: bool,
    /// Whether fits may stretch a page past 100% native. The *inverse* of the
    /// persisted `no_stretch` setting — the panel row reads "Stretch small pages",
    /// since stretching is what yosh has always done. Set each frame by the app.
    pub stretch_on: bool,
    /// Spine-shadow (two-page gutter shading) state, set each frame for the
    /// Settings panel's toggle, strength slider, and width slider.
    pub spine_shadow_on: bool,
    pub spine_shadow_strength: f32,
    pub spine_shadow_width: f32,
    /// Mouse-wheel scrolling speed (scroll mode) as a multiplier on the stock rate,
    /// set each frame for the Settings panel's slider.
    pub scroll_speed: f32,
    /// Whether resume-last-book-on-startup is on. Set each frame; drives the
    /// Settings panel's Resume toggle.
    pub resume_on_startup: bool,
    /// Whether resume-on-startup should start at the first page, rather than the last.
    pub resume_start_at_first_page: bool,
    // Current view state, set by the app each frame so the Settings panel can
    // highlight the active value in each control group.
    pub scroll_on: bool,
    pub dir_rtl: bool,
    pub layout_spread: bool,
    pub fit_mode: u8,
    pub rotation: u8,
    pub theme: crate::config::ThemePref,
    /// Selected performance profile, and — for the `Auto` sub-label — what it
    /// currently resolves to (e.g. "currently Performance (plugged in)"). Both set
    /// by the app each frame.
    pub perf: crate::config::PerfPref,
    pub perf_auto: String,
    /// AI upscaling (the optional add-on): the setting, the backend choice, and the
    /// add-on's status line ("Ready · <GPU>", "Add-on not installed", …). Set by
    /// the app each frame.
    pub upscale: bool,
    /// An add-on is installed (by yosh, completely, or by hand): only then are the
    /// on/off, backend and profile controls shown.
    pub addon_present: bool,
    pub upscale_backend: crate::config::UpscaleBackend,
    pub upscale_native: bool,
    pub upscale_status: String,
    /// "TensorRT-RTX failed (…); using TensorRT (or DirectML) instead", or empty.
    pub upscale_notice: String,
    /// Native GPU kernels (`addon::native_text`): the status line's hover (one line per
    /// model), the models not on them with why (shown under the status), and the AI chip's
    /// line ("{device} · {summary}"; empty: nothing to say).
    pub upscale_native_tip: String,
    pub upscale_native_not_used: Vec<String>,
    pub upscale_native_chip: String,
    /// The add-on install / update row (`addon_setup.rs`), and the last install's
    /// error (empty: none). Set by the app each frame.
    pub addon: AddonView,
    pub addon_error: String,
    /// Remove the add-on: offered when one is installed and nothing is running
    /// (`addon_size` = its size in GB, for the confirmation), the confirmation
    /// being shown, and a removal waiting for the next start.
    pub addon_removable: bool,
    pub addon_size: f32,
    pub addon_remove_confirm: bool,
    pub addon_remove_pending: bool,
    /// The Storage row, when the add-on's packs are in the shared pack store and its
    /// mangajanai has `store` (`None`: hidden). Set by the app each frame. The confirmation
    /// being shown is the UI's own (the app sets it for a picked folder).
    pub storage: Option<StorageView>,
    pub storage_confirm: Option<crate::addon_store::Action>,
    /// The reader's AI-upscaling chip: shown while an upscaler is running
    /// (`sr_available`); `sr_book_on` is the per-book switch, and `sr_state` what
    /// upscaling is doing for the page in view. Set by the app each frame.
    pub sr_available: bool,
    pub sr_book_on: bool,
    pub sr_state: Option<yosh_engine::reader::SrViewState>,
    /// The language picker's selection: `None` = follow the OS. Set each frame.
    pub lang_pref: Option<yosh_engine::i18n::Lang>,
    pub color_detection: crate::config::ColorDetectionPref,
    /// Whether a volume is currently loaded. Distinguishes the onboarding panel
    /// (nothing open) from the library grid; set by the app each frame.
    pub reader_open: bool,
    /// Whether a library root is configured (a grid is reachable). Drives the
    /// onboarding card's primary CTA; set by the app each frame.
    pub has_library_root: bool,
    /// Komga is set up and enabled: the library header offers the Local / Komga switch.
    pub komga_available: bool,
    /// The open book is a Komga book (the top bar offers "Series").
    pub open_is_komga: bool,
    /// Request: back to the open Komga book's series page.
    pub req_komga_series: bool,
    /// Mirrored from the shell each frame.
    pub library_source: LibrarySource,
    /// Request: show this library source.
    pub req_library_source: Option<LibrarySource>,
    /// Request: go to this Komga view (breadcrumb, page, search).
    pub komga_goto: Option<yosh_komga::browse::Nav>,
    /// The Komga series search box's text.
    pub komga_search: String,
    /// The series summary is expanded past its first few lines.
    pub komga_summary_open: bool,
    /// Bumped whenever a new library view is set, so a Komga view's scroll areas start at
    /// the top instead of inheriting the previous view's offset.
    pub library_serial: u64,

    // Requests raised by clicks, consumed by the app after the frame.
    pub req_toggle_dir: bool,
    pub req_cycle_fit: bool,
    pub req_toggle_layout: bool,
    pub req_toggle_transition: bool,
    /// "Stretch small pages" row click (key `Z` does the same thing).
    pub req_toggle_stretch: bool,
    /// Spine-shadow toggle click / new strength or width from panel sliders.
    /// Values apply live; save waits for drag end so config isn't rewritten per frame.
    pub req_spine_toggle: bool,
    pub req_spine_strength: Option<f32>,
    pub req_spine_width: Option<f32>,
    pub req_spine_save: bool,
    /// New mouse-wheel scrolling speed from the panel's slider, on the same
    /// apply-live / save-on-release split as the spine strength above.
    pub req_scroll_speed: Option<f32>,
    pub req_scroll_speed_save: bool,
    pub req_toggle_resume: bool,
    pub req_toggle_library: bool,
    pub req_toggle_resume_start_at_first_page: bool,
    /// Whether the Settings panel window is open (toggled by the top-bar gear).
    pub settings_open: bool,
    // Hotkeys page state. `hotkeys` is the read-only display model the app
    // clones from Settings each frame; the `hotkey_req` field is drained by the
    // app after the egui frame (validated, committed, persisted).
    pub hotkeys: crate::hotkeys::HotkeyMap,
    /// Whether the `⌨ Hotkeys` window is open.
    pub hotkeys_open: bool,
    /// Search/filter text for the Hotkeys page.
    pub hotkeys_filter: String,
    /// Active capture prompt: `(action, mode)` while waiting for a key press.
    pub hotkeys_capture: Option<(crate::hotkeys::Action, crate::hotkeys::CaptureMode)>,
    /// Status/error text beside the changed row (conflict, saved, reset…).
    pub hotkeys_status: Option<String>,
    /// A typed hotkey edit request, drained by the app after the frame.
    pub hotkey_req: Option<crate::hotkeys::HotkeyRequest>,
    // Settings-panel requests, drained by the app after the frame.
    pub req_toggle_scroll: bool,
    pub req_toggle_pairing: bool,
    pub req_rotate: bool,
    /// Direct fit selection (0..3) from the panel's radio group.
    pub req_set_fit: Option<u8>,
    /// Direct theme selection from the panel's radio group.
    pub req_set_theme: Option<crate::config::ThemePref>,
    /// Direct performance-profile selection from the panel's radio group.
    pub req_set_perf: Option<crate::config::PerfPref>,
    /// AI-upscaling panel requests: the on/off switch, a backend pick, and "open
    /// the add-on folder".
    pub req_set_upscale: Option<bool>,
    pub req_set_upscale_backend: Option<crate::config::UpscaleBackend>,
    pub req_set_upscale_native: Option<bool>,
    pub req_open_addon_folder: bool,
    /// Install (or update) the add-on, and cancel a running install.
    pub req_addon_install: bool,
    pub req_addon_cancel: bool,
    pub req_addon_remove: bool,
    /// Storage: a folder picked with Move… (the app works out the target and asks), a
    /// confirmed move / move back / reset, and Try again.
    pub req_storage_pick: Option<PathBuf>,
    pub req_storage: Option<crate::addon_store::Action>,
    pub req_storage_retry: bool,
    /// The AI chip was clicked: flip upscaling for this book (same as key `U`).
    pub req_toggle_upscale: bool,
    /// AI-upscaling profiles (`profiles.rs`): the ones a menu offers (built-ins,
    /// then the filled custom slots) with their names, the session's profile
    /// (`None`: switched off with Shift/Ctrl+0), and the default. Set each frame.
    pub profile_menu: Vec<(crate::profiles::ProfileId, String)>,
    pub profile_current: Option<crate::profiles::ProfileId>,
    pub profile_default: crate::profiles::ProfileId,
    /// Profile requests: switch this session's (`Some(None)` = off), set the
    /// default, open the editor, and save the editor's draft.
    pub req_use_profile: Option<Option<crate::profiles::ProfileId>>,
    pub req_set_default_profile: Option<crate::profiles::ProfileId>,
    pub req_open_profile_editor: bool,
    pub req_save_profiles: Option<crate::profiles::Profiles>,
    /// The profile editor, while open (or closed with unsaved changes).
    pub profile_editor: Option<crate::profile_editor::Editor>,
    /// Language picked in the panel (`Some(None)` = back to following the OS).
    pub req_set_lang: Option<Option<yosh_engine::i18n::Lang>>,
    /// Direct color-detection selection from the panel.
    pub req_set_color_detection: Option<crate::config::ColorDetectionPref>,
    /// Auto levels setting: mirrored from the shell; request to change it.
    pub auto_levels: bool,
    pub req_set_auto_levels: Option<bool>,
    /// The autolevel's parameters, mirrored; a request to change them.
    pub levels: yosh_engine::sr::levels::LevelsOptions,
    pub req_set_levels: Option<yosh_engine::sr::levels::LevelsOptions>,
    /// Rescan the current library root (toolbar ⟳). Drained by the app.
    pub rescan: bool,
    /// Series whose section the user clicked to expand/collapse this frame
    /// (its `dir`). Drained by the app, which flips the persisted collapsed set.
    pub toggle_series: Option<PathBuf>,
    /// Volume paths of the series sections that were expanded *and* on screen this
    /// frame — the app decodes only these covers (lazy) and LRU-evicts the rest.
    pub visible_covers: Vec<PathBuf>,
    /// A library scan is in flight (off-thread) — show "Scanning library…". Set by
    /// the app each frame.
    pub scanning: bool,
    pub help_open: bool,
    /// Whether to draw the top chrome bar (hidden in fullscreen unless the
    /// cursor is at the top edge). Set by the app each frame.
    pub show_bar: bool,
    /// Measured height of the top bar in *physical* pixels, reported back by
    /// `chrome` each frame (0 when the bar isn't drawn). The app reserves this
    /// much space above the page so an opaque bar never covers it — the page is
    /// drawn by wgpu, not egui, so the panel's layout doesn't inset it on its own.
    pub bar_px: f32,
    /// Tab info overlay: whether it's shown, and its (label, value) lines (built
    /// by the app for the current page).
    pub info_open: bool,
    pub info: Vec<(String, Option<String>)>,
    /// Current zoom percent (native-relative), appended live to the info overlay
    /// (refreshed every frame so it tracks zooming without rebuilding page info).
    pub zoom_pct: f32,
    /// Live resize-pipeline readout for the in-view page (CPU path → GPU state),
    /// appended to the info overlay each frame so HQ vs. a stray GPU resize is
    /// always visible. Empty when nothing is decoded yet.
    pub resize_path: String,
    /// The AI model(s) that upscaled the page(s) in view (info overlay); empty
    /// when nothing in view is upscaled.
    pub sr_model: String,
    /// Touch scroll physics readout `(last release velocity, live glide velocity)`
    /// in px/s, appended to the info overlay once a touch fling has happened —
    /// makes "no physics" reports diagnosable from a screenshot. None until then.
    pub touch_fling: Option<(f32, f32)>,
    /// Transient toast message (boundary reached, zoom level); None when idle.
    pub toast: Option<String>,
    /// Whether to show the centered loading spinner (the current page's decode
    /// has been pending long enough to warrant feedback). Set by the app.
    pub loading: bool,
    /// `Some((file name, error reason))` when the current page's decode failed
    /// (show a notice instead of the spinner). Set by the app.
    pub failed: Option<(String, String)>,
    /// Edge navigation arrows: set true while the cursor hovers the left/right
    /// page-flip strip (page-flip reader mode only). Set by the app.
    pub hover_left: bool,
    pub hover_right: bool,
    /// Auto-update: the available newer version (None if up to date), whether an
    /// update is in progress / failed, and the click request. Set by the app.
    pub update_version: Option<String>,
    pub updating: bool,
    pub update_failed: bool,
    pub req_update: bool,
    /// Manual page jump request, 0-based.
    pub req_jump_page: Option<usize>,
    /// Open the manual page-jump dialog.
    pub jump_open: bool,
    /// Text buffer for the manual page-jump dialog.
    pub jump_text: String,

    /// Seekbar (bottom progress scrubber). Display fields set by the app each
    /// frame; `seek_request` is the page the user clicked/dragged to, drained
    /// by the app after the frame.
    pub seek_show: bool,
    pub seek_index: usize,
    pub seek_total: usize,
    pub seek_rtl: bool,
    pub seek_style: SeekbarStyle,
    pub seek_request: Option<usize>,
    /// Page indices currently buffered (decode-ahead ready set), painted as an
    /// mpv-style cache bar under the seekbar track. Refilled by the app each frame.
    pub seek_buffered: Vec<usize>,
    /// Page indices with an LQ preview thumbnail (the whole volume once warm),
    /// painted as a fainter wash beneath the HQ cache bar. Refilled each frame.
    pub seek_lq_buffered: Vec<usize>,
    /// AI upscaling, painted as a strip just *above* the track (empty — so not
    /// drawn — unless upscaling is active): pages showing their upscaled image,
    /// pages queued or running on the SR lane, and pages whose model output is
    /// kept (an upscale again is only a re-size). Refilled each frame the
    /// seekbar shows (`Reader::sr_seek_marks`).
    pub seek_sr_done: Vec<usize>,
    pub seek_sr_queued: Vec<usize>,
    pub seek_sr_kept: Vec<usize>,

    /// Animation control panel (bottom-left), shown for animated GIF/WebP pages.
    /// Display fields set by the app each frame; the `anim_req_*` fields are
    /// drained by the app after the frame.
    pub anim_show: bool,
    /// True for an auto-playing animation (GIF/WebP) → show the play/pause button.
    /// False for `.ico` layers → step-only (no play/pause).
    pub anim_is_animation: bool,
    pub anim_playing: bool,
    pub anim_frame: usize,
    pub anim_total: usize,
    /// Set when the user clicks play/pause.
    pub anim_req_toggle_play: bool,
    /// −1 / +1 when the user clicks the step buttons (drained).
    pub anim_req_step: i32,
    /// Frame the user clicked on the animation progress bar (drained).
    pub anim_req_seek: Option<usize>,
    /// Set when the user hides the panel via its close button.
    pub anim_req_hide: bool,

    /// The yosh mascot logo (embedded PNG), lazily decoded the first time the
    /// onboarding panel renders and cached for the rest of the session.
    pub logo: Option<egui::TextureHandle>,
}

/// Which seekbar to draw. Only `Bar` is implemented today; the variant exists so
/// a richer (e.g. thumbnail) style can slot in behind a single `match` later.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum SeekbarStyle {
    #[default]
    Bar, // BandiView-style track + handle
         // Thumbnails, // YACReader-style — future
}

/// A framed, clickable image — egui 0.34's `ImageButton` (removed in 0.36), ported
/// so the cover cells keep their exact look: a `button_padding.x` border on every
/// side, the interact-state fill and stroke, and the image at its own size.
/// (`Button::new(image)` pads differently, and `Button::image` caps the image at
/// the font height.)
pub(crate) fn image_button(ui: &mut egui::Ui, image: egui::Image<'_>) -> egui::Response {
    let padding = egui::Vec2::splat(ui.spacing().button_padding.x);
    let avail = ui.available_size() - 2.0 * padding;
    // Covers are already-uploaded `SizedTexture`s, so the size is known up front.
    let size = image.calc_size(avail, image.size());
    let (rect, response) = ui.allocate_exact_size(size + 2.0 * padding, egui::Sense::click());
    response.widget_info(|| egui::WidgetInfo::new(egui::WidgetType::Button));
    if ui.is_rect_visible(rect) {
        let visuals = ui.style().interact(&response);
        let frame = rect.expand(visuals.expansion);
        let radius = image.image_options().corner_radius;
        ui.painter().rect_filled(frame, radius, visuals.weak_bg_fill);
        image.paint_at(ui, ui.layout().align_size_within_rect(size, rect.shrink2(padding)));
        ui.painter()
            .rect_stroke(frame, radius, visuals.bg_stroke, egui::StrokeKind::Inside);
    }
    response
}

/// Draw a translucent navigation chevron in a non-interactable, foreground Area
/// anchored to a window edge. Painted with line segments over a soft backdrop so
/// it stays visible on any page and doesn't depend on font glyph coverage.
fn nav_arrow(ctx: &egui::Context, id: &str, align: egui::Align2, offset: egui::Vec2, left: bool) {
    egui::Area::new(egui::Id::new(id))
        .anchor(align, offset)
        .order(egui::Order::Foreground)
        .interactable(false)
        .show(ctx, |ui| {
            let (rect, _) = ui.allocate_exact_size(egui::vec2(54.0, 84.0), egui::Sense::hover());
            let p = ui.painter();
            let c = rect.center();
            p.circle_filled(c, 27.0, egui::Color32::from_black_alpha(96));
            let stroke = egui::Stroke::new(5.0_f32, egui::Color32::from_white_alpha(205));
            let (dx, dy) = (10.0, 18.0);
            let (tip, back) = if left { (-dx, dx) } else { (dx, -dx) };
            p.line_segment(
                [c + egui::vec2(back, -dy), c + egui::vec2(tip, 0.0)],
                stroke,
            );
            p.line_segment([c + egui::vec2(tip, 0.0), c + egui::vec2(back, dy)], stroke);
        });
}

/// A soft drop shadow riding the dragged page's leading edge (page-flip swipe), cast
/// onto the revealed page beneath. `frac` is the seam x (0..1 of width); `si`'s sign
/// is the revealed side, magnitude the intensity. Painted on the background layer so
/// it sits over the page but under the chrome.
pub(crate) fn drag_shadow(ctx: &egui::Context, frac: f32, si: f32) {
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Background,
        egui::Id::new("drag_shadow"),
    ));
    let rect = ctx.content_rect();
    let seam_x = rect.left() + frac * rect.width();
    let w = 22.0;
    let far_x = if si > 0.0 { seam_x - w } else { seam_x + w };
    let dark = egui::Color32::from_black_alpha((si.abs() * 60.0).clamp(0.0, 255.0) as u8);
    let clear = egui::Color32::TRANSPARENT;
    let mut mesh = egui::Mesh::default();
    mesh.colored_vertex(egui::pos2(seam_x, rect.top()), dark);
    mesh.colored_vertex(egui::pos2(seam_x, rect.bottom()), dark);
    mesh.colored_vertex(egui::pos2(far_x, rect.top()), clear);
    mesh.colored_vertex(egui::pos2(far_x, rect.bottom()), clear);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(1, 3, 2);
    painter.add(mesh);
}

/// AI upscaling's color: the seekbar's AI strip and the top bar's "AI ✔" chip
/// once the page in view is upscaled, so the two read as one feature.
const AI_VIOLET: egui::Color32 = egui::Color32::from_rgb(170, 150, 255);

/// BandiView-style seekbar: a translucent pill floating above the bottom edge
/// with a track, a filled progress segment, and a circular handle. Click or drag
/// anywhere to jump; hovering previews the target page as "page / total". The
/// horizontal axis follows the reading direction — in RTL, page 0 is at the right
/// edge and the last page at the left (progress flows right-to-left).
fn seekbar_bar(ctx: &egui::Context, st: &mut UiState) {
    if st.seek_total <= 1 {
        return; // nothing to scrub
    }
    let total = st.seek_total;
    let last = (total - 1) as f32; // >= 1, so no divide-by-zero
    let rtl = st.seek_rtl;
    let index = st.seek_index.min(total - 1);

    egui::Area::new(egui::Id::new("seekbar"))
        .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -16.0))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            let bar_w = (ctx.content_rect().width() * 0.5).clamp(280.0, 640.0);
            egui::Frame::new()
                .fill(egui::Color32::from_black_alpha(150))
                .inner_margin(egui::Margin::symmetric(16, 9))
                .corner_radius(egui::CornerRadius::same(10))
                .show(ui, |ui| {
                    // A tall hit-rect: the whole bar is clickable/draggable, so
                    // height is the vertical click target — keep it generous.
                    let (rect, resp) = ui.allocate_exact_size(
                        egui::vec2(bar_w, 30.0),
                        egui::Sense::click_and_drag(),
                    );

                    let r = 11.0_f32; // handle radius
                    let x0 = rect.left() + r; // handle-center span, inset by the radius
                    let x1 = rect.right() - r;
                    let span = (x1 - x0).max(1.0);
                    let cy = rect.center().y;

                    // Direction-aware mapping between a page fraction and an x.
                    let x_of = |frac: f32| {
                        if rtl {
                            x1 - frac * span
                        } else {
                            x0 + frac * span
                        }
                    };
                    let page_at = |px: f32| {
                        let t = ((px - x0) / span).clamp(0.0, 1.0); // LTR fraction
                        let frac = if rtl { 1.0 - t } else { t };
                        (frac * last).round() as usize
                    };
                    let handle_x = x_of(index as f32 / last);

                    let p = ui.painter();
                    p.line_segment(
                        [egui::pos2(x0, cy), egui::pos2(x1, cy)],
                        egui::Stroke::new(8.0_f32, egui::Color32::from_white_alpha(60)),
                    );
                    // mpv-style cache bar: a thin strip just under the track marking
                    // which pages are buffered (the decode-ahead ready set). The
                    // pipeline keeps more pages ahead than behind, so the band sits
                    // asymmetrically around the handle.
                    let half = (span / last * 0.5).max(0.75); // half a page-step wide
                    // One page-step-wide tick per listed page, between `yt` and `yb`.
                    let ticks = |pages: &[usize], yt: f32, yb: f32, color: egui::Color32| {
                        for &i in pages {
                            if i >= total {
                                continue;
                            }
                            let xc = x_of(i as f32 / last);
                            let a = (xc - half).clamp(x0, x1);
                            let b = (xc + half).clamp(x0, x1);
                            p.rect_filled(
                                egui::Rect::from_min_max(egui::pos2(a, yt), egui::pos2(b, yb)),
                                0.0,
                                color,
                            );
                        }
                    };
                    // Faint wash: pages with an LQ preview thumbnail (the whole volume
                    // once warm). Same green as the HQ bar but barely-there, so it
                    // reads as a single cache bar with two intensities; the brighter
                    // HQ ticks draw on top. Muted + translucent so it reads as
                    // secondary info — never louder than the progress fill (alpha
                    // 190) or the handle.
                    let (yt, yb) = (cy + 6.0, cy + 8.0);
                    ticks(&st.seek_lq_buffered, yt, yb, egui::Color32::from_rgba_unmultiplied(120, 165, 140, 55));
                    ticks(&st.seek_buffered, yt, yb, egui::Color32::from_rgba_unmultiplied(120, 165, 140, 150));
                    // AI strip, mirrored above the track in its own violet, with the
                    // same intensity language: a faint wash where a model output is
                    // kept, dimmer ticks for pages queued/upscaling now, brighter
                    // ones where the upscaled image is the texture on hand. All
                    // empty unless upscaling is active, so nothing draws otherwise.
                    let (yt, yb) = (cy - 8.0, cy - 6.0);
                    let ai = |a| egui::Color32::from_rgba_unmultiplied(AI_VIOLET.r(), AI_VIOLET.g(), AI_VIOLET.b(), a);
                    ticks(&st.seek_sr_kept, yt, yb, ai(55));
                    ticks(&st.seek_sr_queued, yt, yb, ai(95));
                    ticks(&st.seek_sr_done, yt, yb, ai(170));
                    let start_x = if rtl { x1 } else { x0 };
                    p.line_segment(
                        [egui::pos2(start_x, cy), egui::pos2(handle_x, cy)],
                        egui::Stroke::new(8.0_f32, egui::Color32::from_white_alpha(190)),
                    );
                    p.circle_filled(egui::pos2(handle_x, cy), r, egui::Color32::WHITE);
                    p.circle_stroke(
                        egui::pos2(handle_x, cy),
                        r,
                        egui::Stroke::new(2.0_f32, egui::Color32::from_black_alpha(120)),
                    );

                    // Click or drag (live scrub) jumps to the page under the pointer.
                    if (resp.clicked() || resp.dragged())
                        && let Some(pos) = resp.interact_pointer_pos()
                    {
                        st.seek_request = Some(page_at(pos.x));
                    }
                    // Hover previews the *target* page (what a click would jump
                    // to). Drawn as our own overlay rather than egui's hover
                    // tooltip so it appears instantly (no hover delay) and the
                    // "N / total" text always stays on a single line.
                    if let Some(pos) = resp.hover_pos() {
                        let text = format!("{} / {}", page_at(pos.x) + 1, total);
                        egui::Area::new(egui::Id::new("seekbar_tip"))
                            .order(egui::Order::Tooltip)
                            .interactable(false)
                            .fixed_pos(pos + egui::vec2(10.0, -30.0))
                            .show(ctx, |ui| {
                                egui::Frame::new()
                                    .fill(egui::Color32::from_black_alpha(220))
                                    .inner_margin(egui::Margin::symmetric(8, 4))
                                    .corner_radius(egui::CornerRadius::same(5))
                                    .show(ui, |ui| {
                                        ui.add(
                                            egui::Label::new(
                                                egui::RichText::new(text)
                                                    .color(egui::Color32::WHITE),
                                            )
                                            .wrap_mode(egui::TextWrapMode::Extend),
                                        );
                                    });
                            });
                    }
                });
        });
}

/// BandiView-style mini controls for the animation in view (GIF or WebP): a small
/// translucent panel in the bottom-left with play/pause, frame stepping, a
/// `frame / total` readout, a click-to-seek progress bar, and a close button.
/// Playback continues while hidden; the `G` key (or this button) toggles it.
fn anim_panel(ctx: &egui::Context, st: &mut UiState) {
    if st.anim_total <= 1 {
        return; // a single-frame page has nothing to control
    }
    let total = st.anim_total;
    let frame = st.anim_frame.min(total - 1);
    let last = (total - 1) as f32; // >= 1

    egui::Area::new(egui::Id::new("anim_panel"))
        .anchor(egui::Align2::LEFT_BOTTOM, egui::vec2(16.0, -16.0))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(egui::Color32::from_black_alpha(160))
                .inner_margin(egui::Margin::symmetric(10, 6))
                .corner_radius(egui::CornerRadius::same(9))
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    ui.visuals_mut().override_text_color =
                        Some(egui::Color32::from_white_alpha(235));
                    ui.horizontal(|ui| {
                        // Play/pause — only for an actual animation (GIF/WebP).
                        // `.ico` layers are static, so the button is omitted and the
                        // user just steps with < / > and the seek bar.
                        if st.anim_is_animation {
                            // A fixed-size button with a hand-painted icon (play
                            // triangle / pause bars). Same width in both states — no
                            // reflow on toggle — and independent of glyph fonts.
                            let bh = ui.spacing().interact_size.y;
                            let btn = ui.add_sized(egui::vec2(bh * 1.4, bh), egui::Button::new(""));
                            {
                                let c = btn.rect.center();
                                let col = egui::Color32::from_white_alpha(235);
                                let p = ui.painter();
                                if st.anim_playing {
                                    // Pause — two equal vertical bars.
                                    let bw = (bh * 0.15).max(2.5);
                                    let bar = egui::vec2(bw, bh * 0.5);
                                    let off = bw * 0.5 + bh * 0.07;
                                    for s in [-1.0_f32, 1.0] {
                                        p.rect_filled(
                                            egui::Rect::from_center_size(
                                                egui::pos2(c.x + s * off, c.y),
                                                bar,
                                            ),
                                            egui::CornerRadius::same(1),
                                            col,
                                        );
                                    }
                                } else {
                                    // Play — right-pointing triangle.
                                    let r = bh * 0.28;
                                    p.add(egui::Shape::convex_polygon(
                                        vec![
                                            egui::pos2(c.x - r * 0.7, c.y - r),
                                            egui::pos2(c.x - r * 0.7, c.y + r),
                                            egui::pos2(c.x + r, c.y),
                                        ],
                                        col,
                                        egui::Stroke::NONE,
                                    ));
                                }
                            }
                            if btn
                                .on_hover_text(if st.anim_playing {
                                    tr().pause
                                } else {
                                    tr().play
                                })
                                .clicked()
                            {
                                st.anim_req_toggle_play = true;
                            }
                        }
                        if ui.button("<").on_hover_text(tr().prev_frame).clicked() {
                            st.anim_req_step = -1;
                        }
                        ui.label(
                            egui::RichText::new(format!("{} / {}", frame + 1, total))
                                .monospace()
                                .color(egui::Color32::WHITE),
                        );
                        if ui.button(">").on_hover_text(tr().next_frame).clicked() {
                            st.anim_req_step = 1;
                        }

                        // Click/drag the progress track to seek to a frame.
                        let (rect, resp) = ui.allocate_exact_size(
                            egui::vec2(96.0, 14.0),
                            egui::Sense::click_and_drag(),
                        );
                        let x0 = rect.left() + 3.0;
                        let x1 = rect.right() - 3.0;
                        let span = (x1 - x0).max(1.0);
                        let cy = rect.center().y;
                        let hx = x0 + (frame as f32 / last) * span;
                        {
                            let p = ui.painter();
                            p.line_segment(
                                [egui::pos2(x0, cy), egui::pos2(x1, cy)],
                                egui::Stroke::new(5.0_f32, egui::Color32::from_white_alpha(55)),
                            );
                            p.line_segment(
                                [egui::pos2(x0, cy), egui::pos2(hx, cy)],
                                egui::Stroke::new(5.0_f32, egui::Color32::from_white_alpha(200)),
                            );
                            p.circle_filled(egui::pos2(hx, cy), 5.0, egui::Color32::WHITE);
                        }
                        if (resp.clicked() || resp.dragged())
                            && let Some(pos) = resp.interact_pointer_pos()
                        {
                            let t = ((pos.x - x0) / span).clamp(0.0, 1.0);
                            st.anim_req_seek = Some((t * last).round() as usize);
                        }

                        if ui.button("×").on_hover_text(tr().hide_anim).clicked() {
                            st.anim_req_hide = true;
                        }
                    });
                });
        });
}

#[allow(deprecated)]
pub fn chrome(
    root: &mut egui::Ui,
    st: &mut UiState,
    lib: &Library,
    libctx: &LibCtx,
    library_view: bool,
) {
    // Panels go in the root `Ui` (egui 0.36); Areas and Windows still take the
    // `Context`, which is a cheap shared handle.
    let ctx = &root.ctx().clone();
    // Not resizable, so `show_collapsible` never flips this (nor leaves a grab
    // handle when collapsed) — it is the old `show_animated`.
    let mut show_bar = st.show_bar;
    let bar = egui::Panel::top("top_bar").show_collapsible(root, &mut show_bar, |ui| {
        ui.horizontal(|ui| {
            if ui.button(tr().open_folder).clicked()
                && let Some(p) = rfd::FileDialog::new()
                    .set_title(tr().dlg_open_folder)
                    .pick_folder()
            {
                st.pending_open = Some(p);
            }
            if ui.button(tr().open_file).clicked()
                && let Some(p) = rfd::FileDialog::new()
                    .set_title(tr().dlg_open_file)
                    .add_filter(
                        tr().dlg_filter,
                        &[
                            "cbz", "cbr", "zip", "rar", "7z", "cb7", "png", "jpg", "jpeg", "webp",
                            "gif", "bmp", "avif", "jxl", "psd", "ico",
                        ],
                    )
                    .pick_file()
            {
                st.pending_open = Some(p);
            }
            // Going *to* the library only makes sense with a warm book; the way *back*
            // is the descriptive "Resume <book>" button on the right (added below),
            // mirroring the Android shell. (Setting the library lives in the library
            // view's "Change library…", not here — it's rare.)
            if st.reader_open && !library_view && ui.button(tr().library).clicked() {
                st.req_toggle_library = true;
            }
            if st.reader_open && !library_view && st.open_is_komga && ui.button(tr().komga.series_button).on_hover_text(tr().komga.series_button_tip).clicked() {
                st.req_komga_series = true;
            }
            ui.separator();
            // Frequently-changed, per-book view controls keep quick top-bar buttons;
            // set-and-forget options (theme / resume / page-turn / …) live behind ⚙ Settings.
            // They act on the open book, so they're hidden on the library grid.
            if !library_view {
                if ui.button((tr().dir_button)(st.dir_label)).clicked() {
                    st.req_toggle_dir = true;
                }
                if ui.button((tr().fit_button)(st.fit_label)).clicked() {
                    st.req_cycle_fit = true;
                }
                if ui.button((tr().layout_button)(st.layout_label)).clicked() {
                    st.req_toggle_layout = true;
                }
            }
            if ui
                .button(tr().settings)
                .on_hover_text(tr().settings_tip)
                .clicked()
            {
                st.settings_open = !st.settings_open;
            }
            if ui
                .button(tr().hotkeys.title)
                .on_hover_text(tr().hotkeys.button_hint)
                .clicked()
            {
                st.hotkeys_open = !st.hotkeys_open;
            }
            if ui.button(tr().help).clicked() {
                st.help_open = !st.help_open;
            }
            if !library_view && st.sr_available && st.reader_open {
                sr_chip(ui, st);
            }
            if let Some(v) = st.update_version.clone() {
                if st.updating {
                    ui.label(
                        egui::RichText::new(tr().updating)
                            .color(egui::Color32::from_rgb(130, 200, 130)),
                    );
                } else if st.update_failed {
                    ui.label(
                        egui::RichText::new(tr().update_failed)
                            .color(egui::Color32::from_rgb(220, 130, 130)),
                    )
                    .on_hover_text(tr().update_failed_tip);
                } else if ui
                    .button(
                        egui::RichText::new((tr().update_to)(&v))
                            .color(egui::Color32::from_rgb(140, 225, 140)),
                    )
                    .on_hover_text((tr().update_tip)(&v))
                    .clicked()
                {
                    st.req_update = true;
                }
            }
            ui.separator();
            if library_view {
                // The page indicator / volume name describe the open book, not the grid,
                // so on the library they're replaced by a one-click "Resume <book>" back
                // to the reader (shown only with a warm book — the library is the home,
                // so there's nothing to return to otherwise). Mirrors the Android shell.
                if st.reader_open {
                    let label = match &st.opened {
                        Some(p) => {
                            let name = p
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or_else(|| p.to_str().unwrap_or(""));
                            // Clip by display width (titles are often CJK, twice as
                            // wide) so a long name can't push the other header
                            // buttons off-screen.
                            let clip = yosh_engine::i18n::truncate_cols(name, 24);
                            format!(
                                "{}  {}",
                                egui_phosphor::fill::BOOK_OPEN,
                                (tr().resume_book)(&clip)
                            )
                        }
                        None => format!("{}  {}", egui_phosphor::fill::BOOK_OPEN, tr().resume),
                    };
                    if ui.button(label).clicked() {
                        st.req_toggle_library = true;
                    }
                }
            } else {
                if !st.status.is_empty() {
                    ui.label(&st.status);
                    ui.separator();
                }
                if st.reader_open && st.seek_total > 0 {
                    let mut page = st.seek_index.saturating_add(1).min(st.seek_total);
                    let resp = ui.add(
                        egui::DragValue::new(&mut page)
                            .range(1..=st.seek_total)
                            .speed(1.0)
                            .prefix("Page "),
                    );
                    if resp.changed() {
                        st.req_jump_page = Some(page.saturating_sub(1));
                    }
                    ui.separator();
                }
                match &st.opened {
                    Some(p) => {
                        let short = p
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or_else(|| p.to_str().unwrap_or(""));
                        ui.label(short)
                    }
                    None => ui.label(tr().no_volume_open),
                };
            }
        });
    });
    // Report the bar's measured height back to the app, which reserves that much
    // space above the page. `show_collapsible` returns None while the panel is fully
    // collapsed, and animates the height while it opens/closes — the app only
    // *uses* this when the bar is pinned (windowed), so the animating value never
    // reaches the decode target. Physical px: the reader's viewport is physical.
    st.bar_px = bar.map_or(0.0, |b| b.response.rect.height() * ctx.pixels_per_point());

    if st.help_open {
        let t = tr();
        // Help is a reference sheet. Keep it scrollable and bounded so the
        // customized binding list stays usable on short screens.
        let screen = ctx.content_rect();
        let max_h = screen.height() - 48.0;
        let default_h = max_h.min(640.0);
        let max_w = screen.width();
        let default_w = max_w.min(480.0);
        // Fixed id: egui keys a window by its title, which changes with the language.
        egui::Window::new(t.help_title)
            .id(egui::Id::new("help_window"))
            .collapsible(false)
            .resizable(true)
            .default_size(egui::vec2(default_w, default_h))
            .max_size(egui::vec2(max_w, max_h))
            .open(&mut st.help_open)
            .show(ctx, |ui| {
                // Help is read-only reference text; dragging it must not leave a
                // persistent text-selection highlight behind.
                ui.style_mut().interaction.selectable_labels = false;
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new(concat!("yosh ", env!("CARGO_PKG_VERSION")))
                                .color(egui::Color32::from_gray(140)),
                        );
                        // Keyboard lines derive from the live HotkeyMap, so the
                        // help always matches the user's (possibly customized)
                        // bindings.
                        for category in crate::hotkeys::Category::ALL {
                            ui.heading(category.label());
                            for action in category.actions() {
                                let bindings = st.hotkeys.bindings_for(*action);
                                let keys = if bindings.is_empty() {
                                    "—".to_string()
                                } else {
                                    bindings
                                        .iter()
                                        .map(|b| b.label())
                                        .collect::<Vec<_>>()
                                        .join(" / ")
                                };
                                ui.label(format!("{keys}   {}", action.label()));
                            }
                            ui.separator();
                        }
                        ui.heading(t.hotkeys.mouse_touch);
                        ui.label(t.hotkeys.click_edges);
                        ui.label(t.hotkeys.double_click);
                        ui.label(t.hotkeys.drag_zoom);
                        ui.label(t.hotkeys.drop_files);
                        ui.separator();
                        ui.label(egui::RichText::new(t.hotkeys.help_footer).weak().small());
                    });
            });
    }

    settings_window(ctx, st);
    crate::profile_editor::show(ctx, st);
    hotkeys_window(ctx, st);
    st.komga.show(ctx);
    page_jump_window(ctx, st);

    if st.info_open && !library_view && !st.info.is_empty() {
        // Sit just under the bar, whatever height it actually is (it was a
        // hardcoded 44.0, which drifts with theme/DPI/font changes). `bar_px` is
        // physical; egui positions in points.
        let below_bar = st.bar_px / ctx.pixels_per_point() + 4.0;
        egui::Area::new(egui::Id::new("info_overlay"))
            .fixed_pos(egui::pos2(12.0, below_bar))
            .interactable(false)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(egui::Color32::from_black_alpha(190))
                    .inner_margin(egui::Margin::same(8))
                    .corner_radius(egui::CornerRadius::same(6))
                    .show(ui, |ui| {
                        egui::Grid::new("info_grid")
                            .num_columns(2)
                            .spacing([14.0, 3.0])
                            .show(ui, |ui| {
                                for (k, v_opt) in &st.info {
                                    if let Some(v) = v_opt {
                                        // An empty pair separates the two halves of a
                                        // spread — draw a rule rather than a blank row.
                                        if k.is_empty() && v.is_empty() {
                                            ui.separator();
                                            ui.separator();
                                            ui.end_row();
                                            continue;
                                        }
                                        ui.label(
                                            egui::RichText::new(k)
                                                .color(egui::Color32::from_gray(150)),
                                        );
                                        ui.label(
                                            egui::RichText::new(v)
                                                .color(egui::Color32::WHITE)
                                                .monospace(),
                                        );
                                        ui.end_row();
                                    }
                                }
                                // Live view state (refreshed every frame, not cached with the page).
                                ui.label(
                                    egui::RichText::new(tr().info_zoom)
                                        .color(egui::Color32::from_gray(150)),
                                );
                                ui.label(
                                    egui::RichText::new(format!("{:.2}%", st.zoom_pct))
                                        .color(egui::Color32::WHITE)
                                        .monospace(),
                                );
                                ui.end_row();
                                if let Some((vy, glide)) = st.touch_fling {
                                    ui.label(
                                        egui::RichText::new(tr().info_touch)
                                            .color(egui::Color32::from_gray(150)),
                                    );
                                    ui.label(
                                        egui::RichText::new((tr().info_fling)(vy, glide))
                                            .color(egui::Color32::WHITE)
                                            .monospace(),
                                    );
                                    ui.end_row();
                                }
                                if !st.resize_path.is_empty() {
                                    ui.label(
                                        egui::RichText::new(tr().info_resize)
                                            .color(egui::Color32::from_gray(150)),
                                    );
                                    ui.label(
                                        egui::RichText::new(&st.resize_path)
                                            .color(egui::Color32::WHITE)
                                            .monospace(),
                                    );
                                    ui.end_row();
                                }
                                if !st.sr_model.is_empty() {
                                    ui.label(
                                        egui::RichText::new(tr().info_ai_model)
                                            .color(egui::Color32::from_gray(150)),
                                    );
                                    ui.label(
                                        egui::RichText::new(&st.sr_model)
                                            .color(egui::Color32::WHITE)
                                            .monospace(),
                                    );
                                    ui.end_row();
                                } else if let Some(why) = sr_skip_reason(st) {
                                    ui.label(
                                        egui::RichText::new(tr().info_ai_model)
                                            .color(egui::Color32::from_gray(150)),
                                    );
                                    ui.label(egui::RichText::new(why).color(egui::Color32::from_gray(190)));
                                    ui.end_row();
                                }
                            });
                    });
            });
    }

    // AI upscaling at work on the page in view: a small corner spinner (not the
    // centered loading overlay — the page is already on screen, this only says a
    // sharper one is coming), so it reads the same in fullscreen with no top bar.
    if !library_view
        && st.sr_book_on
        && let Some(s @ (SrViewState::Working | SrViewState::Preparing)) = &st.sr_state
    {
        let text = if *s == SrViewState::Working { tr().sr_working } else { tr().sr_preparing };
        egui::Area::new(egui::Id::new("sr_busy"))
            .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-14.0, -14.0))
            .order(egui::Order::Foreground)
            .interactable(false)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(egui::Color32::from_black_alpha(150))
                    .inner_margin(egui::Margin::symmetric(10, 6))
                    .corner_radius(egui::CornerRadius::same(6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.add(egui::Spinner::new().size(13.0).color(egui::Color32::WHITE));
                            ui.label(egui::RichText::new(text).color(egui::Color32::WHITE).size(13.0));
                        });
                    });
            });
    }

    // Centered loading indicator: shown while the current page is still decoding
    // (e.g. seeking quickly through very high-resolution pages). The previous
    // page stays on screen beneath it; this just signals the next one is coming.
    if st.loading && !library_view {
        egui::Area::new(egui::Id::new("loading_overlay"))
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .interactable(false)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(egui::Color32::from_black_alpha(180))
                    .inner_margin(egui::Margin::same(16))
                    .corner_radius(egui::CornerRadius::same(10))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.add(egui::Spinner::new().size(22.0));
                            ui.add_space(8.0);
                            ui.label(
                                egui::RichText::new(tr().loading)
                                    .color(egui::Color32::WHITE)
                                    .size(15.0),
                            );
                        });
                    });
            });
    }

    // Centered failure notice: the current page's decode errored (unsupported or
    // corrupt). Replaces the spinner so a bad page doesn't appear to load forever.
    // Names the file and shows the decoder's error so it's clear which page / why.
    if let Some((name, reason)) = &st.failed
        && !library_view
    {
        egui::Area::new(egui::Id::new("failed_overlay"))
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .interactable(false)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(egui::Color32::from_black_alpha(190))
                    .inner_margin(egui::Margin::same(16))
                    .corner_radius(egui::CornerRadius::same(10))
                    .show(ui, |ui| {
                        ui.vertical_centered(|ui| {
                            ui.label(
                                egui::RichText::new((tr().couldnt_open)(name))
                                    .color(egui::Color32::WHITE)
                                    .size(15.0),
                            );
                            ui.label(
                                egui::RichText::new(reason)
                                    .color(egui::Color32::from_gray(170))
                                    .size(12.0),
                            );
                        });
                    });
            });
    }

    // Transient toast (boundary reached, zoom level). Floats near the bottom,
    // above the seekbar's reveal zone; auto-cleared by the app after a moment.
    if let Some(msg) = &st.toast
        && !library_view
    {
        // Bottom-anchored, so extra lines (the "(Fit window)" suffix) grow upward
        // and would shove the first "Zoom %" line higher than a one-line toast.
        // Nudge the bubble down by one row per extra line so the first line stays
        // at a fixed height as you step through zoom levels.
        let extra = msg.matches('\n').count() as f32;
        let row_h = ctx.fonts_mut(|f| f.row_height(&egui::FontId::proportional(15.0)));
        egui::Area::new(egui::Id::new("toast"))
            .anchor(
                egui::Align2::CENTER_BOTTOM,
                egui::vec2(0.0, -96.0 + extra * row_h),
            )
            .order(egui::Order::Foreground)
            .interactable(false)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(egui::Color32::from_black_alpha(205))
                    .inner_margin(egui::Margin::symmetric(16, 9))
                    .corner_radius(egui::CornerRadius::same(8))
                    .show(ui, |ui| {
                        // Extend = never auto-wrap (only explicit '\n' breaks lines,
                        // e.g. the "(Fit window)" suffix), so egui can't newline the
                        // toast inconsistently. Center-align so the "Zoom %" line
                        // stays put across zoom levels.
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(msg)
                                    .color(egui::Color32::WHITE)
                                    .size(15.0),
                            )
                            .wrap_mode(egui::TextWrapMode::Extend)
                            .halign(egui::Align::Center),
                        );
                    });
            });
    }

    // Page-flip affordance: a chevron at whichever edge the cursor hovers.
    if st.hover_left {
        nav_arrow(
            ctx,
            "nav_arrow_left",
            egui::Align2::LEFT_CENTER,
            egui::vec2(20.0, 0.0),
            true,
        );
    }
    if st.hover_right {
        nav_arrow(
            ctx,
            "nav_arrow_right",
            egui::Align2::RIGHT_CENTER,
            egui::vec2(-20.0, 0.0),
            false,
        );
    }

    if st.seek_show {
        match st.seek_style {
            SeekbarStyle::Bar => seekbar_bar(ctx, st),
        }
    }

    if st.anim_show && !library_view {
        anim_panel(ctx, st);
    }

    if library_view {
        egui::CentralPanel::default().show(root, |ui| {
            library_sections(ui, st, lib, libctx);
        });
    }
}

fn page_jump_window(ctx: &egui::Context, st: &mut UiState) {
    if !st.jump_open || st.seek_total == 0 {
        return;
    }
    let mut open = true;
    let mut submit = false;
    egui::Window::new("Jump to page")
        .collapsible(false)
        .resizable(false)
        .open(&mut open)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label("Page");
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut st.jump_text)
                        .desired_width(72.0)
                        .hint_text("1"),
                );
                resp.request_focus();
                ui.label(format!("/ {}", st.seek_total));
                if ui.button("Go").clicked() || ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                    submit = true;
                }
            });
        });

    if submit && let Ok(page) = st.jump_text.trim().parse::<usize>() {
        let page = page.clamp(1, st.seek_total);
        st.req_jump_page = Some(page - 1);
        open = false;
    }
    st.jump_open = open;
}

/// The Settings panel (top-bar ⚙ button): a full mirror of the Android view-options
/// popup (`yosh-android` `options_popup`). Frequently-changed view controls
/// (direction/layout/fit) also have quick top-bar buttons; the set-and-forget ones
/// (page-turn / resume / theme / performance) live only here. Each control sets a
/// `req_*` flag that the app drains after the frame. `.open` takes a local copy so
/// the body can still borrow `st` for the controls.
/// Every autolevel parameter, under a collapsing header; any change becomes one request.
fn levels_options(ui: &mut egui::Ui, st: &mut UiState) {
    let t = &tr().levels;
    let mut o = st.levels;
    ui.add_enabled_ui(st.auto_levels, |ui| {
        ui.collapsing(t.advanced, |ui| {
            egui::Grid::new("levels_options").num_columns(2).spacing([10.0, 4.0]).show(ui, |ui| {
                let drag_u8 = |ui: &mut egui::Ui, label: &str, tip: &str, v: &mut u8| {
                    ui.label(label).on_hover_text(tip);
                    ui.add(egui::DragValue::new(v).range(0..=255)).on_hover_text(tip);
                    ui.end_row();
                };
                drag_u8(ui, t.upper_limit, t.upper_limit_tip, &mut o.upper_limit);
                for (label, tip, v) in
                    [(t.peak_percentage, t.peak_percentage_tip, &mut o.peak_percentage), (t.peak_prominence, t.peak_prominence_tip, &mut o.peak_prominence)]
                {
                    ui.label(label).on_hover_text(tip);
                    ui.add(egui::DragValue::new(v).range(0.0..=100.0).speed(0.05).max_decimals(2)).on_hover_text(tip);
                    ui.end_row();
                }
                ui.label(t.median_filter).on_hover_text(t.median_filter_tip);
                ui.checkbox(&mut o.median_filter, "").on_hover_text(t.median_filter_tip);
                ui.end_row();
                drag_u8(ui, t.lower_limit, t.lower_limit_tip, &mut o.lower_limit);
                drag_u8(ui, t.upper_bound, t.upper_bound_tip, &mut o.upper_bound);
                ui.label(t.peak_offset).on_hover_text(t.peak_offset_tip);
                ui.add(egui::DragValue::new(&mut o.peak_offset).range(-255..=255)).on_hover_text(t.peak_offset_tip);
                ui.end_row();
                drag_u8(ui, t.tolerance, t.tolerance_tip, &mut o.tolerance);
                ui.label(t.auto_gamma).on_hover_text(t.auto_gamma_tip);
                ui.checkbox(&mut o.auto_gamma, "").on_hover_text(t.auto_gamma_tip);
                ui.end_row();
                ui.add_enabled_ui(!o.auto_gamma, |ui| ui.label(t.gamma).on_hover_text(t.gamma_tip));
                ui.add_enabled(!o.auto_gamma, egui::DragValue::new(&mut o.gamma).range(0.1..=5.0).speed(0.01).max_decimals(2)).on_hover_text(t.gamma_tip);
                ui.end_row();
                ui.label(t.book_fallback).on_hover_text(t.book_fallback_tip);
                ui.checkbox(&mut o.book_fallback, "").on_hover_text(t.book_fallback_tip);
                ui.end_row();
            });
            if ui.button(t.reset).clicked() {
                o = Default::default();
            }
        });
    });
    // `book_black` is the shell's (a scan result), never something the controls edit.
    o.book_black = st.levels.book_black;
    if o != st.levels {
        st.req_set_levels = Some(o);
    }
}

fn settings_window(ctx: &egui::Context, st: &mut UiState) {
    if !st.settings_open {
        return;
    }
    let mut open = true;
    let t = tr();
    let max_h = (ctx.content_rect().height() - 80.0).max(200.0);
    // Fixed id: egui keys a window by its title, which changes with the language.
    egui::Window::new(t.settings)
        .id(egui::Id::new("settings_window"))
        .collapsible(false)
        .resizable(true)
        .open(&mut open)
        .max_height(max_h)
        .show(ctx, |ui| {
          // The panel keeps growing (AI upscaling, hotkeys, Komga…): scroll it instead of
          // letting it run off the bottom of the window.
          egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            // Settings is a control surface, not copyable document text. Leaving
            // label selection on here lets a drag keep a text-selection highlight
            // alive across the panel; option buttons still show their active value.
            ui.style_mut().interaction.selectable_labels = false;
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 8.0);

            ui.label(egui::RichText::new(t.reading_mode).strong());
            ui.horizontal(|ui| {
                if ui.selectable_label(!st.scroll_on, t.page_flip).clicked() && st.scroll_on {
                    st.req_toggle_scroll = true;
                }
                if ui.selectable_label(st.scroll_on, t.scroll).clicked() && !st.scroll_on {
                    st.req_toggle_scroll = true;
                }
            });
            // Same live-apply / save-on-release idiom as the spine slider below.
            // Always enabled: the mode it applies to is the row directly above, and
            // greying it out would only hide the setting from whoever came looking.
            let mut speed = st.scroll_speed;
            let r = ui.add(
                egui::Slider::new(&mut speed, 0.25..=3.0)
                    .custom_formatter(|v, _| format!("{v:.2}×"))
                    .text(t.scroll_speed),
            );
            if r.changed() {
                st.req_scroll_speed = Some(speed);
                if !r.dragged() {
                    st.req_scroll_speed_save = true;
                }
            }
            if r.drag_stopped() {
                st.req_scroll_speed_save = true;
            }
            ui.label(egui::RichText::new(t.scroll_speed_hint).weak().small());

            ui.label(egui::RichText::new(t.reading_direction).strong());
            ui.horizontal(|ui| {
                if ui.selectable_label(!st.dir_rtl, t.dir_ltr).clicked() && st.dir_rtl {
                    st.req_toggle_dir = true;
                }
                if ui.selectable_label(st.dir_rtl, t.dir_rtl).clicked() && !st.dir_rtl {
                    st.req_toggle_dir = true;
                }
            });

            ui.label(egui::RichText::new(t.page_layout).strong());
            ui.horizontal(|ui| {
                if ui.selectable_label(!st.layout_spread, t.single).clicked() && st.layout_spread {
                    st.req_toggle_layout = true;
                }
                if ui.selectable_label(st.layout_spread, t.two_page).clicked() && !st.layout_spread
                {
                    st.req_toggle_layout = true;
                }
            });
            // Pairing parity only matters in a spread.
            if st.layout_spread
                && ui
                    .button(t.shift_page_pairing)
                    .on_hover_text(t.pairing_tip)
                    .clicked()
            {
                st.req_toggle_pairing = true;
            }

            ui.label(egui::RichText::new(t.fit).strong());
            ui.horizontal(|ui| {
                for (i, text) in [t.fit_window_opt, t.fit_width_opt, t.fit_height_opt, "1:1"]
                    .iter()
                    .enumerate()
                {
                    if ui.selectable_label(st.fit_mode == i as u8, *text).clicked() {
                        st.req_set_fit = Some(i as u8);
                    }
                }
            });

            // Sits directly under the fit radios because it *modifies* them: it
            // bounds every fit at 100% native rather than being a mode of its own.
            ui.label(egui::RichText::new(t.stretch_small_pages).strong());
            ui.horizontal(|ui| {
                if ui.selectable_label(st.stretch_on, t.on).clicked() && !st.stretch_on {
                    st.req_toggle_stretch = true;
                }
                if ui.selectable_label(!st.stretch_on, t.off).clicked() && st.stretch_on {
                    st.req_toggle_stretch = true;
                }
            });
            ui.label(egui::RichText::new(t.stretch_hint_key).weak().small());

            ui.label(egui::RichText::new(t.rotation).strong());
            if ui.button((t.rotate_now)(st.rotation as u32 * 90)).clicked() {
                st.req_rotate = true;
            }

            ui.separator();

            ui.label(egui::RichText::new(t.page_turn_animation).strong());
            ui.horizontal(|ui| {
                if ui.selectable_label(st.transition_on, t.on).clicked() && !st.transition_on {
                    st.req_toggle_transition = true;
                }
                if ui.selectable_label(!st.transition_on, t.off).clicked() && st.transition_on {
                    st.req_toggle_transition = true;
                }
            });

            ui.label(egui::RichText::new(t.spine_shadow_two_page).strong());
            ui.horizontal(|ui| {
                if ui.selectable_label(st.spine_shadow_on, t.on).clicked() && !st.spine_shadow_on {
                    st.req_spine_toggle = true;
                }
                if ui.selectable_label(!st.spine_shadow_on, t.off).clicked() && st.spine_shadow_on {
                    st.req_spine_toggle = true;
                }
            });
            ui.label(egui::RichText::new(t.spine_hint).weak().small());
            // The slider edits a local copy; only a real change raises the request
            // (the app owns the setting and drains it after the frame). The value
            // applies live per change, but the config write waits for the drag to
            // end — a non-drag change (keyboard) saves immediately.
            let mut strength = st.spine_shadow_strength;
            let r = ui.add_enabled(
                st.spine_shadow_on,
                egui::Slider::new(&mut strength, 0.0..=1.0)
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                    .text(t.strength),
            );
            if r.changed() {
                st.req_spine_strength = Some(strength);
                if !r.dragged() {
                    st.req_spine_save = true;
                }
            }
            if r.drag_stopped() {
                st.req_spine_save = true;
            }

            let mut width = st.spine_shadow_width;
            let r = ui.add_enabled(
                st.spine_shadow_on,
                egui::Slider::new(&mut width, 0.25..=1.0)
                    .step_by(0.05)
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                    .text(t.spine_shadow_width),
            );
            if r.changed() {
                st.req_spine_width = Some(width);
                if !r.dragged() {
                    st.req_spine_save = true;
                }
            }
            if r.drag_stopped() {
                st.req_spine_save = true;
            }

            ui.label(egui::RichText::new(t.resume_on_startup).strong());
            ui.horizontal(|ui| {
                if ui.selectable_label(st.resume_on_startup, t.on).clicked()
                    && !st.resume_on_startup
                {
                    st.req_toggle_resume = true;
                }
                if ui.selectable_label(!st.resume_on_startup, t.off).clicked()
                    && st.resume_on_startup
                {
                    st.req_toggle_resume = true;
                }
            });

            if st.resume_on_startup {
                ui.label(egui::RichText::new(t.resume_start_at_first_page).strong());
                ui.horizontal(|ui| {
                    if ui
                        .selectable_label(st.resume_start_at_first_page, t.on)
                        .clicked()
                        && !st.resume_start_at_first_page
                    {
                        st.req_toggle_resume_start_at_first_page = true;
                    }
                    if ui
                        .selectable_label(!st.resume_start_at_first_page, t.off)
                        .clicked()
                        && st.resume_start_at_first_page
                    {
                        st.req_toggle_resume_start_at_first_page = true;
                    }
                });
            }

            // A dropdown, not a row of buttons: the list only grows. Each language is
            // listed in its own script, so it's findable whatever the UI is showing.
            ui.label(egui::RichText::new(t.language).strong());
            egui::ComboBox::from_id_salt("language")
                .selected_text(yosh_engine::i18n::lang_pref_label(st.lang_pref))
                .width(200.0)
                .show_ui(ui, |ui| {
                    if ui
                        .selectable_label(st.lang_pref.is_none(), t.lang_system)
                        .clicked()
                    {
                        st.req_set_lang = Some(None);
                    }
                    for l in yosh_engine::i18n::Lang::ALL {
                        if ui
                            .selectable_label(st.lang_pref == Some(l), l.native_name())
                            .clicked()
                        {
                            st.req_set_lang = Some(Some(l));
                        }
                    }
                });

            ui.label(egui::RichText::new(t.theme).strong());
            ui.horizontal(|ui| {
                for (t, text) in [
                    (crate::config::ThemePref::System, t.theme_system),
                    (crate::config::ThemePref::Light, t.theme_light),
                    (crate::config::ThemePref::Dark, t.theme_dark),
                ] {
                    if ui.selectable_label(st.theme == t, text).clicked() {
                        st.req_set_theme = Some(t);
                    }
                }
            });

            // How hard the decode pipeline is allowed to work. `Auto` follows the
            // power source (full budget on mains, throttled on battery); the rest
            // pin a tier. Same four choices and wording as the Android shell.
            ui.label(egui::RichText::new(t.performance).strong());
            ui.horizontal(|ui| {
                for (p, text) in [
                    (crate::config::PerfPref::Auto, t.perf_auto),
                    (crate::config::PerfPref::Low, t.perf_low),
                    (crate::config::PerfPref::Mid, t.perf_mid),
                    (crate::config::PerfPref::High, t.perf_high),
                ] {
                    if ui.selectable_label(st.perf == p, text).clicked() {
                        st.req_set_perf = Some(p);
                    }
                }
            });
            // Under Auto, spell out what it resolved to — otherwise the setting is
            // the only one in the panel whose effect is invisible.
            if st.perf == crate::config::PerfPref::Auto && !st.perf_auto.is_empty() {
                ui.label(egui::RichText::new(&st.perf_auto).weak().small());
            }

            ui.label(egui::RichText::new(t.color_page_detection).strong());
            ui.horizontal(|ui| {
                for (mode, text) in [
                    (crate::config::ColorDetectionPref::Off, t.off),
                    (
                        crate::config::ColorDetectionPref::Traditional,
                        t.color_detection_traditional,
                    ),
                    (crate::config::ColorDetectionPref::Ml, t.color_detection_ml),
                    (
                        crate::config::ColorDetectionPref::Ogsox,
                        t.color_detection_ogsox,
                    ),
                ] {
                    let enabled = match mode {
                        crate::config::ColorDetectionPref::Ml => {
                            yosh_engine::decode::ml_color_detection_available()
                        }
                        crate::config::ColorDetectionPref::Ogsox => {
                            yosh_engine::decode::ogsox_color_detection_available()
                        }
                        _ => true,
                    };
                    let response = ui.add_enabled(
                        enabled,
                        egui::Button::selectable(st.color_detection == mode, text),
                    );
                    if response.clicked() {
                        st.req_set_color_detection = Some(mode);
                    }
                    if !enabled {
                        response.on_hover_text(t.color_detection_weights_missing);
                    }
                }
            });
            // Runs after the detection above, on the pages it calls gray.
            if ui.checkbox(&mut st.auto_levels.clone(), t.auto_levels).on_hover_text(t.auto_levels_hint).clicked() {
                st.req_set_auto_levels = Some(!st.auto_levels);
            }
            levels_options(ui, st);

            ui.separator();
            if ui.button(tr().komga.settings_button).clicked() {
                st.komga.open = true;
            }
            if ui
                .button(tr().hotkeys.configure_button)
                .on_hover_text(tr().hotkeys.configure_hint)
                .clicked()
            {
                st.hotkeys_open = true;
            }

            // AI upscaling — an optional add-on, off by default. The status line
            // says whether it's installed and what it runs on.
            ui.label(egui::RichText::new(t.ai_upscaling).strong())
                .on_hover_text(t.upscale_pages);
            // Until the add-on is installed there is nothing to switch on: only the
            // hint and the install button below.
            if st.addon_present {
                ui.horizontal(|ui| {
                    if ui.selectable_label(st.upscale, t.on).clicked() && !st.upscale {
                        st.req_set_upscale = Some(true);
                    }
                    if ui.selectable_label(!st.upscale, t.off).clicked() && st.upscale {
                        st.req_set_upscale = Some(false);
                    }
                    if st.upscale {
                        use crate::config::UpscaleBackend as B;
                        ui.separator();
                        let choices: &[(B, &str)] = if cfg!(windows) {
                            &[
                                (B::Auto, t.auto),
                                (B::DirectMl, "DirectML"),
                                (B::TensorRt, "TensorRT"),
                                (B::TensorRtRtx, "TensorRT-RTX"),
                            ]
                        } else {
                            &[(B::Auto, t.auto), (B::TensorRt, "TensorRT")]
                        };
                        for &(b, text) in choices {
                            if ui.selectable_label(st.upscale_backend == b, text).clicked() {
                                st.req_set_upscale_backend = Some(b);
                            }
                        }
                    }
                });
                // Native kernels: an escape hatch to TensorRT engines (DirectML has none).
                if st.upscale && st.upscale_backend != crate::config::UpscaleBackend::DirectMl {
                    let mut native = st.upscale_native;
                    if ui.checkbox(&mut native, t.upscale_native).on_hover_text(t.upscale_native_hint).changed() {
                        st.req_set_upscale_native = Some(native);
                    }
                }
                if st.upscale {
                    profile_row(ui, st);
                }
                if st.upscale && !st.upscale_status.is_empty() {
                    let r = ui.label(egui::RichText::new(&st.upscale_status).small());
                    if !st.upscale_native_tip.is_empty() {
                        r.on_hover_text(&st.upscale_native_tip);
                    }
                    for line in &st.upscale_native_not_used {
                        ui.label(egui::RichText::new(line).weak().small());
                    }
                }
                if st.upscale && !st.upscale_notice.is_empty() {
                    ui.label(
                        egui::RichText::new(format!("\u{26a0} {}", st.upscale_notice))
                            .small()
                            .color(egui::Color32::from_rgb(220, 180, 100)),
                    );
                }
            }
            ui.label(egui::RichText::new(t.upscale_hint).weak().small());
            match &st.addon {
                AddonView::Hidden => {}
                AddonView::Install => {
                    if ui.button(t.addon_install).clicked() {
                        st.req_addon_install = true;
                    }
                    ui.label(egui::RichText::new(t.addon_install_hint).weak().small());
                }
                AddonView::Update(v) => {
                    if ui.button((t.addon_update)(v)).clicked() {
                        st.req_addon_install = true;
                    }
                }
                AddonView::Pending => {
                    ui.label(egui::RichText::new(t.addon_update_restart).small());
                }
                AddonView::InstallForGpu => {
                    if ui.button(t.addon_install_gpu).clicked() {
                        st.req_addon_install = true;
                    }
                    ui.label(egui::RichText::new(t.addon_install_gpu_hint).weak().small());
                }
                AddonView::Running { text, frac } => {
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::ProgressBar::new(*frac)
                                .desired_width(220.0)
                                .text(format!("{text} {:.0}%", frac * 100.0)),
                        );
                        if ui.button(t.addon_cancel).clicked() {
                            st.req_addon_cancel = true;
                        }
                    });
                }
            }
            if !st.addon_error.is_empty() {
                ui.label(
                    egui::RichText::new(format!("\u{26a0} {}", (t.addon_failed)(&st.addon_error)))
                        .small()
                        .color(egui::Color32::from_rgb(220, 180, 100)),
                );
            }
            if st.addon_remove_pending {
                ui.label(egui::RichText::new(t.addon_remove_restart).small());
            }
            if st.addon_remove_confirm && st.addon_removable {
                ui.label((t.addon_remove_confirm)(st.addon_size));
                ui.horizontal(|ui| {
                    if ui.button(t.addon_remove_yes).clicked() {
                        st.addon_remove_confirm = false;
                        st.req_addon_remove = true;
                    }
                    if ui.button(t.addon_cancel).clicked() {
                        st.addon_remove_confirm = false;
                    }
                });
            }
            ui.horizontal(|ui| {
                if st.addon_present && ui.button(t.open_addon_folder).clicked() {
                    st.req_open_addon_folder = true;
                }
                if st.addon_removable && !st.addon_remove_confirm && ui.button(t.addon_remove).clicked() {
                    st.addon_remove_confirm = true;
                }
            });
            if let Some(sv) = st.storage.clone() {
                storage_row(ui, st, &sv);
            }
          });
        });
    st.settings_open = open;
}

/// Settings → AI upscaling → Storage, laid out like MangaJaNai GUI's App Settings > Storage:
/// the folder and its size, Move… / Move back, and Try again / Reset only while it's missing.
fn storage_row(ui: &mut egui::Ui, st: &mut UiState, sv: &StorageView) {
    use crate::addon_store::Action;
    let t = tr();
    ui.add_space(4.0);
    ui.label(egui::RichText::new(t.storage).strong());
    ui.label(egui::RichText::new(t.storage_hint).weak().small());
    if !sv.folder.is_empty() {
        let size = if sv.gb > 0.0 { format!("  ·  {}", (t.storage_size)(sv.gb)) } else { String::new() };
        ui.label(egui::RichText::new(format!("{}{size}", sv.folder)).monospace().small());
        let note = if sv.missing {
            t.storage_missing.to_string()
        } else if sv.moved {
            (t.storage_moved)(&sv.root)
        } else {
            t.storage_default.to_string()
        };
        ui.label(egui::RichText::new(note).weak().small());
    }
    if let Some((text, frac)) = &sv.running {
        ui.add(egui::ProgressBar::new(*frac).desired_width(220.0).text(text.as_str()));
    } else if let Some(a) = st.storage_confirm.clone() {
        let (question, yes) = match &a {
            Action::Move(to) => ((t.storage_move_confirm)(sv.gb, &to.display().to_string()), t.storage_move_yes),
            Action::MoveBack => ((t.storage_back_confirm)(sv.gb, &sv.root), t.storage_move_yes),
            Action::Reset => ((t.storage_reset_confirm)(&sv.folder), t.storage_reset_yes),
        };
        ui.label(question);
        ui.horizontal(|ui| {
            if ui.add_enabled(sv.enabled, egui::Button::new(yes)).clicked() {
                st.storage_confirm = None;
                st.req_storage = Some(a);
            }
            if ui.button(t.addon_cancel).clicked() {
                st.storage_confirm = None;
            }
        });
    } else if sv.pending {
        ui.label(egui::RichText::new(t.storage_restart).small());
    } else {
        ui.add_enabled_ui(sv.enabled, |ui| {
            ui.horizontal(|ui| {
                if sv.missing {
                    if ui.button(t.storage_retry).clicked() {
                        st.req_storage_retry = true;
                    }
                    if ui.button(t.storage_reset).clicked() {
                        st.storage_confirm = Some(Action::Reset);
                    }
                } else {
                    if ui.button(t.storage_move).clicked()
                        && let Some(p) = rfd::FileDialog::new().set_title(t.dlg_storage).pick_folder()
                    {
                        st.req_storage_pick = Some(p);
                    }
                    if sv.moved && ui.button(t.storage_move_back).clicked() {
                        st.storage_confirm = Some(Action::MoveBack);
                    }
                }
            });
        });
    }
    if !sv.error.is_empty() {
        ui.label(
            egui::RichText::new(format!("\u{26a0} {}", (t.storage_failed)(&sv.error)))
                .small()
                .color(egui::Color32::from_rgb(220, 180, 100)),
        );
    }
}

/// Settings → AI upscaling: the default profile, and the editor.
fn profile_row(ui: &mut egui::Ui, st: &mut UiState) {
    let t = tr();
    ui.horizontal(|ui| {
        ui.label(t.upscale_profile);
        let current = st
            .profile_menu
            .iter()
            .find(|(id, _)| *id == st.profile_default)
            .map(|(_, n)| n.clone())
            .unwrap_or_default();
        egui::ComboBox::from_id_salt("default_profile").selected_text(current).show_ui(ui, |ui| {
            for (id, name) in &st.profile_menu {
                if ui.selectable_label(*id == st.profile_default, format!("{}  {name}", id.key())).clicked() {
                    st.req_set_default_profile = Some(*id);
                }
            }
        });
        if ui.button(t.edit_profiles).clicked() {
            st.req_open_profile_editor = true;
        }
    });
    ui.label(egui::RichText::new(t.upscale_profile_hint).weak().small());
}

/// Why AI upscaling left the page in view as it is, for the info overlay's
/// "AI model" row: only where something stopped it (not when the page doesn't
/// need it, or upscaling is off or still working).
fn sr_skip_reason(st: &UiState) -> Option<String> {
    let t = tr();
    if !st.sr_book_on {
        return None;
    }
    match st.sr_state.as_ref()? {
        SrViewState::Unsupported => Some(t.sr_unsupported.into()),
        SrViewState::NoModel => Some(t.sr_no_model.into()),
        SrViewState::Failed(e) => Some((t.sr_failed)(e)),
        _ => None,
    }
}

/// The top bar's "AI" chip: what upscaling is doing for the page in view (spinner
/// while it works, then ✔ / – / × / ⚠, detail on hover). Click = the per-book
/// switch (key `U`), so it doubles as the way back on when a book has it off.
fn sr_chip(ui: &mut egui::Ui, st: &mut UiState) {
    let t = tr();
    // One color per state. Done wears the seekbar AI strip's violet (the upscaled
    // image is what's showing); problems stay amber/red, the rest plain or gray.
    let (mark, color, tip): (&str, egui::Color32, String) = match (&st.sr_state, st.sr_book_on) {
        (_, false) => ("off", ui.visuals().weak_text_color(), t.sr_book_off.into()),
        (None, true) => ("", ui.visuals().weak_text_color(), t.sr_working.into()),
        (Some(SrViewState::Working), _) => ("", ui.visuals().text_color(), t.sr_working.into()),
        (Some(SrViewState::Preparing), _) => ("", ui.visuals().text_color(), t.sr_preparing_tip.into()),
        (Some(SrViewState::Done), _) => ("\u{2714}", AI_VIOLET, t.sr_done.into()),
        (Some(SrViewState::NotNeeded), _) => ("\u{2013}", ui.visuals().weak_text_color(), t.sr_not_needed.into()),
        (Some(SrViewState::Unsupported), _) => ("\u{d7}", ui.visuals().weak_text_color(), t.sr_unsupported.into()),
        (Some(SrViewState::NoModel), _) => ("\u{26a0}", egui::Color32::from_rgb(220, 180, 100), t.sr_no_model.into()),
        (Some(SrViewState::Failed(e)), _) => {
            ("\u{26a0}", egui::Color32::from_rgb(220, 130, 130), (t.sr_failed)(e))
        }
    };
    let tip = if st.upscale_notice.is_empty() { tip } else { format!("{tip}\n\u{26a0} {}", st.upscale_notice) };
    let tip = if st.upscale_native_chip.is_empty() { tip } else { format!("{tip}\n{}", st.upscale_native_chip) };
    let profile = match st.profile_current {
        Some(id) => st.profile_menu.iter().find(|(p, _)| *p == id).map(|(_, n)| (t.sr_profile)(n)),
        None => Some(t.sr_profile_off.to_string()),
    };
    let tip = match profile {
        Some(p) => format!("{tip}\n{p}\n{}", t.sr_chip_menu_hint),
        None => tip,
    };
    let busy = st.sr_book_on
        && matches!(st.sr_state, Some(SrViewState::Working | SrViewState::Preparing));
    let r = ui
        .horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            let text = if mark.is_empty() { "AI".to_string() } else { format!("AI {mark}") };
            let r = ui.add(egui::Label::new(egui::RichText::new(text).color(color)).sense(egui::Sense::click()));
            // In the mark's slot, after "AI", so "AI" never shifts as the state
            // goes working → ✔.
            if busy {
                ui.add(egui::Spinner::new().size(12.0));
            }
            r
        })
        .inner;
    let r = r.on_hover_text(tip);
    if r.clicked() {
        st.req_toggle_upscale = true;
    }
    // Right-click: switch the profile for this session.
    r.context_menu(|ui| {
        for (id, name) in &st.profile_menu {
            if ui.selectable_label(st.profile_current == Some(*id), format!("{}  {name}", id.key())).clicked() {
                st.req_use_profile = Some(Some(*id));
                ui.close();
            }
        }
        if ui.selectable_label(st.profile_current.is_none(), format!("Shift+0  {}", t.off)).clicked() {
            st.req_use_profile = Some(None);
            ui.close();
        }
        ui.separator();
        if ui.button(t.edit_profiles).clicked() {
            st.req_open_profile_editor = true;
            ui.close();
        }
    });
}

/// The `⌨ Hotkeys` page: searchable, grouped rows of every keyboard-driven
/// action with its current bindings and Add / Replace / Clear / Reset controls.
/// Clicking Add or Replace arms a capture prompt (`Press key…`, cancelled with
/// the Cancel button — not Esc, so Esc itself can be bound); the captured key
/// is validated in `app.rs::handle_hotkey_capture` and applied as a typed
/// `HotkeyRequest` after the frame. Duplicate bindings are rejected with a
/// conflict message and leave the map unchanged.
fn hotkeys_window(ctx: &egui::Context, st: &mut UiState) {
    if !st.hotkeys_open {
        return;
    }
    let strings = &tr().hotkeys;
    let mut open = true;
    // Hard cap the height so the long action list scrolls inside the window
    // instead of growing to fill the screen. egui persists a window's size, so
    // a previous oversized session would otherwise stay huge — `max_size` clamps
    // that every frame. 520px shows ~20 rows; shrinks on tiny screens.
    let screen = ctx.content_rect();
    let max_h = (screen.height() - 48.0).clamp(240.0, 520.0);
    let default_h = max_h.min(480.0);
    egui::Window::new(strings.title)
        .collapsible(false)
        .resizable(true)
        .default_size(egui::vec2(600.0, default_h))
        .max_size(egui::vec2(screen.width(), max_h))
        .open(&mut open)
        .show(ctx, |ui| {
            // A control surface, not copyable document text.
            ui.style_mut().interaction.selectable_labels = false;
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 6.0);

            ui.horizontal(|ui| {
                ui.label("🔍");
                let filter = ui.add(
                    egui::TextEdit::singleline(&mut st.hotkeys_filter)
                        .hint_text(strings.filter_hint)
                        .desired_width(220.0),
                );
                // While a capture is armed, the filter must not swallow the key
                // press — surrender its focus so the next key reaches the dialog.
                if st.hotkeys_capture.is_some() && filter.has_focus() {
                    ui.memory_mut(|m| m.surrender_focus(filter.id));
                }
                if let Some(status) = &st.hotkeys_status {
                    ui.label(
                        egui::RichText::new(status).color(egui::Color32::from_rgb(140, 200, 140)),
                    );
                }
            });
            ui.separator();

            let capturing = st.hotkeys_capture.is_some();
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    let filter = st.hotkeys_filter.trim().to_lowercase();
                    for category in crate::hotkeys::Category::ALL {
                        ui.label(
                            egui::RichText::new(category.label())
                                .strong()
                                .color(egui::Color32::from_gray(150)),
                        );
                        for action in category.actions() {
                            let label = action.label();
                            if !filter.is_empty() && !label.to_lowercase().contains(&filter) {
                                continue;
                            }
                            hotkey_row(ui, st, *action, capturing);
                        }
                        ui.separator();
                    }
                });

            ui.horizontal(|ui| {
                if ui
                    .button(strings.reset_all_button)
                    .on_hover_text(strings.reset_all_hint)
                    .clicked()
                {
                    st.hotkey_req = Some(crate::hotkeys::HotkeyRequest::ResetAll);
                }
                ui.label(
                    egui::RichText::new(strings.os_shortcuts_hint)
                        .weak()
                        .small(),
                );
            });
        });
    // Closing the window (X) must also disarm any armed capture — otherwise the
    // next key press would be swallowed by a dialog that's no longer on screen.
    if !open {
        st.hotkeys_capture = None;
        st.hotkeys_status = None;
    }
    st.hotkeys_open = open;
}

/// One action row in the Hotkeys page: label, current bindings, and the
/// Add / Replace / Clear / Reset controls (or the capture prompt while armed).
fn hotkey_row(
    ui: &mut egui::Ui,
    st: &mut UiState,
    action: crate::hotkeys::Action,
    capturing: bool,
) {
    use crate::hotkeys::{CaptureMode, HotkeyRequest};
    let strings = &tr().hotkeys;
    // Stable per-action id (the serialized token) so egui keeps the row's
    // capture/focus state straight across frames.
    ui.push_id(action.id(), |ui| {
        let bindings = st.hotkeys.bindings_for(action);
        let keys = if bindings.is_empty() {
            "—".to_string()
        } else {
            bindings
                .iter()
                .map(|b| b.label())
                .collect::<Vec<_>>()
                .join(" / ")
        };
        let this_capturing = st.hotkeys_capture.map(|(a, _)| a) == Some(action);
        ui.horizontal(|ui| {
            ui.add_sized([220.0, 20.0], egui::Label::new(action.label()))
                .on_hover_text(action.category().label());
            ui.add_sized(
                [150.0, 20.0],
                egui::Label::new(egui::RichText::new(keys).weak()),
            );
            if this_capturing {
                ui.label(
                    egui::RichText::new(strings.press_key)
                        .color(egui::Color32::from_rgb(220, 190, 120)),
                );
                // Cancel via a button, not Esc — Esc must stay capturable as a
                // binding (and still quits outside the capture prompt).
                if ui.button(strings.cancel).clicked() {
                    st.hotkeys_capture = None;
                    st.hotkeys_status = None;
                }
            } else {
                let can_add = bindings.len() < 2;
                if ui
                    .add_enabled(can_add && !capturing, egui::Button::new(strings.add))
                    .on_hover_text(strings.add_hint)
                    .clicked()
                {
                    st.hotkeys_capture = Some((action, CaptureMode::Add));
                }
                if ui
                    .add_enabled(
                        !bindings.is_empty() && !capturing,
                        egui::Button::new(strings.replace),
                    )
                    .on_hover_text(strings.replace_hint)
                    .clicked()
                {
                    st.hotkeys_capture = Some((action, CaptureMode::Replace));
                }
                if ui
                    .add_enabled(
                        !bindings.is_empty() && !capturing,
                        egui::Button::new(strings.clear),
                    )
                    .on_hover_text(strings.clear_hint)
                    .clicked()
                {
                    st.hotkey_req = Some(HotkeyRequest::Clear { action });
                }
                if ui
                    .add_enabled(!capturing, egui::Button::new(strings.reset))
                    .on_hover_text(strings.reset_hint)
                    .clicked()
                {
                    st.hotkey_req = Some(HotkeyRequest::ResetOne { action });
                }
            }
        });
    });
}

/// First-run onboarding, rendered *inside* the library view when no library folder
/// is configured yet (the library is the home screen, so there's no separate "no
/// comic open" page). Centered mascot + the two ways to get going: pick a library
/// folder, or open a one-off file/folder. Once a library is set, the library shows
/// its grid / scanning / empty states instead (see `library_sections`).
fn onboarding(ui: &mut egui::Ui, st: &mut UiState) {
    // Lazily decode the mascot once, then reuse the texture for the session.
    if st.logo.is_none()
        && let Some(img) = decode_logo()
    {
        st.logo = Some(
            ui.ctx()
                .load_texture("yosh_logo", img, egui::TextureOptions::LINEAR),
        );
    }
    ui.add_space(ui.available_height() * 0.16);
    ui.vertical_centered(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(0.0, 12.0);
        // The yosh mascot if it decoded; otherwise a book glyph.
        if let Some(tex) = &st.logo {
            let [w, h] = tex.size();
            let scale = 120.0 / h as f32;
            ui.add(
                egui::Image::new(tex)
                    .fit_to_exact_size(egui::vec2(w as f32 * scale, h as f32 * scale)),
            );
        } else {
            ui.label(egui::RichText::new("📖").size(56.0));
        }
        ui.label(egui::RichText::new(tr().no_comic_open).strong().size(22.0));
        ui.label(
            egui::RichText::new(tr().onboarding_sub)
                .size(14.0)
                .color(egui::Color32::from_white_alpha(160)),
        );
        ui.add_space(4.0);
        ui.spacing_mut().button_padding = egui::vec2(18.0, 10.0);
        if ui
            .add(egui::Button::new(
                egui::RichText::new(tr().pick_comics_folder).size(18.0),
            ))
            .on_hover_text(tr().pick_comics_folder_tip)
            .clicked()
            && let Some(p) = rfd::FileDialog::new()
                .set_title(tr().dlg_library)
                .pick_folder()
        {
            st.pending_library = Some(p);
        }
        if ui
            .add(egui::Button::new(
                egui::RichText::new(tr().open_file).size(18.0),
            ))
            .clicked()
            && let Some(p) = rfd::FileDialog::new()
                .set_title(tr().dlg_open_file)
                .add_filter(
                    tr().dlg_filter,
                    &[
                        "cbz", "cbr", "zip", "rar", "7z", "cb7", "png", "jpg", "jpeg", "webp",
                        "gif", "bmp", "avif", "jxl", "psd", "ico",
                    ],
                )
                .pick_file()
        {
            st.pending_open = Some(p);
        }
        if ui
            .add(egui::Button::new(
                egui::RichText::new(tr().open_folder).size(18.0),
            ))
            .clicked()
            && let Some(p) = rfd::FileDialog::new()
                .set_title(tr().dlg_open_folder)
                .pick_folder()
        {
            st.pending_open = Some(p);
        }
        ui.add_space(2.0);
        ui.label(
            egui::RichText::new(tr().press_f1)
                .size(12.0)
                .color(egui::Color32::from_white_alpha(140)),
        );
    });
}

/// Decode the embedded yosh mascot logo for the onboarding card. The PNG is
/// transparent; the engine's decode premultiplies its alpha, so build the egui
/// image from premultiplied bytes (`from_rgba_unmultiplied` would double-multiply
/// and darken the anti-aliased edges).
fn decode_logo() -> Option<egui::ColorImage> {
    const LOGO: &[u8] = include_bytes!("../assets/yosh.png");
    let mut resizer = fast_image_resize::Resizer::new();
    let decoded = yosh_engine::decode::decode_and_downscale(LOGO, 256, &mut resizer).ok()?;
    let rgba = yosh_engine::decode::to_rgba_image(decoded);
    Some(egui::ColorImage::from_rgba_premultiplied(
        [rgba.w as usize, rgba.h as usize],
        &rgba.pixels,
    ))
}

/// Width of a cover cell and its image in the sectioned library row, plus the
/// caption strip under it (two 12pt rows).
const CELL_W: f32 = 150.0;
const COVER_H: f32 = 210.0;
const CAPTION_H: f32 = 34.0;

/// How many covers the "Recently read" shelf shows at most (newest first).
const RECENTS_SHELF: usize = 12;

/// The Chunky-style library: a vertical list of collapsible series sections, each
/// a horizontal, scrollbar/drag-scrollable row of cover thumbnails with read-state
/// visuals (faded "finished" covers, an in-progress bar, the open volume's stroke).
fn library_sections(ui: &mut egui::Ui, st: &mut UiState, lib: &Library, libctx: &LibCtx) {
    if st.library_source == LibrarySource::Komga {
        library_komga(ui, st, lib, libctx);
        return;
    }
    // No library folder configured yet → this home view IS the first-run onboarding
    // (no Rescan header, nothing to scan). Use the mirrored flag, not `lib.root`,
    // which is None mid-first-scan right after a folder is picked.
    if !st.has_library_root {
        onboarding(ui, st);
        return;
    }
    // Solid (non-floating) scrollbars so the horizontal bar under an overflowing row
    // is clearly visible and the vertical bar reserves a real strip on the right
    // (the default floating bars reserve 0 width and overlay the rows). Scoped to the
    // library central panel.
    ui.spacing_mut().scroll = egui::style::ScrollStyle::solid();
    // egui paints a fade-out gradient at scroll edges (default strength 0.5); on the
    // cover grid it dims the thumbnails at the screen bottom, reading as a stray drop
    // shadow anchored to the scrolling content. Turn it off. (Matches the Android fix.)
    ui.spacing_mut().scroll.fade.strength = 0.0;
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        if ui
            .button(tr().rescan)
            .on_hover_text(tr().rescan_tip)
            .clicked()
        {
            st.rescan = true;
        }
        // Set/change the library root lives here (rare action), not in the top bar —
        // mirrors the Android library's "Change library…".
        if ui
            .button(tr().change_library)
            .on_hover_text(tr().change_library_tip)
            .clicked()
            && let Some(p) = rfd::FileDialog::new()
                .set_title(tr().dlg_library)
                .pick_folder()
        {
            st.pending_library = Some(p);
        }
        source_tabs(ui, st);
        if let Some(root) = &lib.root {
            ui.label(egui::RichText::new(root.to_string_lossy()).weak());
        }
    });
    ui.separator();

    if lib.is_empty() {
        ui.add_space(40.0);
        ui.vertical_centered(|ui| {
            if st.scanning {
                ui.add(egui::Spinner::new());
                ui.label(tr().scanning_library);
            } else if let Some(err) = &lib.error {
                ui.colored_label(egui::Color32::from_rgb(0xe5, 0x39, 0x35), err);
            } else {
                ui.label(tr().no_comics_found);
            }
        });
        return;
    }

    egui::ScrollArea::vertical().show(ui, |ui| {
        recents_row(ui, st, lib, libctx);
        for series in &lib.series {
            let key = series.dir.to_string_lossy();
            let expanded = !libctx.collapsed.contains(key.as_ref());

            // Per-volume read state + the series' aggregate status label.
            let states: Vec<VolState> = series
                .volumes
                .iter()
                .map(|v| {
                    vol_state(
                        libctx.progress,
                        libctx.last_pages,
                        v.path.to_string_lossy().as_ref(),
                    )
                })
                .collect();
            let status = series_status(&states);

            // Full-width clickable header: caret + name (left), status (right).
            // Built with a normal horizontal layout (left label + a right-to-left
            // sub-layout) so both ends lay out and clip reliably; the row response
            // is re-interacted for the click.
            let caret = if expanded {
                egui_phosphor::fill::CARET_DOWN
            } else {
                egui_phosphor::fill::CARET_RIGHT
            };
            let full_w = ui.available_width();
            let header = ui.allocate_ui_with_layout(
                egui::vec2(full_w, 36.0),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    ui.add_space(8.0);
                    ui.label(
                        egui::RichText::new(format!("{caret}  {}", series.name))
                            .size(18.0)
                            .strong(),
                    );
                    // Status sits just after the title (a dim "· N unread" / "·
                    // Reading" / "· Finished"). Kept left-aligned with the title
                    // rather than pushed to the far right: text near the right edge
                    // of this nested scroll-area layout doesn't paint reliably.
                    ui.add_space(10.0);
                    ui.label(egui::RichText::new(format!("· {status}")).size(13.0).weak());
                },
            );
            let rect = header.response.rect;
            if header.response.interact(egui::Sense::click()).clicked() {
                st.toggle_series = Some(series.dir.clone());
            }

            if expanded {
                // Lazy covers: only sections actually on screen queue decodes.
                if ui.is_rect_visible(rect) {
                    st.visible_covers
                        .extend(series.volumes.iter().map(|v| v.path.clone()));
                }
                // Horizontal cover row, full width. The wheel is intentionally NOT a
                // scroll source here, so a plain wheel over a row falls through to the
                // outer vertical list (reliable vertical scrolling with the cursor
                // anywhere). The row scrolls sideways via its scrollbar or by
                // click-dragging the covers; a quick click still opens a volume.
                egui::ScrollArea::horizontal()
                    .id_salt(&series.dir)
                    .scroll_source(egui::scroll_area::ScrollSource {
                        scroll_bar: true,
                        drag: egui::scroll_area::DragScroll::Always,
                        mouse_wheel: false,
                    })
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            for (v, state) in series.volumes.iter().zip(&states) {
                                let is_current =
                                    libctx.current_key == Some(v.path.to_string_lossy().as_ref());
                                volume_cell(
                                    ui,
                                    st,
                                    &v.caption,
                                    &v.name,
                                    v.path.clone(),
                                    v.thumb,
                                    *state,
                                    is_current,
                                );
                            }
                        });
                    });
            }
            ui.add_space(10.0);
        }
    });
}

/// The Local / Komga switch in the library header (only when Komga is set up).
fn source_tabs(ui: &mut egui::Ui, st: &mut UiState) {
    if !st.komga_available {
        return;
    }
    for (source, label) in [(LibrarySource::Local, tr().komga.tab_local), (LibrarySource::Komga, tr().komga.tab_komga)] {
        if ui.selectable_label(st.library_source == source, label).clicked() && st.library_source != source {
            st.req_library_source = Some(source);
        }
    }
    ui.separator();
}

/// The Komga browser, laid out like its web UI: a breadcrumb (Komga › library › series);
/// a library page with RECOMMENDED (shelves of recent / in-progress cards) and SERIES
/// (a paginated, searchable grid) tabs; and a series page with its details above its
/// books. Cards are the library's volumes; opening one navigates (library, series) or
/// reads (book) in `app.rs::open`. See `Library::from_komga` for how `lib.series` is laid
/// out per view.
fn library_komga(ui: &mut egui::Ui, st: &mut UiState, lib: &Library, libctx: &LibCtx) {
    use yosh_komga::browse::{LibTab, Nav};
    ui.spacing_mut().scroll = egui::style::ScrollStyle::solid();
    ui.spacing_mut().scroll.fade.strength = 0.0;
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        source_tabs(ui, st);
        if ui.button(tr().rescan).on_hover_text(tr().rescan_tip).clicked() {
            st.rescan = true;
        }
        if let Some(view) = &lib.komga {
            let crumbs = view.nav.crumbs();
            let last = crumbs.len() - 1;
            for (i, (label, target)) in crumbs.into_iter().enumerate() {
                if i > 0 {
                    ui.label(egui::RichText::new("›").weak());
                }
                if i == last {
                    ui.label(egui::RichText::new(label).strong());
                } else if ui.link(label).clicked() {
                    st.komga_goto = Some(target);
                }
            }
        }
    });

    // A library page: the tab row, and the Series tab's search box + pager.
    if let Some(view) = &lib.komga
        && let Nav::Library { tab, .. } = &view.nav
    {
        ui.horizontal(|ui| {
            for (t, label) in [(LibTab::Recommended, tr().komga.tab_recommended), (LibTab::Series, tr().komga.tab_series)] {
                if ui.selectable_label(*tab == t, egui::RichText::new(label).strong()).clicked() && *tab != t {
                    st.komga_goto = Some(view.nav.with_tab(t));
                }
            }
        });
        if *tab == LibTab::Series {
            ui.horizontal(|ui| {
                let edit = ui.add(egui::TextEdit::singleline(&mut st.komga_search).hint_text(tr().komga.search_hint).desired_width(220.0));
                let submit = edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if (ui.button(tr().komga.search).clicked() || submit) && !st.scanning {
                    st.komga_goto = Some(view.nav.with_search(&st.komga_search));
                }
                ui.separator();
                if ui.add_enabled(view.page > 0 && !st.scanning, egui::Button::new("◀")).clicked() {
                    st.komga_goto = Some(view.nav.with_page(view.page - 1));
                }
                ui.label((tr().komga.page_of)(view.page + 1, view.pages));
                if ui.add_enabled(view.page + 1 < view.pages && !st.scanning, egui::Button::new("▶")).clicked() {
                    st.komga_goto = Some(view.nav.with_page(view.page + 1));
                }
                ui.label(egui::RichText::new((tr().komga.series_total)(view.total)).weak());
            });
        }
    }
    ui.separator();

    if lib.series.iter().all(|s| s.volumes.is_empty()) {
        ui.add_space(40.0);
        ui.vertical_centered(|ui| {
            if st.scanning {
                ui.add(egui::Spinner::new());
                ui.label(tr().komga.loading);
            } else if let Some(err) = &lib.error {
                ui.colored_label(egui::Color32::from_rgb(0xe5, 0x39, 0x35), err);
            } else {
                ui.label(tr().komga.nothing_here);
            }
        });
        return;
    }

    let nav = lib.komga.as_ref().map(|v| &v.nav);
    egui::ScrollArea::vertical().id_salt(("komga_view", st.library_serial)).auto_shrink([false, false]).show(ui, |ui| match nav {
        // Recommended: one horizontal shelf per section.
        Some(Nav::Library { tab: LibTab::Recommended, .. }) => {
            for (i, shelf) in lib.series.iter().enumerate() {
                ui.label(egui::RichText::new(&shelf.name).size(18.0).strong());
                ui.add_space(4.0);
                let rect = ui.available_rect_before_wrap();
                if ui.is_rect_visible(rect) {
                    st.visible_covers.extend(shelf.volumes.iter().map(|v| v.path.clone()));
                }
                egui::ScrollArea::horizontal()
                    .id_salt(("komga_shelf", st.library_serial, i))
                    .scroll_source(egui::scroll_area::ScrollSource {
                        scroll_bar: true,
                        drag: egui::scroll_area::DragScroll::Always,
                        mouse_wheel: false,
                    })
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            for v in &shelf.volumes {
                                komga_card(ui, st, v, libctx);
                            }
                        });
                    });
                ui.add_space(14.0);
            }
        }
        // A series: details, then its books.
        Some(Nav::Series { .. }) => {
            if let (Some(info), Some(header)) = (lib.komga.as_ref().and_then(|v| v.info.as_ref()), lib.series.first().and_then(|s| s.volumes.first())) {
                series_header(ui, st, info, header);
                ui.add_space(8.0);
                ui.separator();
            }
            komga_grid(ui, st, lib.series.get(1).map(|s| s.volumes.as_slice()).unwrap_or_default(), libctx);
        }
        // Library list / a library's Series tab: one grid.
        _ => komga_grid(ui, st, lib.series.first().map(|s| s.volumes.as_slice()).unwrap_or_default(), libctx),
    });
}

/// One Komga card (cover + caption), with the read state the local progress map has.
fn komga_card(ui: &mut egui::Ui, st: &mut UiState, v: &crate::library::Volume, libctx: &LibCtx) -> egui::Rect {
    let key = v.path.to_string_lossy();
    let state = v.remote.unwrap_or_else(|| vol_state(libctx.progress, libctx.last_pages, key.as_ref()));
    let is_current = libctx.current_key == Some(key.as_ref());
    volume_cell(ui, st, &v.caption, &v.name, v.path.clone(), v.thumb, state, is_current)
}

/// Cards wrapped across the width; only the ones on screen fetch their cover.
fn komga_grid(ui: &mut egui::Ui, st: &mut UiState, volumes: &[crate::library::Volume], libctx: &LibCtx) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(12.0, 8.0);
        for v in volumes {
            let rect = komga_card(ui, st, v, libctx);
            if ui.is_rect_visible(rect) {
                st.visible_covers.push(v.path.clone());
            }
        }
    });
}

/// The server's series status in the UI language (an unknown one is shown as sent).
fn status_label(raw: &str) -> String {
    let k = &tr().komga;
    match raw {
        "ONGOING" => k.status_ongoing,
        "ENDED" => k.status_ended,
        "ABANDONED" => k.status_abandoned,
        "HIATUS" => k.status_hiatus,
        other => return other.to_string(),
    }
    .to_string()
}

/// The server's reading direction in the UI language (empty when it isn't one we know).
fn direction_label(raw: &str) -> String {
    let k = &tr().komga;
    match raw {
        "LEFT_TO_RIGHT" => k.dir_ltr,
        "RIGHT_TO_LEFT" => k.dir_rtl,
        "VERTICAL" => k.dir_vertical,
        "WEBTOON" => k.dir_webtoon,
        _ => "",
    }
    .to_string()
}

/// A series page's top: the cover on the left; title, facts, people, genres/tags and the
/// summary on the right (like the web UI's series page).
fn series_header(ui: &mut egui::Ui, st: &mut UiState, info: &yosh_komga::browse::SeriesInfo, cover: &crate::library::Volume) {
    st.visible_covers.push(cover.path.clone());
    ui.horizontal_top(|ui| {
        match cover.thumb {
            Some(tid) => {
                ui.add(egui::Image::new(egui::load::SizedTexture::new(tid, egui::vec2(CELL_W, COVER_H))));
            }
            None => {
                ui.add_sized([CELL_W, COVER_H], egui::Label::new(egui::RichText::new("…").size(24.0).weak()));
            }
        }
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 6.0);
            ui.label(egui::RichText::new(&info.title).size(26.0).strong());
            let mut facts: Vec<String> = Vec::new();
            facts.push(status_label(&info.status));
            facts.push(info.publisher.clone());
            facts.push(info.age_rating.map(|a| format!("{a}+")).unwrap_or_default());
            facts.push(info.language.to_uppercase());
            facts.push(direction_label(&info.reading_direction));
            facts.push(if info.book_count == 0 { String::new() } else { (tr().komga.n_books)(info.book_count) });
            facts.push(info.release_date.get(..4).unwrap_or_default().to_string());
            facts.retain(|f| !f.is_empty());
            if !facts.is_empty() {
                ui.label(egui::RichText::new(facts.join("  ·  ")).weak());
            }
            if !info.authors.is_empty() {
                ui.label((tr().komga.by_authors)(&info.authors.join(", ")));
            }
            let chips: Vec<&String> = info.genres.iter().chain(info.tags.iter()).collect();
            if !chips.is_empty() {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
                    for chip in chips {
                        egui::Frame::new()
                            .fill(ui.visuals().widgets.inactive.bg_fill)
                            .corner_radius(10.0)
                            .inner_margin(egui::Margin::symmetric(8, 2))
                            .show(ui, |ui| {
                                ui.label(egui::RichText::new(chip).small());
                            });
                    }
                });
            }
            if !info.summary.is_empty() {
                const COLLAPSED_ROWS: usize = 6;
                let mut job = egui::text::LayoutJob::simple(
                    info.summary.clone(),
                    egui::FontId::proportional(14.0),
                    ui.visuals().text_color(),
                    ui.available_width().max(200.0),
                );
                // Whether it really takes more than the collapsed height at this width — a
                // character count can't tell, and a "Show more" with nothing more is silly.
                let long = ui.painter().layout_job(job.clone()).rows.len() > COLLAPSED_ROWS;
                if long && !st.komga_summary_open {
                    job.wrap.max_rows = COLLAPSED_ROWS;
                }
                ui.add(egui::Label::new(job).wrap());
                if long && ui.link(if st.komga_summary_open { tr().komga.show_less } else { tr().komga.show_more }).clicked() {
                    st.komga_summary_open = !st.komga_summary_open;
                }
            }
        });
    });
}

/// The "Recently read" shelf at the top of the library: the most-recently opened
/// volumes (newest first) that still exist in the current library, drawn with the
/// same cover cells as the series rows. Mirrors the Android library's recents row.
/// No-op when there are no resolvable recents (e.g. a fresh library, or recents that
/// all point outside the current root).
fn recents_row(ui: &mut egui::Ui, st: &mut UiState, lib: &Library, libctx: &LibCtx) {
    if libctx.recents.is_empty() {
        return;
    }
    // Index volumes by their string key (matching how recents/last_pages are keyed:
    // `path.to_string_lossy()`) so a recent resolves to its cover/name/state.
    let mut by_key: std::collections::HashMap<String, &crate::library::Volume> =
        std::collections::HashMap::new();
    for series in &lib.series {
        for v in &series.volumes {
            by_key.insert(v.path.to_string_lossy().into_owned(), v);
        }
    }
    let recents: Vec<&crate::library::Volume> = libctx
        .recents
        .iter()
        .filter_map(|p| by_key.get(p).copied())
        .take(RECENTS_SHELF)
        .collect();
    if recents.is_empty() {
        return;
    }
    ui.add_space(4.0);
    ui.label(egui::RichText::new(tr().recently_read).size(18.0).strong());
    egui::ScrollArea::horizontal()
        .id_salt("recents_row")
        .scroll_source(egui::scroll_area::ScrollSource {
            scroll_bar: true,
            drag: egui::scroll_area::DragScroll::Always,
            mouse_wheel: false,
        })
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                for v in &recents {
                    let key = v.path.to_string_lossy();
                    let state = vol_state(libctx.progress, libctx.last_pages, key.as_ref());
                    let is_current = libctx.current_key == Some(key.as_ref());
                    // Recents may belong to a collapsed or off-screen series; queue
                    // their covers so the shelf isn't left blank.
                    st.visible_covers.push(v.path.clone());
                    // No series header over this shelf to carry the series name,
                    // so the caption keeps it — only the extension goes.
                    volume_cell(
                        ui,
                        st,
                        yosh_engine::caption::display_stem(&v.name),
                        &v.name,
                        v.path.clone(),
                        v.thumb,
                        state,
                        is_current,
                    );
                }
            });
        });
    ui.add_space(10.0);
    ui.separator();
}

/// One volume in a series row: cover (faded when finished, thin progress bar when
/// started, highlight stroke when currently open) + `caption` wrapped to two rows.
/// `full_name` is the untrimmed filename, shown on hover. Clicking sets
/// `pending_open` so the app opens it next frame.
#[allow(deprecated)] // egui ImageButton — matches the rest of this module
#[allow(clippy::too_many_arguments)]
fn volume_cell(
    ui: &mut egui::Ui,
    st: &mut UiState,
    caption: &str,
    full_name: &str,
    path: PathBuf,
    thumb: Option<egui::TextureId>,
    state: VolState,
    is_current: bool,
) -> egui::Rect {
    ui.allocate_ui(egui::vec2(CELL_W, COVER_H + CAPTION_H + 8.0), |ui| {
        ui.vertical(|ui| {
            let finished = state == VolState::Finished;
            let r = match thumb {
                Some(tid) => {
                    let mut img = egui::Image::new(egui::load::SizedTexture::new(
                        tid,
                        egui::vec2(CELL_W, COVER_H),
                    ));
                    if finished {
                        // Read volumes fade out (Chunky-style).
                        img = img.tint(egui::Color32::from_white_alpha(72));
                    }
                    image_button(ui, img)
                }
                None => ui.add_sized(
                    [CELL_W, COVER_H],
                    egui::Button::new(egui::RichText::new("…").size(24.0)),
                ),
            };
            let r = r.on_hover_text(full_name);
            let accent = ui.visuals().selection.bg_fill;
            if is_current {
                ui.painter().rect_stroke(
                    r.rect,
                    3.0,
                    egui::Stroke::new(2.0_f32, accent),
                    egui::StrokeKind::Outside,
                );
            }
            if let VolState::InProgress(frac) = state {
                let y = r.rect.bottom() - 2.0;
                let w = r.rect.width() * frac.clamp(0.02, 1.0);
                ui.painter().line_segment(
                    [
                        egui::pos2(r.rect.left(), y),
                        egui::pos2(r.rect.left() + w, y),
                    ],
                    egui::Stroke::new(3.0_f32, accent),
                );
            }
            // Wrapped to two rows, then ellipsized. Not `add_sized`: that justifies
            // the label, and epaint stretches every row but the last.
            let color = if finished {
                ui.visuals().weak_text_color()
            } else {
                ui.visuals().text_color()
            };
            let mut job = egui::text::LayoutJob::simple(
                caption.to_owned(),
                egui::FontId::proportional(12.0),
                color,
                CELL_W,
            );
            job.wrap.max_rows = 2;
            ui.allocate_ui_with_layout(
                egui::vec2(CELL_W, CAPTION_H),
                egui::Layout::top_down(egui::Align::Center),
                |ui| {
                    // The built-in elision tooltip would only repeat the trimmed
                    // caption; hover wants the full filename.
                    ui.add(egui::Label::new(job).wrap().show_tooltip_when_elided(false))
                        .on_hover_text(full_name);
                },
            );
            if r.clicked() {
                st.pending_open = Some(path);
            }
        });
    })
    .response
    .rect
}
