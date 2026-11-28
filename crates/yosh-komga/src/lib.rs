//! Komga as a yosh page source.
//!
//! - [`KomgaSource`] implements `PageSource`, so a Komga book flows through the same
//!   decode-ahead pipeline as a local archive (the pool's workers call `read_page`
//!   concurrently, each a blocking HTTP GET on a shared pooled agent).
//! - [`config`] holds the server URL + API key in their own file, apart from yosh's
//!   `state.json`.
//! - [`key`] makes the opaque `komga://` strings that identify a book or series in
//!   yosh's per-volume maps (last page, recents, …), so they work unchanged.
//! - [`sync`] decides when reading progress is sent back to the server.
//! - [`browse`] pages through the server the way Komga's web UI does — libraries, then a
//!   library's series (paginated, searchable), then a series' books — one listing per
//!   request, never the whole catalog.

pub mod browse;
pub mod config;
pub mod key;
mod source;
pub mod sync;

pub use komga_api as api;
pub use source::KomgaSource;
