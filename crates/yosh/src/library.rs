//! Library: recursively scan a root folder, grouping comics into *series*
//! (folders that directly hold volumes — image subfolders and/or archives), and
//! hold lazily-decoded cover thumbnails for the sectioned browse view. Read state
//! (unread / in-progress / finished) is derived from the persisted progress map.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use yosh_engine::i18n::tr;
use yosh_engine::page::PageTexture;
use yosh_engine::source::{FolderSource, PageSource, ZipSource, is_image_ext};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum VolKind {
    Folder,
    Zip,
    Rar,
    Sevenz,
    /// A book on a Komga server; its path is a `komga://` key.
    Komga,
}

pub struct Volume {
    pub path: PathBuf,
    pub name: String,
    /// Tile caption: `name` minus its archive extension and (within a series) the
    /// prefix every sibling volume repeats. Computed once, by the scan.
    pub caption: String,
    pub kind: VolKind,
    pub thumb: Option<egui::TextureId>,
    /// Keeps the thumbnail texture/view alive while egui references it.
    pub thumb_tex: Option<PageTexture>,
    /// Monotonic stamp of the last frame this cover was on screen — drives LRU
    /// eviction so a deep library can't pin every cover texture at once.
    pub last_seen: u64,
    /// The server's read state for a Komga book (when progress sync is on); it takes the
    /// place of the local progress map for this card.
    pub remote: Option<VolState>,
}

impl Volume {
    fn new(path: PathBuf, name: String, kind: VolKind) -> Self {
        Self {
            path,
            caption: yosh_engine::caption::display_stem(&name).to_string(),
            name,
            kind,
            thumb: None,
            thumb_tex: None,
            last_seen: 0,
            remote: None,
        }
    }
}

/// One library series: a folder that directly holds volumes (comic archives
/// and/or image-folder comics), shown as a collapsible section with a horizontal
/// cover row.
pub struct Series {
    pub dir: PathBuf,
    pub name: String,
    pub volumes: Vec<Volume>,
}

pub struct Library {
    pub root: Option<PathBuf>,
    pub series: Vec<Series>,
    /// Why a remote library couldn't be listed (shown instead of "no comics").
    pub error: Option<String>,
    /// Set when this is a Komga view rather than a scanned folder.
    pub komga: Option<KomgaView>,
}

/// Where a Komga library view is, for the breadcrumb and pager above it.
pub struct KomgaView {
    pub nav: yosh_komga::browse::Nav,
    /// Zero-based page, page count and total items (a library's Series tab is paginated).
    pub page: usize,
    pub pages: usize,
    pub total: usize,
    /// A series page's details.
    pub info: Option<yosh_komga::browse::SeriesInfo>,
    /// What the server answered, kept so the view can be shown again without a request.
    pub listing: yosh_komga::browse::Listing,
}

impl Library {
    pub fn empty() -> Self {
        Self {
            root: None,
            series: Vec::new(),
            error: None,
            komga: None,
        }
    }

    /// One Komga view as cards. How `series` is laid out depends on the view:
    /// - a series page: `[header, books]`, the header being one volume — the series itself —
    ///   so its cover loads through the same pipeline as every other cover;
    /// - a library's Recommended page: one section per shelf;
    /// - the library list / a library's Series tab: one section.
    pub fn from_komga(nav: yosh_komga::browse::Nav, host: &str, listing: yosh_komga::browse::Listing, server_progress: bool) -> Self {
        use yosh_komga::browse::{Detail, Item, Nav, ShelfKind};
        let kept = listing.clone();
        let volumes = |items: Vec<Item>| -> Vec<Volume> {
            items
                .into_iter()
                .map(|i| {
                    let mut v = Volume::new(PathBuf::from(i.key), i.title, VolKind::Komga);
                    let k = &tr().komga;
                    v.caption = match i.detail {
                        Detail::None => i.caption,
                        Detail::Books(n) => format!("{}\n{}", i.caption, (k.n_books)(n)),
                        Detail::Pages(n) => format!("{}\n{}", i.caption, (k.n_pages)(n)),
                    };
                    if server_progress && let Some(r) = i.read {
                        v.remote = Some(remote_state(r));
                    }
                    v
                })
                .collect()
        };
        let root = PathBuf::from(yosh_komga::key::root(host));
        let section = |name: &str, volumes: Vec<Volume>| Series { dir: root.clone(), name: name.to_string(), volumes };
        let mut series = Vec::new();
        if let Some(info) = &listing.info {
            let header = Item { key: info.key.clone(), title: info.title.clone(), ..Default::default() };
            series.push(section("", volumes(vec![header])));
            series.push(section("", volumes(listing.items)));
        } else if matches!(nav, Nav::Library { tab: yosh_komga::browse::LibTab::Recommended, .. }) {
            for shelf in listing.shelves {
                let k = &tr().komga;
                let title = match shelf.kind {
                    ShelfKind::KeepReading => k.shelf_keep_reading,
                    ShelfKind::OnDeck => k.shelf_on_deck,
                    ShelfKind::Released => k.shelf_released,
                    ShelfKind::AddedBooks => k.shelf_added_books,
                    ShelfKind::AddedSeries => k.shelf_added_series,
                    ShelfKind::UpdatedSeries => k.shelf_updated_series,
                };
                series.push(section(title, volumes(shelf.items)));
            }
        } else {
            series.push(section("", volumes(listing.items)));
        }
        Self {
            series,
            root: Some(root.clone()),
            error: None,
            komga: Some(KomgaView { nav, page: listing.page, pages: listing.pages, total: listing.total, info: listing.info, listing: kept }),
        }
    }

    /// A Komga view that couldn't be fetched: empty, but still knows where it was so the
    /// breadcrumbs, pager and Rescan keep working.
    pub fn komga_error(nav: yosh_komga::browse::Nav, host: &str, error: String) -> Self {
        let mut lib = Self::from_komga(nav, host, Default::default(), false);
        lib.series.clear();
        lib.error = Some(error);
        lib
    }

    /// Recursively scan `root` and group its comics into [`Series`] — every folder
    /// that directly holds at least one volume. Series are natural-sorted by path
    /// (so nested series sit next to their parents); volumes within a series are
    /// natural-sorted by name.
    pub fn scan(root: &Path) -> Self {
        let mut series = Vec::new();
        if walk_series(root, 0, &mut series) {
            // The root itself is an image-folder comic: a one-volume "series".
            series.push(Series {
                name: name_of(root),
                volumes: vec![Volume::new(
                    root.to_path_buf(),
                    name_of(root),
                    VolKind::Folder,
                )],
                dir: root.to_path_buf(),
            });
        }
        series.sort_by(|a, b| {
            natord::compare(
                &a.dir.to_string_lossy().to_lowercase(),
                &b.dir.to_string_lossy().to_lowercase(),
            )
        });
        Self {
            root: Some(root.to_path_buf()),
            series,
            error: None,
            komga: None,
        }
    }

    /// No volumes anywhere (a series is only created when it has volumes, so this
    /// is just "no series").
    pub fn is_empty(&self) -> bool {
        self.series.is_empty()
    }

    pub fn all_volumes(&self) -> impl Iterator<Item = &Volume> {
        self.series.iter().flat_map(|s| s.volumes.iter())
    }
}

/// Max folder depth [`Library::scan`] descends looking for series.
const SERIES_MAX_DEPTH: usize = 5;

/// One `read_dir` per folder: image files make the folder itself a volume
/// (returns true; the caller adds it and does not descend), archives become
/// volumes, and remaining sub-folders recurse as potential series.
fn walk_series(dir: &Path, depth: usize, out: &mut Vec<Series>) -> bool {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return false;
    };
    let mut volumes: Vec<Volume> = Vec::new();
    let mut subdirs: Vec<PathBuf> = Vec::new();
    for e in rd.flatten() {
        let p = e.path();
        // Prefer the entry's cached type to avoid a stat per file (a network
        // round-trip on a share); only follow a symlink with a real check.
        let is_dir = match e.file_type() {
            Ok(ft) if ft.is_symlink() => p.is_dir(),
            Ok(ft) => ft.is_dir(),
            Err(_) => p.is_dir(),
        };
        if is_dir {
            subdirs.push(p);
        } else if let Some(kind) = archive_kind(&p) {
            volumes.push(Volume::new(p.clone(), name_of(&p), kind));
        } else if is_image_ext(&p) {
            return true; // an image-folder comic — the caller's volume
        }
    }
    for d in subdirs {
        if depth < SERIES_MAX_DEPTH && walk_series(&d, depth + 1, out) {
            // `d` is itself an image-folder comic → a volume in *this* series.
            volumes.push(Volume::new(d.clone(), name_of(&d), VolKind::Folder));
        }
    }
    if !volumes.is_empty() {
        volumes.sort_by(|a, b| natord::compare(&a.name.to_lowercase(), &b.name.to_lowercase()));
        // Captions drop the head the whole series repeats, so they're a per-series
        // computation — done here, on the scan thread, never per frame.
        let names: Vec<&str> = volumes.iter().map(|v| v.name.as_str()).collect();
        let captions = yosh_engine::caption::series_captions(&names);
        for (v, c) in volumes.iter_mut().zip(captions) {
            v.caption = c;
        }
        out.push(Series {
            name: name_of(dir),
            dir: dir.to_path_buf(),
            volumes,
        });
    }
    false
}

/// Shell read-state the library view reads each frame, lent into [`crate::ui::chrome`].
pub struct LibCtx<'a> {
    pub progress: &'a HashMap<String, (usize, usize)>,
    pub last_pages: &'a HashMap<String, usize>,
    pub collapsed: &'a HashSet<String>,
    pub current_key: Option<&'a str>,
    /// Most-recently-read volume paths, newest first — backs the "Recently read"
    /// shelf at the top of the library view.
    pub recents: &'a [String],
}

/// A volume's read state, derived from the shell's progress/last-page maps.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum VolState {
    Unread,
    /// Started but not finished; the fraction read (0..1) drives the progress bar.
    InProgress(f32),
    Finished,
}

/// A Komga book's read state from the server's progress.
fn remote_state(r: yosh_komga::browse::Read) -> VolState {
    if r.completed || (r.pages > 0 && r.page >= r.pages) {
        VolState::Finished
    } else if r.page > 0 {
        VolState::InProgress(r.page as f32 / r.pages.max(1) as f32)
    } else {
        VolState::Unread
    }
}

/// Derive a volume's read state. `Finished` once the furthest page seen reached
/// the total; a legacy `last_pages` entry without progress data counts as started
/// (pre-tracking books can't claim a furthest page).
pub fn vol_state(
    progress: &HashMap<String, (usize, usize)>,
    last_pages: &HashMap<String, usize>,
    key: &str,
) -> VolState {
    match progress.get(key) {
        Some(&(furthest, total)) if total > 0 && furthest >= total => VolState::Finished,
        Some(&(furthest, total)) => VolState::InProgress(furthest as f32 / total.max(1) as f32),
        None if last_pages.contains_key(key) => VolState::InProgress(0.0),
        None => VolState::Unread,
    }
}

/// The series header's right-side status label.
pub fn series_status(states: &[VolState]) -> String {
    let unread = states.iter().filter(|s| **s == VolState::Unread).count();
    let reading = states.iter().any(|s| matches!(s, VolState::InProgress(_)));
    if reading {
        if unread > 0 {
            (tr().reading_unread)(unread)
        } else {
            tr().reading.to_string()
        }
    } else if unread > 0 {
        format!("{unread} unread")
    } else {
        tr().finished.to_string()
    }
}

/// Sibling volumes of `of` (same parent directory) that are the same *kind* —
/// folders if `of` is a folder, archives if `of` is an archive — in natural-sort
/// order. Used for prev/next-volume navigation (`[` / `]`); folders and archives
/// never mix. Includes `of` itself when it is a valid volume. Returns paths.
///
/// This stays *single-level* (just `of`'s parent) — it is unrelated to the
/// sectioned grid's recursive scan.
pub fn sibling_volumes(of: &Path) -> Vec<PathBuf> {
    let Some(parent) = of.parent() else {
        return Vec::new();
    };
    let want_folder = of.is_dir();
    scan_dir_volumes(parent)
        .into_iter()
        .filter(|v| (v.kind == VolKind::Folder) == want_folder)
        .map(|v| v.path)
        .collect()
}

/// Immediate children of `root` that are volumes: subfolders containing images,
/// and CBZ/CBR/ZIP/RAR/7z archives, natural-sorted by name.
fn scan_dir_volumes(root: &Path) -> Vec<Volume> {
    let mut volumes = Vec::new();
    if let Ok(rd) = std::fs::read_dir(root) {
        for e in rd.flatten() {
            let path = e.path();
            let name = name_of(&path);
            if path.is_dir() {
                if dir_has_image(&path) {
                    volumes.push(Volume::new(path, name, VolKind::Folder));
                }
            } else if let Some(kind) = archive_kind(&path) {
                volumes.push(Volume::new(path, name, kind));
            }
        }
    }
    volumes.sort_by(|a, b| natord::compare(&a.name, &b.name));
    volumes
}

fn name_of(p: &Path) -> String {
    p.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string()
}

fn dir_has_image(dir: &Path) -> bool {
    std::fs::read_dir(dir).is_ok_and(|rd| {
        rd.flatten().any(|e| {
            // Use the entry's cached type to avoid a stat per file (a network
            // round-trip on a share); only follow a symlink with a real check.
            let is_file = match e.file_type() {
                Ok(ft) if ft.is_symlink() => e.path().is_file(),
                Ok(ft) => ft.is_file(),
                Err(_) => false,
            };
            is_file && is_image_ext(&e.path())
        })
    })
}

fn archive_kind(p: &Path) -> Option<VolKind> {
    match p
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("cbz") | Some("zip") => Some(VolKind::Zip),
        Some("cbr") | Some("rar") => Some(VolKind::Rar),
        Some("7z") | Some("cb7") => Some(VolKind::Sevenz),
        _ => None,
    }
}

/// Encoded bytes of a volume's first page, for a cover thumbnail. Only cheap
/// (random-access) sources — folders and ZIP; RAR/7z covers are skipped to
/// avoid spinning up a full sequential extractor for a thumbnail. Takes
/// `(path, kind)` rather than `&Volume` so an off-thread cover-decode worker can
/// call it without holding a borrow of the library.
pub fn cover_bytes(path: &Path, kind: VolKind) -> Option<std::sync::Arc<Vec<u8>>> {
    match kind {
        VolKind::Folder => {
            let s = FolderSource::new(path).ok()?;
            (s.len() > 0).then(|| s.read_page(0).ok()).flatten()
        }
        VolKind::Zip => {
            let s = ZipSource::new(path).ok()?;
            (s.len() > 0).then(|| s.read_page(0).ok()).flatten()
        }
        VolKind::Rar | VolKind::Sevenz | VolKind::Komga => None,
    }
}

/// A Komga card's cover: a book's or a series' thumbnail from the server (fetched on the
/// cover worker thread). Libraries have none.
pub fn komga_cover(client: &yosh_komga::api::Client, key: &Path) -> Option<std::sync::Arc<Vec<u8>>> {
    use yosh_komga::key::{Kind, parse};
    let k = parse(&key.to_string_lossy())?;
    let bytes = match k.kind {
        Kind::Book => client.book_thumbnail(&k.id),
        Kind::Series => client.series_thumbnail(&k.id),
        Kind::Library => return None,
    };
    bytes.ok().map(std::sync::Arc::new)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{HashMap, HashSet};

    #[test]
    fn komga_views_lay_out_their_cards_by_kind() {
        use yosh_komga::browse::{Detail, Item, LibTab, Listing, Nav, Ref, SeriesInfo, Shelf, ShelfKind};
        let item = |key: &str, title: &str, caption: &str| Item { key: key.into(), title: title.into(), caption: caption.into(), ..Default::default() };
        let lib_ref = || Ref { id: "L".into(), name: "Manga".into() };

        // Series tab: one section of keyed cards, with the page totals.
        let mut series_item = item("komga://h/series/S1", "Berserk", "Berserk");
        series_item.detail = Detail::Books(3);
        let listing = Listing { items: vec![series_item], page: 1, pages: 4, total: 100, ..Default::default() };
        let nav = Nav::library_home(lib_ref()).with_tab(LibTab::Series);
        let lib = Library::from_komga(nav, "h", listing, true);
        assert_eq!(lib.root.as_deref(), Some(Path::new("komga://h")));
        let v = &lib.series[0].volumes[0];
        assert_eq!((v.path.as_path(), v.name.as_str(), v.caption.as_str(), v.kind), (Path::new("komga://h/series/S1"), "Berserk", "Berserk\n3 books", VolKind::Komga));
        let view = lib.komga.as_ref().unwrap();
        assert_eq!((view.page, view.pages, view.total, lib.series.len()), (1, 4, 100, 1));

        // Recommended: a section per shelf.
        let shelves = vec![
            Shelf { kind: ShelfKind::KeepReading, items: vec![item("komga://h/book/B1", "t", "c")] },
            Shelf { kind: ShelfKind::AddedSeries, items: vec![item("komga://h/series/S1", "s", "c")] },
        ];
        let lib = Library::from_komga(Nav::library_home(lib_ref()), "h", Listing { shelves, ..Default::default() }, true);
        let names: Vec<_> = lib.series.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["Keep Reading", "Recently Added Series"]);

        // A series page: the series itself first (its cover), then its books.
        let info = SeriesInfo { key: "komga://h/series/S1".into(), title: "Berserk".into(), ..Default::default() };
        let listing = Listing { items: vec![item("komga://h/book/B1", "One", "1 - One\n9 pages")], info: Some(info), ..Default::default() };
        let nav = Nav::Series { library: lib_ref(), series: Ref { id: "S1".into(), name: "Berserk".into() } };
        let lib = Library::from_komga(nav, "h", listing, true);
        assert_eq!(lib.series.len(), 2);
        assert_eq!(lib.series[0].volumes[0].path, Path::new("komga://h/series/S1"));
        assert_eq!(lib.series[1].volumes[0].path, Path::new("komga://h/book/B1"));
        assert!(lib.komga.unwrap().info.is_some());

        let failed = Library::komga_error(Nav::Libraries, "h", "boom".into());
        assert!(failed.is_empty() && failed.komga.is_some());
        assert_eq!(failed.error.as_deref(), Some("boom"));
    }

    #[test]
    fn server_progress_becomes_card_state_only_when_enabled() {
        use yosh_komga::browse::{Item, Listing, Nav, Read};
        let read = |page, completed| Some(Read { page, pages: 10, completed });
        let items = || {
            vec![
                Item { key: "komga://h/book/a".into(), read: read(4, false), ..Default::default() },
                Item { key: "komga://h/book/b".into(), read: read(10, true), ..Default::default() },
                Item { key: "komga://h/book/c".into(), read: None, ..Default::default() },
            ]
        };
        let on = Library::from_komga(Nav::Libraries, "h", Listing { items: items(), ..Default::default() }, true);
        let states: Vec<_> = on.series[0].volumes.iter().map(|v| v.remote).collect();
        assert_eq!(states, [Some(VolState::InProgress(0.4)), Some(VolState::Finished), None]);
        let off = Library::from_komga(Nav::Libraries, "h", Listing { items: items(), ..Default::default() }, false);
        assert!(off.series[0].volumes.iter().all(|v| v.remote.is_none()));
    }

    #[test]
    fn vol_state_transitions() {
        let mut progress: HashMap<String, (usize, usize)> = HashMap::new();
        let mut last_pages: HashMap<String, usize> = HashMap::new();

        // No data at all → Unread.
        assert_eq!(vol_state(&progress, &last_pages, "a"), VolState::Unread);

        // A last-page entry but no progress → started (pre-tracking volume).
        last_pages.insert("a".into(), 3);
        assert_eq!(
            vol_state(&progress, &last_pages, "a"),
            VolState::InProgress(0.0)
        );

        // Partway through → InProgress with the read fraction.
        progress.insert("b".into(), (5, 10));
        assert_eq!(
            vol_state(&progress, &last_pages, "b"),
            VolState::InProgress(0.5)
        );

        // Furthest reached the total → Finished.
        progress.insert("c".into(), (10, 10));
        assert_eq!(vol_state(&progress, &last_pages, "c"), VolState::Finished);

        // Re-reading past the end stays Finished (furthest >= total).
        progress.insert("d".into(), (12, 10));
        assert_eq!(vol_state(&progress, &last_pages, "d"), VolState::Finished);
    }

    #[test]
    fn series_status_labels() {
        use VolState::*;
        assert_eq!(series_status(&[Unread, Unread]), "2 unread");
        assert_eq!(series_status(&[Finished, Finished]), "Finished");
        assert_eq!(series_status(&[InProgress(0.5), Finished]), "Reading");
        assert_eq!(
            series_status(&[InProgress(0.5), Unread, Unread]),
            "Reading · 2 unread"
        );
        // An all-empty series reads as finished (no unread, none in progress).
        assert_eq!(series_status(&[]), "Finished");
    }

    #[test]
    fn scan_groups_nested_series() {
        // root/
        //   SeriesA/  v1.cbz  v2.cbz                  -> series "SeriesA" (2 vols)
        //   SeriesB/  ch1/<img>  ch2/<img>            -> series "SeriesB" (2 image-folder vols)
        //   loose.cbz                                 -> root is itself a series (1 vol)
        let tmp = std::env::temp_dir().join(format!("yosh_lib_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let a = tmp.join("SeriesA");
        let b = tmp.join("SeriesB");
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(b.join("ch1")).unwrap();
        std::fs::create_dir_all(b.join("ch2")).unwrap();
        std::fs::write(a.join("v1.cbz"), b"PK").unwrap();
        std::fs::write(a.join("v2.cbz"), b"PK").unwrap();
        std::fs::write(b.join("ch1").join("001.jpg"), b"\xff\xd8").unwrap();
        std::fs::write(b.join("ch2").join("001.jpg"), b"\xff\xd8").unwrap();
        std::fs::write(tmp.join("loose.cbz"), b"PK").unwrap();

        let lib = Library::scan(&tmp);
        let by_name: HashMap<&str, usize> = lib
            .series
            .iter()
            .map(|s| (s.name.as_str(), s.volumes.len()))
            .collect();
        assert_eq!(by_name.get("SeriesA"), Some(&2));
        assert_eq!(by_name.get("SeriesB"), Some(&2));
        // The root folder holds `loose.cbz` directly → it's a series too.
        let root_name = tmp.file_name().unwrap().to_str().unwrap();
        assert_eq!(by_name.get(root_name), Some(&1));

        // Captions drop the extension; "v1"/"v2" share no separator in their
        // common prefix, so nothing more is stripped.
        let a_captions: Vec<&str> = lib
            .series
            .iter()
            .find(|s| s.name == "SeriesA")
            .unwrap()
            .volumes
            .iter()
            .map(|v| v.caption.as_str())
            .collect();
        assert_eq!(a_captions, ["v1", "v2"]);

        // Smoke-check the read-state helpers don't choke on the scanned set.
        let progress = HashMap::new();
        let last_pages = HashMap::new();
        let _collapsed: HashSet<String> = HashSet::new();
        for v in lib.all_volumes() {
            let key = v.path.to_string_lossy().into_owned();
            assert_eq!(vol_state(&progress, &last_pages, &key), VolState::Unread);
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
