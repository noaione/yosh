//! Browsing a Komga server the way its web UI does: **libraries → a library (a
//! *Recommended* page of shelves, or its paginated, searchable *Series* list) → a
//! series (its details and books)**. Each [`Nav`] is one view; [`list`] fetches it and
//! turns it into a [`Listing`] of keyed [`Item`]s (plus the series details or the
//! shelves, where the view has them).
//!
//! Only comics (Komga's `DIVINA` media profile) are listed as books; PDF and EPUB
//! books are left out.

use komga_api::{Book, Client, Error, Library, Paged, Series};

use crate::key::{self, Key, Kind};

/// Series shown per page of a library's Series tab.
pub const SERIES_PER_PAGE: usize = 30;
/// Cards per Recommended shelf.
pub const SHELF_SIZE: usize = 20;

/// A library or series: its server id and the name shown in the breadcrumb.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Ref {
    pub id: String,
    pub name: String,
}

/// The two tabs of a library page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LibTab {
    #[default]
    Recommended,
    Series,
}

/// Where the user is in the server.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub enum Nav {
    /// The server's libraries.
    #[default]
    Libraries,
    /// One library: its Recommended shelves, or its Series list (`page` is zero-based,
    /// `search` filters by title).
    Library { library: Ref, tab: LibTab, page: usize, search: String },
    /// One series: its details and books.
    Series { library: Ref, series: Ref },
}

impl Nav {
    /// A library's front page (the Recommended tab).
    pub fn library_home(library: Ref) -> Nav {
        Nav::Library { library, tab: LibTab::Recommended, page: 0, search: String::new() }
    }

    /// The breadcrumb trail ending here: each crumb is its label and where it leads.
    pub fn crumbs(&self) -> Vec<(String, Nav)> {
        let mut out = vec![("Komga".to_string(), Nav::Libraries)];
        match self {
            Nav::Libraries => {}
            Nav::Library { library, .. } => out.push((library.name.clone(), Nav::library_home(library.clone()))),
            Nav::Series { library, series } => {
                out.push((library.name.clone(), Nav::library_home(library.clone())));
                out.push((series.name.clone(), self.clone()));
            }
        }
        out
    }

    /// Where opening the item `key` (titled `title`) from this view leads; `None` for a
    /// book (that is read, not navigated to) or an item that doesn't belong here.
    pub fn child(&self, key: &Key, title: &str) -> Option<Nav> {
        let named = Ref { id: key.id.clone(), name: title.to_string() };
        match (self, key.kind) {
            (Nav::Libraries, Kind::Library) => Some(Nav::library_home(named)),
            (Nav::Library { library, .. }, Kind::Series) => Some(Nav::Series { library: library.clone(), series: named }),
            _ => None,
        }
    }

    /// The same library on another tab.
    pub fn with_tab(&self, tab: LibTab) -> Nav {
        match self {
            Nav::Library { library, search, .. } => Nav::Library { library: library.clone(), tab, page: 0, search: search.clone() },
            other => other.clone(),
        }
    }

    /// The same Series list on another page.
    pub fn with_page(&self, page: usize) -> Nav {
        match self {
            Nav::Library { library, tab, search, .. } => {
                Nav::Library { library: library.clone(), tab: *tab, page, search: search.clone() }
            }
            other => other.clone(),
        }
    }

    /// The library's Series list filtered by `search`, back on the first page.
    pub fn with_search(&self, search: &str) -> Nav {
        match self {
            Nav::Library { library, .. } => {
                Nav::Library { library: library.clone(), tab: LibTab::Series, page: 0, search: search.trim().to_string() }
            }
            other => other.clone(),
        }
    }
}

/// How far the signed-in user has read a book.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Read {
    /// Last page read (1-based) and the book's page count.
    pub page: u32,
    pub pages: u32,
    pub completed: bool,
}

/// The count shown under a card's caption: the UI formats it ("12 books") in its language.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Detail {
    #[default]
    None,
    /// A series' number of books.
    Books(usize),
    /// A book's number of pages.
    Pages(usize),
}

/// One card: a library, a series or a book.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Item {
    /// The `komga://` key (its kind says what opening it does).
    pub key: String,
    pub title: String,
    /// The text under the card (up to two lines), before `detail`.
    pub caption: String,
    pub detail: Detail,
    /// A book's reading progress on the server (`None`: never opened, or not a book).
    pub read: Option<Read>,
}

/// The rows of the Recommended page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShelfKind {
    KeepReading,
    OnDeck,
    Released,
    AddedBooks,
    AddedSeries,
    UpdatedSeries,
}

/// A row of cards on the Recommended page (the UI titles it by `kind`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shelf {
    pub kind: ShelfKind,
    pub items: Vec<Item>,
}

/// The details shown above a series' books.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SeriesInfo {
    /// The series' key: its cover is the series thumbnail.
    pub key: String,
    pub title: String,
    pub summary: String,
    /// The server's raw `ONGOING` / `ENDED` / `ABANDONED` / `HIATUS` (the UI words it).
    pub status: String,
    pub publisher: String,
    pub language: String,
    /// The server's raw `LEFT_TO_RIGHT` / `RIGHT_TO_LEFT` / `VERTICAL` / `WEBTOON`.
    pub reading_direction: String,
    pub age_rating: Option<u32>,
    pub authors: Vec<String>,
    pub genres: Vec<String>,
    pub tags: Vec<String>,
    /// `YYYY-MM-DD` of the newest release.
    pub release_date: String,
    pub book_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Listing {
    /// Library list / Series tab / a series' books.
    pub items: Vec<Item>,
    /// A library's Recommended page (empty shelves are left out).
    pub shelves: Vec<Shelf>,
    /// A series page's details.
    pub info: Option<SeriesInfo>,
    /// Zero-based current page and the page count (1 for unpaginated views).
    pub page: usize,
    pub pages: usize,
    /// Items across all pages (Series tab: the library's matching count).
    pub total: usize,
}

/// Fetch the view `nav` describes.
pub fn list(client: &Client, nav: &Nav) -> Result<Listing, Error> {
    let host = key::host_of(client.base_url());
    Ok(match nav {
        Nav::Libraries => libraries_listing(&host, client.libraries()?),
        Nav::Library { library, tab: LibTab::Series, page, search } => {
            series_listing(&host, client.series_page(&library.id, *page, SERIES_PER_PAGE, search)?)
        }
        Nav::Library { library, tab: LibTab::Recommended, .. } => recommended(client, &host, &library.id)?,
        Nav::Series { series, .. } => {
            // The details and the book list are independent requests: do them together.
            let (detail, books) = std::thread::scope(|s| {
                let detail = s.spawn(|| client.series_detail(&series.id));
                let books = s.spawn(|| client.books(&series.id));
                (join(detail), join(books))
            });
            series_page(&host, &detail?, books?)
        }
    })
}

/// Where the book `book_id` lives, as the [`Nav::Series`] to show it: the "back to the
/// series" target for a book being read.
pub fn locate_book(client: &Client, book_id: &str) -> Result<Nav, Error> {
    let book = client.book(book_id)?;
    let series = client.series_detail(&book.series_id)?;
    let library_name = client.libraries()?.into_iter().find(|l| l.id == series.library_id).map(|l| l.name).unwrap_or_default();
    Ok(Nav::Series {
        library: Ref { id: series.library_id.clone(), name: library_name },
        series: Ref { id: series.id.clone(), name: series.title().to_string() },
    })
}

fn join<T>(h: std::thread::ScopedJoinHandle<'_, Result<T, Error>>) -> Result<T, Error> {
    h.join().unwrap_or_else(|_| Err(Error::Io("worker panicked".into())))
}

/// The book `delta` places after (negative: before) `book_id` in its series, as a key.
/// `Ok(None)` at either end of the series.
pub fn sibling_book(client: &Client, book_id: &str, delta: i64) -> Result<Option<String>, Error> {
    let host = key::host_of(client.base_url());
    let series_id = client.book(book_id)?.series_id;
    let ids: Vec<String> = client.books(&series_id)?.into_iter().map(|b| b.id).collect();
    Ok(neighbor(&ids, book_id, delta).map(|i| key::book(&host, &ids[i])))
}

/// The keys of every readable book in `book_id`'s series, in reading order (what `[` / `]`
/// walk through; fetched when a book is opened so stepping needs no request).
pub fn series_book_keys(client: &Client, book_id: &str) -> Result<Vec<String>, Error> {
    let host = key::host_of(client.base_url());
    let series_id = client.book(book_id)?.series_id;
    Ok(client.books(&series_id)?.into_iter().map(|b| key::book(&host, &b.id)).collect())
}

/// The index `delta` places from `current` in `ids`, if there is one.
fn neighbor(ids: &[String], current: &str, delta: i64) -> Option<usize> {
    let at = ids.iter().position(|i| i == current)? as i64;
    usize::try_from(at + delta).ok().filter(|&i| i < ids.len())
}

/// Where Komga says reading should resume: the 0-based page index of the last page read,
/// or the first page for a finished book. `None` when the book was never opened.
pub fn resume_index(read: Option<komga_api::ReadProgress>) -> Option<usize> {
    let p = read?;
    Some(if p.completed { 0 } else { (p.page as usize).saturating_sub(1) })
}

/// The six shelves of the Recommended page, fetched in parallel (one request each).
fn recommended(client: &Client, host: &str, library_id: &str) -> Result<Listing, Error> {
    let n = SHELF_SIZE;
    let (reading, deck, released, added, new_series, updated) = std::thread::scope(|s| {
        let reading = s.spawn(|| client.books_in_progress(library_id, n));
        let deck = s.spawn(|| client.books_on_deck(library_id, n));
        let released = s.spawn(|| client.books_recently_released(library_id, n));
        let added = s.spawn(|| client.books_recently_added(library_id, n));
        let new_series = s.spawn(|| client.series_recently_added(library_id, n));
        let updated = s.spawn(|| client.series_recently_updated(library_id, n));
        (join(reading), join(deck), join(released), join(added), join(new_series), join(updated))
    });
    let shelves = [
        book_shelf(ShelfKind::KeepReading, host, reading?),
        book_shelf(ShelfKind::OnDeck, host, deck?),
        book_shelf(ShelfKind::Released, host, released?),
        book_shelf(ShelfKind::AddedBooks, host, added?),
        series_shelf(ShelfKind::AddedSeries, host, new_series?),
        series_shelf(ShelfKind::UpdatedSeries, host, updated?),
    ]
    .into_iter()
    .flatten()
    .collect();
    Ok(Listing { shelves, pages: 1, ..Default::default() })
}

fn libraries_listing(host: &str, libraries: Vec<Library>) -> Listing {
    let items: Vec<Item> = libraries
        .into_iter()
        .map(|l| Item { key: key::library(host, &l.id), caption: l.name.clone(), title: l.name, ..Default::default() })
        .collect();
    Listing { total: items.len(), items, pages: 1, ..Default::default() }
}

fn series_listing(host: &str, page: Paged<Series>) -> Listing {
    let items = page.content.iter().map(|s| series_item(host, s)).collect();
    Listing { items, page: page.number, pages: page.total_pages.max(1), total: page.total_elements, ..Default::default() }
}

fn series_page(host: &str, detail: &Series, books: Vec<Book>) -> Listing {
    let items: Vec<Item> = books.iter().map(|b| book_item(host, b, false)).collect();
    let meta = &detail.metadata;
    let info = SeriesInfo {
        key: key::series(host, &detail.id),
        title: detail.title().to_string(),
        summary: detail.summary().trim().to_string(),
        status: meta.status.clone(),
        publisher: meta.publisher.clone(),
        language: meta.language.clone(),
        reading_direction: meta.reading_direction.clone(),
        age_rating: meta.age_rating,
        authors: unique_authors(&detail.books_metadata.authors),
        genres: meta.genres.clone(),
        tags: meta.tags.clone(),
        release_date: detail.books_metadata.release_date.clone().unwrap_or_default(),
        book_count: items.len(),
    };
    Listing { total: items.len(), items, info: Some(info), pages: 1, ..Default::default() }
}

fn series_item(host: &str, s: &Series) -> Item {
    let title = s.title().to_string();
    let detail = if s.books_count == 0 { Detail::None } else { Detail::Books(s.books_count as usize) };
    Item { key: key::series(host, &s.id), caption: title.clone(), title, detail, ..Default::default() }
}

/// A book card. On a shelf the caption leads with the series (the cards come from many
/// series); inside a series it shows the page count instead.
fn book_item(host: &str, b: &Book, with_series: bool) -> Item {
    let number = if b.metadata.number.is_empty() { format_number(b.number) } else { b.metadata.number.clone() };
    let title = b.title().to_string();
    let label = if title.is_empty() { format!("#{number}") } else { format!("{number} - {title}") };
    // On a shelf the cards come from many series, so the series leads; inside a series the
    // page count does (the UI words it).
    let (caption, detail) = if with_series {
        (format!("{}\n{label}", b.series_title), Detail::None)
    } else {
        (label, Detail::Pages(b.media.pages_count as usize))
    };
    let read = b.read_progress.map(|p| Read { page: p.page, pages: b.media.pages_count, completed: p.completed });
    Item { key: key::book(host, &b.id), title, caption, detail, read }
}

fn book_shelf(kind: ShelfKind, host: &str, books: Vec<Book>) -> Option<Shelf> {
    let items: Vec<Item> = books.iter().filter(|b| b.is_readable()).map(|b| book_item(host, b, true)).collect();
    (!items.is_empty()).then_some(Shelf { kind, items })
}

fn series_shelf(kind: ShelfKind, host: &str, series: Vec<Series>) -> Option<Shelf> {
    let items: Vec<Item> = series.iter().map(|s| series_item(host, s)).collect();
    (!items.is_empty()).then_some(Shelf { kind, items })
}

fn format_number(n: f32) -> String {
    if n.fract() == 0.0 { format!("{}", n as i64) } else { format!("{n}") }
}

/// The creators worth showing: writers and pencillers, each name once, in order.
fn unique_authors(authors: &[komga_api::Author]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for a in authors {
        let wanted = a.role.eq_ignore_ascii_case("writer") || a.role.eq_ignore_ascii_case("penciller");
        if wanted && !a.name.is_empty() && !out.contains(&a.name) {
            out.push(a.name.clone());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use komga_api::{Author, BookMedia, BookMetadata, BooksMetadata, SeriesMetadata};

    fn r(id: &str, name: &str) -> Ref {
        Ref { id: id.into(), name: name.into() }
    }

    fn key_of(k: String) -> Key {
        key::parse(&k).unwrap()
    }

    fn book(id: &str, number: &str, title: &str, pages: u32, profile: &str) -> Book {
        Book {
            id: id.into(),
            series_title: "Berserk".into(),
            media: BookMedia { status: "READY".into(), pages_count: pages, media_profile: profile.into() },
            metadata: BookMetadata { number: number.into(), title: title.into(), ..Default::default() },
            ..Default::default()
        }
    }

    #[test]
    fn crumbs_lead_back_up_the_tree() {
        let nav = Nav::Series { library: r("L", "Manga"), series: r("S", "Berserk") };
        let crumbs = nav.crumbs();
        let labels: Vec<_> = crumbs.iter().map(|(l, _)| l.as_str()).collect();
        assert_eq!(labels, ["Komga", "Manga", "Berserk"]);
        assert_eq!(crumbs[0].1, Nav::Libraries);
        assert_eq!(crumbs[1].1, Nav::library_home(r("L", "Manga")));
        assert_eq!(Nav::Libraries.crumbs().len(), 1);
    }

    #[test]
    fn opening_an_item_descends_one_level() {
        let lib = key_of(key::library("h", "L1"));
        let home = Nav::Libraries.child(&lib, "Manga").unwrap();
        assert_eq!(home, Nav::library_home(r("L1", "Manga")));
        // Series open from either tab of the library, books never navigate.
        let ser = key_of(key::series("h", "S1"));
        let expected = Nav::Series { library: r("L1", "Manga"), series: r("S1", "Berserk") };
        assert_eq!(home.child(&ser, "Berserk"), Some(expected.clone()));
        assert_eq!(home.with_tab(LibTab::Series).child(&ser, "Berserk"), Some(expected));
        assert_eq!(home.child(&key_of(key::book("h", "B")), "x"), None);
        assert_eq!(Nav::Libraries.child(&ser, "x"), None);
    }

    #[test]
    fn tabs_paging_and_searching_stay_inside_the_library() {
        let home = Nav::library_home(r("L", "Manga"));
        let series = home.with_tab(LibTab::Series);
        assert_eq!(series, Nav::Library { library: r("L", "Manga"), tab: LibTab::Series, page: 0, search: String::new() });
        assert_eq!(series.with_page(4).with_page(5), Nav::Library { library: r("L", "Manga"), tab: LibTab::Series, page: 5, search: String::new() });
        // Searching always lands on the Series tab, first page.
        assert_eq!(home.with_search("  new "), Nav::Library { library: r("L", "Manga"), tab: LibTab::Series, page: 0, search: "new".into() });
        assert_eq!(Nav::Libraries.with_page(2), Nav::Libraries);
    }

    #[test]
    fn siblings_are_the_neighbours_in_the_series() {
        let ids: Vec<String> = ["a", "b", "c"].iter().map(|s| s.to_string()).collect();
        assert_eq!(neighbor(&ids, "b", 1), Some(2));
        assert_eq!(neighbor(&ids, "b", -1), Some(0));
        assert_eq!(neighbor(&ids, "a", -1), None);
        assert_eq!(neighbor(&ids, "c", 1), None);
        assert_eq!(neighbor(&ids, "zzz", 1), None);
    }

    #[test]
    fn resume_follows_the_servers_progress() {
        use komga_api::ReadProgress;
        assert_eq!(resume_index(None), None);
        assert_eq!(resume_index(Some(ReadProgress { page: 42, completed: false })), Some(41));
        assert_eq!(resume_index(Some(ReadProgress { page: 200, completed: true })), Some(0), "a finished book starts over");
        assert_eq!(resume_index(Some(ReadProgress { page: 0, completed: false })), Some(0));
    }

    #[test]
    fn book_cards_carry_the_servers_read_state() {
        let mut b = book("B1", "1", "One", 30, "DIVINA");
        assert_eq!(book_item("h", &b, false).read, None);
        b.read_progress = Some(komga_api::ReadProgress { page: 12, completed: false });
        assert_eq!(book_item("h", &b, false).read, Some(Read { page: 12, pages: 30, completed: false }));
    }

    #[test]
    fn libraries_list_as_cards() {
        let l = libraries_listing("h", vec![Library { id: "1".into(), name: "Manga".into() }]);
        assert_eq!(l.items, [Item { key: "komga://h/library/1".into(), title: "Manga".into(), caption: "Manga".into(), ..Default::default() }]);
        assert_eq!((l.page, l.pages, l.total), (0, 1, 1));
    }

    #[test]
    fn series_pages_carry_their_totals_and_book_counts() {
        let s = |id: &str, n: u32| Series { id: id.into(), name: id.into(), books_count: n, ..Default::default() };
        let page = Paged { content: vec![s("a", 1), s("b", 12), s("c", 0)], number: 1, total_pages: 4, total_elements: 100, last: false };
        let l = series_listing("h", page);
        let details: Vec<_> = l.items.iter().map(|i| (i.caption.as_str(), i.detail)).collect();
        assert_eq!(details, [("a", Detail::Books(1)), ("b", Detail::Books(12)), ("c", Detail::None)]);
        assert_eq!((l.page, l.pages, l.total), (1, 4, 100));
        assert_eq!(l.items[0].key, "komga://h/series/a");
    }

    #[test]
    fn an_empty_result_still_has_one_page() {
        let l = series_listing("h", Paged { content: vec![], number: 0, total_pages: 0, total_elements: 0, last: true });
        assert_eq!((l.pages, l.total), (1, 0));
    }

    #[test]
    fn book_cards_say_what_matters_where_they_are() {
        let b = book("B1", "20", "Exceeding 10,000", 29, "DIVINA");
        let on_shelf = book_item("h", &b, true);
        assert_eq!((on_shelf.caption.as_str(), on_shelf.detail), ("Berserk\n20 - Exceeding 10,000", Detail::None));
        let in_series = book_item("h", &b, false);
        assert_eq!((in_series.caption.as_str(), in_series.detail), ("20 - Exceeding 10,000", Detail::Pages(29)));
        let untitled = book("B2", "", "", 1, "DIVINA");
        assert_eq!(book_item("h", &untitled, false).caption, "#0");
    }

    #[test]
    fn shelves_drop_non_comics_and_vanish_when_empty() {
        let books = vec![book("B1", "1", "a", 10, "DIVINA"), book("B2", "2", "b", 10, "EPUB")];
        let shelf = book_shelf(ShelfKind::AddedBooks, "h", books).unwrap();
        assert_eq!(shelf.items.len(), 1);
        assert_eq!(shelf.items[0].key, "komga://h/book/B1");
        assert!(book_shelf(ShelfKind::OnDeck, "h", vec![book("B3", "1", "c", 10, "PDF")]).is_none());
        assert!(series_shelf(ShelfKind::AddedSeries, "h", vec![]).is_none());
    }

    #[test]
    fn a_series_page_has_details_and_only_its_comic_books() {
        let detail = Series {
            id: "S1".into(),
            name: "berserk".into(),
            metadata: SeriesMetadata {
                title: "Berserk".into(),
                status: "ONGOING".into(),
                reading_direction: "RIGHT_TO_LEFT".into(),
                genres: vec!["Action".into()],
                age_rating: Some(18),
                ..Default::default()
            },
            books_metadata: BooksMetadata {
                authors: vec![
                    Author { name: "Miura".into(), role: "writer".into() },
                    Author { name: "Miura".into(), role: "penciller".into() },
                    Author { name: "Mori".into(), role: "Penciller".into() },
                    Author { name: "Colorist Person".into(), role: "colorist".into() },
                    Author { name: "Editor Person".into(), role: "editor".into() },
                ],
                release_date: Some("1989-08-25".into()),
                summary: "Guts.".into(),
            },
            ..Default::default()
        };
        let l = series_page("h", &detail, vec![book("B1", "1", "One", 9, "DIVINA")]);
        let info = l.info.unwrap();
        assert_eq!((info.title.as_str(), info.status.as_str(), info.reading_direction.as_str()), ("Berserk", "ONGOING", "RIGHT_TO_LEFT"));
        assert_eq!((info.summary.as_str(), info.authors.as_slice()), ("Guts.", ["Miura".to_string(), "Mori".to_string()].as_slice()));
        assert_eq!((info.age_rating, info.book_count, info.key.as_str()), (Some(18), 1, "komga://h/series/S1"));
        assert_eq!(l.items.len(), 1);
    }
}
