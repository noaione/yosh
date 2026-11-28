//! A small blocking client for the [Komga](https://komga.org) REST API (`/api/v1`),
//! authenticated with an API key (`X-API-Key`).
//!
//! Only what a reader needs: libraries, series, books, page lists and page bytes,
//! thumbnails, and read progress. Responses are plain `serde` models parsed from
//! JSON text, so the parsing is unit-tested against canned payloads without a server.
//!
//! The client is cheap to clone (it shares one `ureq::Agent`, so connections are
//! pooled) and `Send + Sync`, which is what lets several decode workers fetch pages
//! in parallel.

use std::time::Duration;

use serde::{Deserialize, Serialize};

const UA: &str = concat!("yosh/", env!("CARGO_PKG_VERSION"));
/// Largest body we accept for one page or thumbnail.
const MAX_BODY: u64 = 256 << 20;
/// How many items to ask for per page of a listing.
const PAGE_SIZE: usize = 200;

/// Why a request failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// 401 / 403: the API key is wrong, revoked, or may not see this item.
    Auth,
    /// 404: no such library / series / book / page.
    NotFound,
    /// Any other HTTP status.
    Http(u16),
    /// Connection, TLS, timeout or body-read failure.
    Io(String),
    /// The server answered but the body wasn't the JSON we expected.
    Parse(String),
    /// The configured base URL isn't usable.
    BadUrl(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Auth => write!(f, "Komga rejected the API key"),
            Error::NotFound => write!(f, "not found on the Komga server"),
            Error::Http(s) => write!(f, "Komga answered HTTP {s}"),
            Error::Io(e) => write!(f, "can't reach Komga: {e}"),
            Error::Parse(e) => write!(f, "unexpected Komga response: {e}"),
            Error::BadUrl(u) => write!(f, "not a usable server URL: {u}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<ureq::Error> for Error {
    fn from(e: ureq::Error) -> Self {
        match e {
            ureq::Error::StatusCode(401 | 403) => Error::Auth,
            ureq::Error::StatusCode(404) => Error::NotFound,
            ureq::Error::StatusCode(s) => Error::Http(s),
            other => Error::Io(other.to_string()),
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

// ---- models (only the fields yosh reads; Komga sends many more) ----------------

#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct Library {
    pub id: String,
    pub name: String,
}

/// Komga sends `null` for some empty text / lists; read those as the default.
fn nullable<'de, D, T>(d: D) -> std::result::Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de> + Default,
{
    Ok(Option::<T>::deserialize(d)?.unwrap_or_default())
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq, Eq)]
pub struct Author {
    #[serde(default, deserialize_with = "nullable")]
    pub name: String,
    #[serde(default, deserialize_with = "nullable")]
    pub role: String,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct Series {
    pub id: String,
    pub library_id: String,
    pub name: String,
    #[serde(default)]
    pub books_count: u32,
    #[serde(default)]
    pub metadata: SeriesMetadata,
    /// What the series' books say (authors, release date, a summary to fall back on).
    #[serde(default)]
    pub books_metadata: BooksMetadata,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct SeriesMetadata {
    #[serde(default, deserialize_with = "nullable")]
    pub title: String,
    #[serde(default, deserialize_with = "nullable")]
    pub title_sort: String,
    #[serde(default, deserialize_with = "nullable")]
    pub summary: String,
    /// `ONGOING`, `ENDED`, `ABANDONED`, `HIATUS`.
    #[serde(default, deserialize_with = "nullable")]
    pub status: String,
    #[serde(default, deserialize_with = "nullable")]
    pub publisher: String,
    #[serde(default, deserialize_with = "nullable")]
    pub genres: Vec<String>,
    #[serde(default, deserialize_with = "nullable")]
    pub tags: Vec<String>,
    #[serde(default)]
    pub age_rating: Option<u32>,
    #[serde(default, deserialize_with = "nullable")]
    pub language: String,
    /// `LEFT_TO_RIGHT`, `RIGHT_TO_LEFT`, `VERTICAL`, `WEBTOON`.
    #[serde(default, deserialize_with = "nullable")]
    pub reading_direction: String,
    #[serde(default)]
    pub total_book_count: Option<u32>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct BooksMetadata {
    #[serde(default, deserialize_with = "nullable")]
    pub authors: Vec<Author>,
    /// `YYYY-MM-DD` of the newest release.
    #[serde(default)]
    pub release_date: Option<String>,
    #[serde(default, deserialize_with = "nullable")]
    pub summary: String,
}

impl Series {
    /// The title to show: the metadata title, else the folder-derived name.
    pub fn title(&self) -> &str {
        if self.metadata.title.is_empty() { &self.name } else { &self.metadata.title }
    }

    /// The series' own summary, else the one its books carry.
    pub fn summary(&self) -> &str {
        if self.metadata.summary.is_empty() { &self.books_metadata.summary } else { &self.metadata.summary }
    }
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Book {
    pub id: String,
    pub series_id: String,
    #[serde(default, deserialize_with = "nullable")]
    pub series_title: String,
    pub name: String,
    #[serde(default)]
    pub number: f32,
    #[serde(default)]
    pub media: BookMedia,
    #[serde(default)]
    pub metadata: BookMetadata,
    /// The signed-in user's progress; absent when never opened.
    #[serde(default)]
    pub read_progress: Option<ReadProgress>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct BookMedia {
    /// `READY`, `UNKNOWN`, `ERROR`, `UNSUPPORTED`, `OUTDATED`.
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub pages_count: u32,
    /// `DIVINA` (page images: cbz/cbr/folders), `PDF` or `EPUB`. Absent on old servers.
    #[serde(default)]
    pub media_profile: String,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct BookMetadata {
    #[serde(default, deserialize_with = "nullable")]
    pub title: String,
    #[serde(default, deserialize_with = "nullable")]
    pub number: String,
    #[serde(default)]
    pub number_sort: f32,
    #[serde(default, deserialize_with = "nullable")]
    pub summary: String,
    #[serde(default)]
    pub release_date: Option<String>,
    #[serde(default, deserialize_with = "nullable")]
    pub authors: Vec<Author>,
}

impl Book {
    /// The title to show: the metadata title, else the file-derived name.
    pub fn title(&self) -> &str {
        if self.metadata.title.is_empty() { &self.name } else { &self.metadata.title }
    }

    /// Page-image media (comics), as opposed to PDF / EPUB. A server too old to say
    /// which (no `mediaProfile`) is taken to mean comics, since that's all it served.
    pub fn is_divina(&self) -> bool {
        matches!(self.media.media_profile.as_str(), "DIVINA" | "")
    }

    /// Whether yosh can read it: a comic whose pages Komga can serve.
    pub fn is_readable(&self) -> bool {
        self.is_divina() && self.media.status == "READY" && self.media.pages_count > 0
    }
}

/// Reading position. `page` is **1-based**, as Komga stores it.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
pub struct ReadProgress {
    pub page: u32,
    pub completed: bool,
}

/// One page of a book. `number` is 1-based.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct Page {
    pub number: u32,
    #[serde(default)]
    pub file_name: String,
    #[serde(default)]
    pub media_type: String,
}

/// Komga's (Spring's) paged envelope. `number` is the zero-based page.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Paged<T> {
    pub content: Vec<T>,
    #[serde(default)]
    pub number: usize,
    #[serde(default)]
    pub total_pages: usize,
    #[serde(default)]
    pub total_elements: usize,
    #[serde(default)]
    pub last: bool,
}

// ---- client --------------------------------------------------------------------

#[derive(Clone)]
pub struct Client {
    agent: ureq::Agent,
    /// `https://host[:port][/prefix]`, no trailing slash, no `/api`.
    base: String,
    key: String,
}

impl Client {
    /// `base_url` is the server's address as typed in a browser (a trailing slash,
    /// `/api` or `/api/v1` is tolerated); a missing scheme means `http://`.
    pub fn new(base_url: &str, api_key: &str) -> Result<Self> {
        let base = normalize_base(base_url)?;
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(10)))
            .timeout_global(Some(Duration::from_secs(60)))
            .build()
            .into();
        Ok(Self { agent, base, key: api_key.trim().to_string() })
    }

    pub fn base_url(&self) -> &str {
        &self.base
    }

    /// Cheapest authenticated call: succeeds iff the URL and key work.
    pub fn check(&self) -> Result<()> {
        self.get_text("/api/v1/libraries", &[]).map(|_| ())
    }

    pub fn libraries(&self) -> Result<Vec<Library>> {
        parse(&self.get_text("/api/v1/libraries", &[])?)
    }

    /// One page (zero-based) of a library's series, sorted by title; `search` filters by
    /// title like the web UI's search box.
    pub fn series_page(&self, library_id: &str, page: usize, size: usize, search: &str) -> Result<Paged<Series>> {
        let (page, size) = (page.to_string(), size.to_string());
        let mut query = vec![
            ("library_id", library_id),
            ("page", page.as_str()),
            ("size", size.as_str()),
            ("sort", "metadata.titleSort,asc"),
        ];
        if !search.trim().is_empty() {
            query.push(("search", search.trim()));
        }
        parse(&self.get_text("/api/v1/series", &query)?)
    }

    /// Every comic book of a series, in reading order (PDF / EPUB and unreadable books left out).
    pub fn books(&self, series_id: &str) -> Result<Vec<Book>> {
        let mut books: Vec<Book> =
            self.all_pages(&format!("/api/v1/series/{series_id}/books"), &[("sort", "metadata.numberSort,asc")])?;
        books.retain(Book::is_readable);
        Ok(books)
    }

    pub fn series_detail(&self, series_id: &str) -> Result<Series> {
        parse(&self.get_text(&format!("/api/v1/series/{series_id}"), &[])?)
    }

    // ---- the "Recommended" shelves of a library (first page of each, newest first) ----

    /// Books the user started and hasn't finished, most recently read first.
    pub fn books_in_progress(&self, library_id: &str, size: usize) -> Result<Vec<Book>> {
        self.shelf("/api/v1/books", library_id, size, &[("read_status", "IN_PROGRESS"), ("sort", "readProgress.readDate,desc")])
    }

    /// The next unread book of each series being read.
    pub fn books_on_deck(&self, library_id: &str, size: usize) -> Result<Vec<Book>> {
        self.shelf("/api/v1/books/ondeck", library_id, size, &[])
    }

    pub fn books_recently_released(&self, library_id: &str, size: usize) -> Result<Vec<Book>> {
        self.shelf("/api/v1/books", library_id, size, &[("sort", "metadata.releaseDate,desc")])
    }

    pub fn books_recently_added(&self, library_id: &str, size: usize) -> Result<Vec<Book>> {
        self.shelf("/api/v1/books", library_id, size, &[("sort", "createdDate,desc")])
    }

    pub fn series_recently_added(&self, library_id: &str, size: usize) -> Result<Vec<Series>> {
        self.shelf("/api/v1/series", library_id, size, &[("sort", "createdDate,desc")])
    }

    pub fn series_recently_updated(&self, library_id: &str, size: usize) -> Result<Vec<Series>> {
        self.shelf("/api/v1/series", library_id, size, &[("sort", "lastModifiedDate,desc")])
    }

    fn shelf<T: for<'de> Deserialize<'de>>(&self, path: &str, library_id: &str, size: usize, extra: &[(&str, &str)]) -> Result<Vec<T>> {
        let size = size.to_string();
        let mut query = vec![("library_id", library_id), ("page", "0"), ("size", size.as_str())];
        query.extend_from_slice(extra);
        Ok(parse::<Paged<T>>(&self.get_text(path, &query)?)?.content)
    }

    pub fn book(&self, book_id: &str) -> Result<Book> {
        parse(&self.get_text(&format!("/api/v1/books/{book_id}"), &[])?)
    }

    /// The pages of a book, in order.
    pub fn pages(&self, book_id: &str) -> Result<Vec<Page>> {
        parse(&self.get_text(&format!("/api/v1/books/{book_id}/pages"), &[])?)
    }

    /// The encoded bytes of page `number` (1-based), exactly as stored in the book.
    pub fn page_bytes(&self, book_id: &str, number: u32) -> Result<Vec<u8>> {
        self.get_bytes(&format!("/api/v1/books/{book_id}/pages/{number}"))
    }

    pub fn book_thumbnail(&self, book_id: &str) -> Result<Vec<u8>> {
        self.get_bytes(&format!("/api/v1/books/{book_id}/thumbnail"))
    }

    pub fn series_thumbnail(&self, series_id: &str) -> Result<Vec<u8>> {
        self.get_bytes(&format!("/api/v1/series/{series_id}/thumbnail"))
    }

    /// Record the reading position: `page` is 1-based; `completed` marks the book read.
    pub fn set_progress(&self, book_id: &str, page: u32, completed: bool) -> Result<()> {
        let url = format!("{}/api/v1/books/{book_id}/read-progress", self.base);
        let body = serde_json::to_string(&ReadProgress { page, completed }).map_err(|e| Error::Parse(e.to_string()))?;
        self.agent
            .patch(&url)
            .header("X-API-Key", &self.key)
            .header("User-Agent", UA)
            .header("Content-Type", "application/json")
            .send(body)?;
        Ok(())
    }

    /// The Komga web page of a book (for "open in browser").
    pub fn book_web_url(&self, book_id: &str) -> String {
        format!("{}/book/{book_id}", self.base)
    }

    fn all_pages<T: for<'de> Deserialize<'de>>(&self, path: &str, extra: &[(&str, &str)]) -> Result<Vec<T>> {
        let mut out = Vec::new();
        for page in 0.. {
            let page_s = page.to_string();
            let size_s = PAGE_SIZE.to_string();
            let mut query = vec![("page", page_s.as_str()), ("size", size_s.as_str())];
            query.extend_from_slice(extra);
            let envelope: Paged<T> = parse(&self.get_text(path, &query)?)?;
            let done = envelope.last || envelope.content.is_empty();
            out.extend(envelope.content);
            if done {
                break;
            }
        }
        Ok(out)
    }

    fn get_text(&self, path: &str, query: &[(&str, &str)]) -> Result<String> {
        let mut req = self.agent.get(format!("{}{path}", self.base)).header("X-API-Key", &self.key).header("User-Agent", UA);
        for (k, v) in query {
            req = req.query(k, v);
        }
        req.call()?.body_mut().read_to_string().map_err(|e| Error::Io(e.to_string()))
    }

    fn get_bytes(&self, path: &str) -> Result<Vec<u8>> {
        let mut resp = self
            .agent
            .get(format!("{}{path}", self.base))
            .header("X-API-Key", &self.key)
            .header("User-Agent", UA)
            .call()?;
        resp.body_mut().with_config().limit(MAX_BODY).read_to_vec().map_err(|e| Error::Io(e.to_string()))
    }
}

fn parse<T: for<'de> Deserialize<'de>>(text: &str) -> Result<T> {
    serde_json::from_str(text).map_err(|e| Error::Parse(e.to_string()))
}

/// `host`, `http://host:25600/`, `https://host/komga/api/v1` → a clean base URL.
pub fn normalize_base(input: &str) -> Result<String> {
    let t = input.trim();
    if t.is_empty() {
        return Err(Error::BadUrl(input.to_string()));
    }
    let with_scheme = if t.contains("://") { t.to_string() } else { format!("http://{t}") };
    if !(with_scheme.starts_with("http://") || with_scheme.starts_with("https://")) {
        return Err(Error::BadUrl(input.to_string()));
    }
    let mut s = with_scheme.trim_end_matches('/').to_string();
    for tail in ["/api/v1", "/api"] {
        if let Some(stripped) = s.strip_suffix(tail) {
            s = stripped.trim_end_matches('/').to_string();
        }
    }
    // Must still have a host after the scheme.
    let host = s.split("://").nth(1).unwrap_or("");
    if host.is_empty() || host.starts_with('/') {
        return Err(Error::BadUrl(input.to_string()));
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_urls_are_normalized() {
        assert_eq!(normalize_base("komga.lan:25600").unwrap(), "http://komga.lan:25600");
        assert_eq!(normalize_base(" https://k.example/ ").unwrap(), "https://k.example");
        assert_eq!(normalize_base("https://k.example/komga/api/v1/").unwrap(), "https://k.example/komga");
        assert_eq!(normalize_base("http://k/api").unwrap(), "http://k");
        assert!(normalize_base("").is_err());
        assert!(normalize_base("ftp://k").is_err());
        assert!(normalize_base("http://").is_err());
    }

    #[test]
    fn http_statuses_map_to_typed_errors() {
        assert_eq!(Error::from(ureq::Error::StatusCode(401)), Error::Auth);
        assert_eq!(Error::from(ureq::Error::StatusCode(403)), Error::Auth);
        assert_eq!(Error::from(ureq::Error::StatusCode(404)), Error::NotFound);
        assert_eq!(Error::from(ureq::Error::StatusCode(500)), Error::Http(500));
    }

    #[test]
    fn library_and_series_payloads_parse() {
        let libs: Vec<Library> = parse(r#"[{"id":"0A1","name":"Manga","root":"/data","unavailable":false}]"#).unwrap();
        assert_eq!(libs, vec![Library { id: "0A1".into(), name: "Manga".into() }]);

        let page: Paged<Series> = parse(
            r#"{"content":[{"id":"S1","libraryId":"0A1","name":"berserk","booksCount":41,
                "metadata":{"title":"Berserk","titleSort":"Berserk","status":"ONGOING"}},
               {"id":"S2","libraryId":"0A1","name":"akira"}],
               "last":true,"totalPages":1,"number":0}"#,
        )
        .unwrap();
        assert!(page.last);
        assert_eq!((page.number, page.total_pages), (0, 1));
        assert_eq!(page.content[0].title(), "Berserk");
        assert_eq!(page.content[0].books_count, 41);
        assert_eq!(page.content[1].title(), "akira", "falls back to the folder name");
    }

    #[test]
    fn book_payload_parses_with_and_without_progress() {
        let books: Paged<Book> = parse(
            r#"{"content":[
              {"id":"B1","seriesId":"S1","name":"Vol 1","number":1,
               "media":{"status":"READY","mediaType":"application/zip","pagesCount":200},
               "metadata":{"title":"Volume 1","number":"1","numberSort":1.0},
               "readProgress":{"page":42,"completed":false,"readDate":"2024-01-01T00:00:00Z"}},
              {"id":"B2","seriesId":"S1","name":"Vol 2","number":2,
               "media":{"status":"ERROR","pagesCount":0},"metadata":{}}],
             "last":false}"#,
        )
        .unwrap();
        let b = &books.content;
        assert_eq!(b[0].title(), "Volume 1");
        assert!(b[0].is_readable());
        assert_eq!(b[0].read_progress, Some(ReadProgress { page: 42, completed: false }));
        assert_eq!(b[1].title(), "Vol 2");
        assert!(!b[1].is_readable());
        assert_eq!(b[1].read_progress, None);
        assert!(!books.last);
    }

    #[test]
    fn series_metadata_parses_and_tolerates_nulls() {
        let s: Series = parse(
            r#"{"id":"S1","libraryId":"L","name":"berserk","booksCount":3,
                "metadata":{"title":"Berserk","status":"ONGOING","summary":"","publisher":null,
                  "genres":["Action","Dark Fantasy"],"tags":null,"ageRating":18,"language":"en",
                  "readingDirection":"RIGHT_TO_LEFT","totalBookCount":null},
                "booksMetadata":{"authors":[{"name":"Miura","role":"writer"}],"releaseDate":"1989-08-25","summary":"Guts."}}"#,
        )
        .unwrap();
        assert_eq!(s.metadata.genres, ["Action", "Dark Fantasy"]);
        assert!(s.metadata.tags.is_empty() && s.metadata.publisher.is_empty());
        assert_eq!((s.metadata.age_rating, s.metadata.total_book_count), (Some(18), None));
        assert_eq!(s.books_metadata.authors[0].name, "Miura");
        assert_eq!(s.books_metadata.release_date.as_deref(), Some("1989-08-25"));
        assert_eq!(s.summary(), "Guts.", "falls back to the books' summary");
    }

    #[test]
    fn only_comic_books_are_readable() {
        let book = |profile: &str, status: &str, pages: u32| Book {
            media: BookMedia { status: status.into(), pages_count: pages, media_profile: profile.into() },
            ..Default::default()
        };
        assert!(book("DIVINA", "READY", 10).is_readable());
        assert!(book("", "READY", 10).is_readable(), "old servers send no profile");
        assert!(!book("PDF", "READY", 10).is_readable());
        assert!(!book("EPUB", "READY", 10).is_readable());
        assert!(!book("DIVINA", "ERROR", 10).is_readable());
        assert!(!book("DIVINA", "READY", 0).is_readable());
    }

    #[test]
    fn paged_envelope_reports_totals() {
        let p: Paged<Library> = parse(
            r#"{"content":[{"id":"1","name":"a"}],"number":2,"size":30,"totalElements":71,"totalPages":3,"last":true,"first":false}"#,
        )
        .unwrap();
        assert_eq!((p.number, p.total_pages, p.total_elements, p.last), (2, 3, 71, true));
    }

    #[test]
    fn page_list_parses() {
        let pages: Vec<Page> = parse(
            r#"[{"number":1,"fileName":"001.jpg","mediaType":"image/jpeg","width":800,"height":1200,"sizeBytes":1},
                {"number":2,"fileName":"002.webp","mediaType":"image/webp"}]"#,
        )
        .unwrap();
        assert_eq!(pages.len(), 2);
        assert_eq!(pages[1].file_name, "002.webp");
    }

    #[test]
    fn progress_serializes_as_komga_expects() {
        assert_eq!(serde_json::to_string(&ReadProgress { page: 7, completed: true }).unwrap(), r#"{"page":7,"completed":true}"#);
    }

    #[test]
    fn garbage_is_a_parse_error() {
        assert!(matches!(parse::<Vec<Library>>("<html>"), Err(Error::Parse(_))));
    }
}
