//! Volume keys: `komga://<host>/book/<id>`, `.../series/<id>` and `.../library/<id>`.
//!
//! yosh identifies a volume by one opaque string (a filesystem path today) across its
//! per-volume maps. A Komga book or series gets the same kind of string, so those maps
//! work unchanged; `host` keeps books from two servers apart.

const SCHEME: &str = "komga://";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Book,
    Series,
    Library,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Key {
    pub host: String,
    pub kind: Kind,
    pub id: String,
}

/// The `host[:port][/prefix]` part of a server's base URL, made safe to embed in a key.
pub fn host_of(base_url: &str) -> String {
    let rest = base_url.split("://").nth(1).unwrap_or(base_url);
    rest.trim_end_matches('/').replace('/', "~")
}

/// The library root key of a server: what yosh stores as its library folder.
pub fn root(host: &str) -> String {
    format!("{SCHEME}{host}")
}

pub fn book(host: &str, id: &str) -> String {
    format!("{SCHEME}{host}/book/{id}")
}

pub fn library(host: &str, id: &str) -> String {
    format!("{SCHEME}{host}/library/{id}")
}

pub fn series(host: &str, id: &str) -> String {
    format!("{SCHEME}{host}/series/{id}")
}

pub fn is_komga(key: &str) -> bool {
    key.starts_with(SCHEME)
}

pub fn parse(key: &str) -> Option<Key> {
    let rest = key.strip_prefix(SCHEME)?;
    let mut it = rest.rsplitn(3, '/');
    let id = it.next()?;
    let kind = match it.next()? {
        "book" => Kind::Book,
        "series" => Kind::Series,
        "library" => Kind::Library,
        _ => return None,
    };
    let host = it.next()?;
    (!id.is_empty() && !host.is_empty()).then(|| Key { host: host.to_string(), kind, id: id.to_string() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_round_trip() {
        let h = host_of("https://k.example/komga/");
        assert_eq!(h, "k.example~komga");
        let k = book(&h, "0ABC");
        assert!(is_komga(&k));
        assert_eq!(parse(&k), Some(Key { host: h.clone(), kind: Kind::Book, id: "0ABC".into() }));
        assert_eq!(parse(&series("lan:25600", "S1")).unwrap().kind, Kind::Series);
        assert_eq!(parse(&library("lan:25600", "L1")).unwrap().kind, Kind::Library);
    }

    #[test]
    fn root_key_is_not_a_book_or_series() {
        assert_eq!(root("h"), "komga://h");
        assert!(is_komga(&root("h")));
        assert_eq!(parse(&root("h")), None);
    }

    #[test]
    fn non_komga_and_malformed_keys_are_rejected() {
        assert!(!is_komga("/home/me/vol1.cbz"));
        assert_eq!(parse("/home/me/vol1.cbz"), None);
        assert_eq!(parse("komga://h/page/1"), None);
        assert_eq!(parse("komga://h/book/"), None);
        assert_eq!(parse("komga://book/1"), None);
    }
}
