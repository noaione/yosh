use std::io;
use std::sync::Arc;

use komga_api::{Client, Error, Page};
use yosh_image::source::PageSource;

type Fetch = dyn Fn(u32) -> Result<Vec<u8>, Error> + Send + Sync;

/// One Komga book as a [`PageSource`]. The page list is fetched once when the book
/// is opened; each `read_page` downloads that page's bytes.
pub struct KomgaSource {
    pages: Vec<Page>,
    fetch: Arc<Fetch>,
}

impl KomgaSource {
    /// Fetch the book's page list and bind page downloads to `client`.
    pub fn open(client: &Client, book_id: &str) -> Result<Self, Error> {
        let pages = client.pages(book_id)?;
        let (client, book_id) = (client.clone(), book_id.to_string());
        Ok(Self::from_parts(pages, move |n| client.page_bytes(&book_id, n)))
    }

    /// A source over an explicit page list and download function (also what tests use).
    pub fn from_parts(pages: Vec<Page>, fetch: impl Fn(u32) -> Result<Vec<u8>, Error> + Send + Sync + 'static) -> Self {
        Self { pages, fetch: Arc::new(fetch) }
    }
}

impl PageSource for KomgaSource {
    fn len(&self) -> usize {
        self.pages.len()
    }

    fn name(&self, i: usize) -> &str {
        &self.pages[i].file_name
    }

    fn read_page(&self, i: usize) -> io::Result<Arc<Vec<u8>>> {
        let page = self.pages.get(i).ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no such page"))?;
        (self.fetch)(page.number).map(Arc::new).map_err(|e| {
            let kind = match e {
                Error::NotFound => io::ErrorKind::NotFound,
                Error::Auth => io::ErrorKind::PermissionDenied,
                _ => io::ErrorKind::Other,
            };
            io::Error::new(kind, e.to_string())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(n: u32, name: &str) -> Page {
        Page { number: n, file_name: name.into(), media_type: "image/jpeg".into() }
    }

    #[test]
    fn pages_are_fetched_by_their_one_based_number() {
        let src = KomgaSource::from_parts(vec![page(1, "a.jpg"), page(2, "b.jpg")], |n| Ok(vec![n as u8]));
        assert_eq!(src.len(), 2);
        assert_eq!(src.name(1), "b.jpg");
        assert_eq!(*src.read_page(0).unwrap(), vec![1]);
        assert_eq!(*src.read_page(1).unwrap(), vec![2]);
        assert!(src.read_page(2).is_err());
    }

    #[test]
    fn http_errors_become_io_errors() {
        let src = KomgaSource::from_parts(vec![page(1, "a.jpg")], |_| Err(Error::Auth));
        assert_eq!(src.read_page(0).unwrap_err().kind(), io::ErrorKind::PermissionDenied);
        let src = KomgaSource::from_parts(vec![page(1, "a.jpg")], |_| Err(Error::Http(500)));
        assert_eq!(src.read_page(0).unwrap_err().kind(), io::ErrorKind::Other);
    }
}
