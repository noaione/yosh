//! Reading-progress sync, as a small state machine the shell drives once per frame.
//!
//! The shell tells it which page (1-based) the reader shows; it decides *when* to send:
//! never for the page a book was opened on (merely opening must not rewrite your Komga
//! progress), then a moment after the page settles (so flipping fast sends once), and on
//! demand when the book is left or the app closes.

use std::time::{Duration, Instant};

/// How long a page must stay put before its progress is sent.
pub const DEBOUNCE: Duration = Duration::from_millis(1500);

/// A progress update to send: `(book id, page, completed)`, the page 1-based.
pub type Update = (String, u32, bool);

#[derive(Default)]
pub struct ProgressSync {
    book: Option<String>,
    /// The last page Komga is known to have (the page the book opened on, or the last one sent).
    synced: Option<u32>,
    /// A page waiting to be sent, and when it appeared.
    pending: Option<(u32, bool, Instant)>,
}

impl ProgressSync {
    /// A new book was opened (`None`: something that isn't a Komga book). Whatever was
    /// pending for the previous book is the caller's to [`flush`](Self::flush) first.
    pub fn open(&mut self, book: Option<String>) {
        *self = Self { book, ..Self::default() };
    }

    /// The reader shows `page` (1-based) of a `total`-page book.
    pub fn observe(&mut self, page: u32, total: u32, now: Instant) {
        if self.book.is_none() || page == 0 {
            return;
        }
        let Some(synced) = self.synced else {
            self.synced = Some(page); // the opening page: the baseline, never sent
            return;
        };
        if page == synced {
            self.pending = None; // back where Komga already has us
        } else if self.pending.map(|(p, ..)| p) != Some(page) {
            self.pending = Some((page, total > 0 && page >= total, now));
        }
    }

    /// The update to send now, if its page has settled.
    pub fn due(&mut self, now: Instant) -> Option<Update> {
        match self.pending {
            Some((_, _, since)) if now.duration_since(since) >= DEBOUNCE => self.flush(),
            _ => None,
        }
    }

    /// The pending update regardless of the debounce (book switch, quit).
    pub fn flush(&mut self) -> Option<Update> {
        let (page, completed, _) = self.pending.take()?;
        self.synced = Some(page);
        Some((self.book.clone()?, page, completed))
    }

    /// The Komga book being tracked, if any.
    pub fn book(&self) -> Option<&str> {
        self.book.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(ms: u64, base: Instant) -> Instant {
        base + Duration::from_millis(ms)
    }

    #[test]
    fn opening_a_book_sends_nothing() {
        let t0 = Instant::now();
        let mut s = ProgressSync::default();
        s.open(Some("B".into()));
        s.observe(12, 100, t0);
        s.observe(12, 100, t(5000, t0));
        assert_eq!(s.due(t(10_000, t0)), None);
        assert_eq!(s.flush(), None);
    }

    #[test]
    fn a_settled_page_is_sent_once() {
        let t0 = Instant::now();
        let mut s = ProgressSync::default();
        s.open(Some("B".into()));
        s.observe(1, 10, t0);
        s.observe(2, 10, t(100, t0));
        assert_eq!(s.due(t(200, t0)), None, "not settled yet");
        // Flipping on restarts the wait.
        s.observe(3, 10, t(1000, t0));
        assert_eq!(s.due(t(2000, t0)), None);
        assert_eq!(s.due(t(2600, t0)), Some(("B".into(), 3, false)));
        assert_eq!(s.due(t(9000, t0)), None, "sent already");
    }

    #[test]
    fn the_last_page_completes_the_book() {
        let t0 = Instant::now();
        let mut s = ProgressSync::default();
        s.open(Some("B".into()));
        s.observe(9, 10, t0);
        s.observe(10, 10, t(10, t0));
        assert_eq!(s.flush(), Some(("B".into(), 10, true)));
    }

    #[test]
    fn going_back_to_what_komga_has_cancels_the_send() {
        let t0 = Instant::now();
        let mut s = ProgressSync::default();
        s.open(Some("B".into()));
        s.observe(5, 10, t0);
        s.observe(6, 10, t(10, t0));
        s.observe(5, 10, t(20, t0));
        assert_eq!(s.flush(), None);
    }

    #[test]
    fn other_volumes_are_never_tracked() {
        let t0 = Instant::now();
        let mut s = ProgressSync::default();
        s.open(None);
        s.observe(1, 10, t0);
        s.observe(2, 10, t(10, t0));
        assert_eq!(s.flush(), None);
        assert_eq!(s.book(), None);
    }
}
