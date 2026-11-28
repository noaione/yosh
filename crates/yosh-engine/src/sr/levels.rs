//! Automatic levels for a gray page, run on the luma before the AI model: stretch a faded
//! scan so the paper is white and the ink black. The analysis is `nimages`' autolevel
//! (noaione's vs-nimages, from nmanga's `autolevel`), the same chain as its
//! `PeakStats` -> `Levels(use_props=True, auto_gamma=True)`:
//!
//! 1. histogram of the luma **after a 3x3 median** (so halftone and scan noise don't make
//!    peaks),
//! 2. the black peak ([`find_local_peak`]): the tallest qualifying local maximum in the darkest 64
//!    shades (the white peak is never searched: the white level stays 255),
//! 3. the page is only touched when its black peak is real ink — strictly between 8 and 55,
//!    and not above the usual-ink limit (a clean 0 / 255 page, or one with no dark peak, is
//!    left as it is),
//! 4. a levels curve with an automatic gamma derived from the black level.
//!
//! This replaced MangaJaNai's `enhance_contrast`-style plain stretch (no gamma, a different
//! peak walk), so a page no longer comes out the same as in MangaJaNaiCLI.

use nimages::book_peak::{self, BookOptions, BookPage};
use nimages::histogram::Histogram;
use nimages::levels::{automatic_gamma, levels_lut};
use nimages::median;
use nimages::peaks::{PeakOptions, PeakResult, find_local_peak};
use serde::{Deserialize, Serialize};

/// Every knob of the autolevel — `PeakStats` + `Levels` of nimages, same names and defaults.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LevelsOptions {
    /// How far from each end (in 8-bit shades) the black / white peak is searched.
    pub upper_limit: u8,
    /// A peak must cover at least this share of the page, in percent (0 = no minimum).
    pub peak_percentage: f32,
    /// A peak must stand out by at least this share of the page, in percent (0 = no minimum).
    pub peak_prominence: f32,
    /// Count a 3x3 median of the luma instead of the luma itself, so noise and halftone make no peaks.
    pub median_filter: bool,
    /// The black peak must lie strictly between `lower_limit` and `upper_bound` (8-bit shades)
    /// for the page to be levelled; a clean page (black at 0) or a mid-gray one is left alone.
    pub lower_limit: u8,
    pub upper_bound: u8,
    /// Added to the black level before the limits and the curve (8-bit shades).
    pub peak_offset: i16,
    /// How far above the book's black peak a page's may sit before it counts as "too high".
    pub tolerance: u8,
    /// Derive the gamma from the black level; off uses `gamma`.
    pub auto_gamma: bool,
    pub gamma: f32,
    /// A page with no usable black peak borrows the book's (the strict majority of its pages');
    /// needs a scan of the whole volume when it opens.
    pub book_fallback: bool,
    /// The book's black peak, once the scan found one (set by the shell, never saved).
    #[serde(skip)]
    pub book_black: Option<u16>,
}

impl Default for LevelsOptions {
    fn default() -> Self {
        Self {
            upper_limit: 64,
            peak_percentage: 0.25,
            peak_prominence: 0.1,
            median_filter: true,
            lower_limit: 8,
            upper_bound: 55,
            peak_offset: 0,
            tolerance: 6,
            auto_gamma: true,
            gamma: 1.0,
            book_fallback: false,
            book_black: None,
        }
    }
}

impl LevelsOptions {
    fn peaks(&self) -> PeakOptions {
        let pct = |v: f32| (v > 0.0).then_some(f64::from(v));
        PeakOptions {
            upper_limit: self.upper_limit,
            peak_percentage: pct(self.peak_percentage),
            peak_prominence: pct(self.peak_prominence),
            // The white peak is never searched: the white level stays 255 (paper that is off-white
            // is left to the model / the display), so only the black end is levelled.
            skip_white: true,
        }
    }

    fn book(&self) -> BookOptions {
        BookOptions {
            lower: i64::from(self.lower_limit),
            upper: i64::from(self.upper_bound),
            offset: i64::from(self.peak_offset),
            tolerance: i64::from(self.tolerance),
        }
    }
}

/// The levels curve applied to a page.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Levels {
    pub black: u8,
    pub white: u8,
    pub gamma: f64,
}

/// A page's peaks and whether it has dark ink (what the book consensus is made of): the
/// analysis of `pixels` (`channels` interleaved samples per pixel, the luma first; `width`
/// pixels per row).
pub fn measure(pixels: &[u8], channels: usize, width: usize, options: &LevelsOptions) -> Option<BookPage> {
    let n = channels.max(1);
    let width = width.max(1);
    let height = pixels.len() / n / width;
    if height == 0 {
        return None;
    }
    let histogram = if options.median_filter {
        median::histogram(width, height, 255, |x, y| u16::from(pixels[(y * width + x) * n]))?
    } else {
        let mut counts = [0u64; 256];
        for row in 0..height {
            for x in 0..width {
                counts[usize::from(pixels[(row * width + x) * n])] += 1;
            }
        }
        Histogram::from_counts(counts, (width * height) as u64)
    };
    let peaks = find_local_peak(&histogram, &options.peaks());
    let darkest = histogram.counts().iter().position(|&c| c != 0).unwrap_or(255);
    Some(BookPage { peaks, has_dark: darkest as i64 <= i64::from(options.upper_bound) })
}

/// The book's black peak: a strict majority of the pages' usable ones.
pub fn consensus(pages: &[BookPage], options: &LevelsOptions) -> Option<u16> {
    book_peak::consensus(pages, options.book())
}

/// The levels `pixels` should get, or `None` when the page should be left alone.
pub fn analyze(pixels: &[u8], channels: usize, width: usize, options: &LevelsOptions) -> Option<Levels> {
    let page = measure(pixels, channels, width, options)?;
    let consensus = if options.book_fallback { options.book_black } else { None };
    let resolved = options.book().resolve(page, consensus);
    if !resolved.eligible {
        return None;
    }
    let PeakResult { black, white, .. } = resolved.peaks;
    let black = (i64::from(black) + i64::from(options.peak_offset)).clamp(0, 254) as u8;
    let white = u8::try_from(white).ok()?;
    if white <= black {
        return None;
    }
    let gamma = if options.auto_gamma {
        // A black level whose automatic gamma isn't defined keeps the straight line.
        automatic_gamma(black).unwrap_or(1.0)
    } else {
        f64::from(options.gamma)
    };
    Some(Levels { black, white, gamma })
}

/// Auto-adjust the levels of the luma in `pixels` in place. `channels` is 1 (luma) or 2 (luma
/// and straight alpha, which is left as it is); `width` is pixels per row. Returns the levels
/// used, or `None` when the page was left alone.
pub fn auto_adjust(pixels: &mut [u8], channels: usize, width: usize, options: &LevelsOptions) -> Option<Levels> {
    let levels = analyze(pixels, channels, width, options)?;
    let lut = levels_lut(f64::from(levels.black), f64::from(levels.white), levels.gamma).ok()?;
    for v in pixels.iter_mut().step_by(channels.max(1)) {
        *v = lut[*v as usize];
    }
    Some(levels)
}

#[cfg(test)]
mod tests {
    use super::*;

    const O: LevelsOptions = LevelsOptions {
        upper_limit: 64,
        peak_percentage: 0.25,
        peak_prominence: 0.1,
        median_filter: true,
        lower_limit: 8,
        upper_bound: 55,
        peak_offset: 0,
        tolerance: 6,
        auto_gamma: true,
        gamma: 1.0,
        book_fallback: false,
        book_black: None,
    };

    /// `w`x`h` page built from rows: `(value, rows)` bands from the top.
    fn bands(w: usize, rows: &[(u8, usize)]) -> Vec<u8> {
        rows.iter().flat_map(|&(v, n)| std::iter::repeat_n(v, w * n)).collect()
    }

    #[test]
    fn a_faded_scan_is_stretched_to_black_ink_and_white_paper() {
        // 5% ink at 30, yellowed paper at 235 (bands survive the 3x3 median).
        let mut page = bands(100, &[(30, 6), (235, 94)]);
        let l = auto_adjust(&mut page, 1, 100, &O).expect("a faded scan is levelled");
        assert_eq!((l.black, l.white), (30, 255));
        assert!(l.gamma > 0.0 && l.gamma != 1.0, "automatic gamma is applied: {l:?}");
        // Ink goes to black; the paper (white level fixed at 255) is lifted a little, not to 255.
        assert_eq!(page[0], 0);
        assert!(page[100 * 99] > 235, "{}", page[100 * 99]);
    }

    #[test]
    fn clean_and_unqualified_pages_are_left_alone() {
        // Already black on white: the black peak is 0, not faded ink.
        let clean = bands(100, &[(0, 6), (255, 94)]);
        let mut p = clean.clone();
        assert_eq!(auto_adjust(&mut p, 1, 100, &O), None);
        assert_eq!(p, clean);
        // Dark gray ink (100) is outside the 0..=64 black window: no black peak.
        let mut mid = bands(100, &[(100, 6), (235, 94)]);
        let before = mid.clone();
        assert_eq!(auto_adjust(&mut mid, 1, 100, &O), None);
        assert_eq!(mid, before);
        // A flat page has no peaks to find.
        let mut flat = vec![100u8; 100 * 100];
        assert_eq!(auto_adjust(&mut flat, 1, 100, &O), None);
    }

    #[test]
    fn noise_is_not_mistaken_for_ink() {
        // Isolated dark specks on paper vanish in the median, so there's no ink peak.
        let mut page = vec![235u8; 100 * 100];
        for i in (0..page.len()).step_by(97) {
            page[i] = 30;
        }
        assert_eq!(analyze(&page, 1, 100, &O), None);
    }

    #[test]
    fn the_alpha_is_left_alone() {
        let luma = bands(100, &[(30, 6), (235, 94)]);
        let mut la: Vec<u8> = luma.iter().flat_map(|&y| [y, 77]).collect();
        let l = auto_adjust(&mut la, 2, 100, &O).expect("levelled");
        assert_eq!((l.black, l.white), (30, 255));
        assert!(la.as_chunks::<2>().0.iter().all(|p| p[1] == 77));
        assert_eq!(la[0], 0);
        assert!(la[2 * 100 * 99] > 235);
    }

    #[test]
    fn degenerate_input_is_total() {
        assert_eq!(analyze(&[], 1, 10, &O), None);
        assert_eq!(analyze(&[1, 2, 3], 1, 10, &O), None);
        // A zero width is treated as one column rather than dividing by zero.
        let _ = analyze(&[30; 10], 1, 0, &O);
    }

    #[test]
    fn every_option_changes_the_outcome() {
        let page = bands(100, &[(30, 6), (235, 94)]);
        let run = |o: LevelsOptions| analyze(&page, 1, 100, &o);
        assert_eq!(run(O).map(|l| (l.black, l.white)), Some((30, 255)));
        // Manual gamma and the offset.
        assert_eq!(run(LevelsOptions { auto_gamma: false, gamma: 1.5, ..O }).map(|l| l.gamma), Some(1.5));
        assert_eq!(run(LevelsOptions { peak_offset: 5, ..O }).map(|l| l.black), Some(35));
        // The white level is always 255; an ink window that excludes 30 leaves the page alone.
        assert_eq!(run(O).map(|l| l.white), Some(255));
        assert_eq!(run(LevelsOptions { upper_bound: 25, ..O }), None);
        assert_eq!(run(LevelsOptions { lower_limit: 40, ..O }), None);
        // A peak must cover enough of the page: the 6% band fails a 10% minimum.
        assert_eq!(run(LevelsOptions { peak_percentage: 10.0, ..O }).map(|l| l.black), None);
        // No median filter still finds band ink; a search window that stops short of 30 doesn't.
        assert!(run(LevelsOptions { median_filter: false, ..O }).is_some());
        assert_eq!(run(LevelsOptions { upper_limit: 20, ..O }), None);
    }

    #[test]
    fn the_book_peak_rescues_a_page_with_no_usable_ink_peak() {
        // A page with a few dark pixels (so it has dark ink) but no ink peak of its own.
        let mut page = bands(100, &[(235, 100)]);
        page[..100 * 2].fill(40); // 2% at 40: below the 0.25%... then median-filtered edge
        let weak = LevelsOptions { peak_percentage: 5.0, ..O };
        assert_eq!(analyze(&page, 1, 100, &weak), None, "no consensus, no peak");
        let with_book = LevelsOptions { book_fallback: true, book_black: Some(30), ..weak };
        assert_eq!(analyze(&page, 1, 100, &with_book).map(|l| l.black), Some(30));
        // The consensus is a strict majority of usable pages.
        let good = measure(&bands(100, &[(30, 6), (235, 94)]), 1, 100, &O).unwrap();
        assert_eq!(consensus(&[good, good, good], &O), Some(30));
        assert_eq!(consensus(&[], &O), None);
    }
}
