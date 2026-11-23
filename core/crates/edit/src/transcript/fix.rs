//! Correct a word or phrase across a transcript, keeping word times.
//!
//! Adapted from Scarlet's `transcriptFix.ts` (MIT, github.com/Forward-Future/scarlet). The editor
//! says "it's Splicy, not Splicey": captions, search and every later pass read the stored
//! transcript, so the fix goes there once. Matching reads words as transcript search does (case
//! and punctuation aside); a possessive 's on the last word and the punctuation around the words
//! stay; a word that began with a capital keeps it. Where the fix has as many words as it
//! replaces, each keeps its own time; otherwise the new words share the stretch the old ones took,
//! by length. Words already reading the fix are left alone.

use filmcraft_project::Transcript;
use filmcraft_project::transcript::{Word, normalize_word};
use filmcraft_time::Tick;

/// One place a fix changed, by the index the first word had before.
#[derive(Clone, Debug, PartialEq)]
pub struct WordFixPlace {
    pub index: usize,
    pub start: Tick,
    pub end: Tick,
    pub before: String,
    pub after: String,
}

/// A word's text in three parts: what comes before its letters, its letters, and what comes
/// after (with a possessive 's).
fn parts(text: &str) -> (&str, &str, &str) {
    let lead_end = text.find(|c: char| c.is_alphanumeric()).unwrap_or(text.len());
    let rest = &text[lead_end..];
    let core_end = rest.rfind(|c: char| c.is_alphanumeric()).map_or(0, |i| i + rest[i..].chars().next().map_or(1, char::len_utf8));
    let mut core = &rest[..core_end];
    for s in ["'s", "’s", "'S", "’S"] {
        if core.len() > s.len() && core.ends_with(s) {
            core = &core[..core.len() - s.len()];
            break;
        }
    }
    (&text[..lead_end], core, &text[lead_end + core.len()..])
}

/// The replacement in the case the original word had at its start: "there" at the head of a
/// sentence reads "There".
fn cased(original: &str, replacement: &str) -> String {
    let (Some(a), Some(b)) = (original.chars().next(), replacement.chars().next()) else { return replacement.to_string() };
    if a.is_uppercase() && b.is_lowercase() {
        b.to_uppercase().chain(replacement[b.len_utf8()..].chars()).collect()
    } else {
        replacement.to_string()
    }
}

/// Replace `find` with `replace` everywhere it is said in `t`. Returns the fixed transcript and
/// the places it changed (empty, and `t` unchanged, when nothing matched).
pub fn fix_words(t: &Transcript, find: &str, replace: &str) -> (Transcript, Vec<WordFixPlace>) {
    let find: Vec<String> = find.split_whitespace().map(normalize_word).filter(|w| !w.is_empty()).collect();
    let replace: Vec<&str> = replace.split_whitespace().collect();
    if find.is_empty() || replace.is_empty() {
        return (t.clone(), Vec::new());
    }
    let keys: Vec<String> = t.words.iter().map(|w| normalize_word(parts(&w.text).1)).collect();
    let mut out: Vec<Word> = Vec::with_capacity(t.words.len());
    let mut places = Vec::new();
    let mut i = 0;
    while i < t.words.len() {
        if i + find.len() > t.words.len() || !find.iter().enumerate().all(|(j, k)| keys[i + j] == *k) {
            out.push(t.words[i].clone());
            i += 1;
            continue;
        }
        let span = &t.words[i..i + find.len()];
        let (first, last) = (&span[0], &span[span.len() - 1]);
        let words: Vec<Word> = if replace.len() == span.len() {
            span.iter()
                .zip(&replace)
                .map(|(w, r)| {
                    let (lead, core, trail) = parts(&w.text);
                    Word { text: format!("{lead}{}{trail}", cased(core, r)), confidence: 1.0, ..w.clone() }
                })
                .collect()
        } else {
            let (lead, core, _) = parts(&first.text);
            let (_, _, trail) = parts(&last.text);
            let total: i64 = replace.iter().map(|r| r.chars().count() as i64).sum::<i64>().max(1);
            let length = (last.end.0 - first.start.0).max(0);
            let mut at = first.start.0;
            let n = replace.len();
            replace
                .iter()
                .enumerate()
                .map(|(k, r)| {
                    let start = at;
                    at = if k == n - 1 { last.end.0 } else { at + length * r.chars().count() as i64 / total };
                    let text = format!("{}{}{}", if k == 0 { lead } else { "" }, if k == 0 { cased(core, r) } else { r.to_string() }, if k == n - 1 { trail } else { "" });
                    Word { text, start: Tick(start), end: Tick(at), speaker: first.speaker, confidence: 1.0 }
                })
                .collect()
        };
        let join = |ws: &[Word]| ws.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
        let (before, after) = (join(span), join(&words));
        if before == after {
            out.extend_from_slice(span);
        } else {
            places.push(WordFixPlace { index: i, start: first.start, end: last.end, before, after });
            out.extend(words);
        }
        i += find.len();
    }
    if places.is_empty() {
        return (t.clone(), places);
    }
    (Transcript { words: out, ..t.clone() }, places)
}
