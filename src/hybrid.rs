use std::collections::{BTreeMap, BTreeSet};

pub const BM25_K1: f32 = 1.2;
pub const BM25_B: f32 = 0.75;

fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x3400..=0x9fff | 0x20000..=0x2ffff)
}

fn split_identifier(word: &str) -> Vec<String> {
    let chars: Vec<_> = word.chars().collect();
    let mut parts = Vec::new();
    let mut start = 0;
    for i in 1..chars.len() {
        let previous = chars[i - 1];
        let current = chars[i];
        let next = chars.get(i + 1).copied();
        let boundary = (previous.is_lowercase() && current.is_uppercase())
            || (previous.is_ascii_digit() && current.is_alphabetic())
            || (previous.is_uppercase()
                && current.is_uppercase()
                && next.is_some_and(char::is_lowercase));
        if boundary {
            parts.push(chars[start..i].iter().collect());
            start = i;
        }
    }
    if start < chars.len() {
        parts.push(chars[start..].iter().collect());
    }
    parts
}

pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    for identifier in text.split(|c: char| !c.is_alphanumeric() && c != '_') {
        if identifier.is_empty() {
            continue;
        }
        let words: Vec<_> = identifier
            .split('_')
            .filter(|word| !word.is_empty())
            .collect();
        if words.len() > 1 {
            tokens.push(identifier.to_lowercase());
        }
        for word in words {
            let parts: Vec<_> = split_identifier(word)
                .into_iter()
                .map(|part| part.to_lowercase())
                .collect();
            if !parts.is_empty() {
                tokens.push(word.to_lowercase());
                if parts.len() > 1 {
                    tokens.extend(parts);
                }
            }
        }
    }
    tokens
}

pub fn terms(query: &str) -> Vec<String> {
    let lower = query.to_lowercase();
    let mut terms: BTreeSet<String> = tokenize(query)
        .into_iter()
        .filter(|token| token.chars().count() >= 2)
        .collect();
    let chars: Vec<_> = lower.chars().collect();
    for pair in chars.windows(2) {
        if pair.iter().all(|&c| is_cjk(c)) {
            terms.insert(pair.iter().collect());
        }
    }
    for (chinese, english) in [
        ("主函数", &["main", "entrypoint"][..]),
        ("入口", &["main", "entrypoint"]),
        ("哈希", &["hash", "blake3"]),
        ("缓存", &["cache"]),
        ("重试", &["retry", "backoff"]),
        ("鉴权", &["auth", "authentication"]),
        ("权限", &["permission", "denied"]),
        ("清理", &["clean", "remove"]),
        ("配置", &["config", "configuration"]),
        ("分块", &["chunks", "chunk"]),
        ("向量", &["vector", "embedding"]),
        ("模型", &["model"]),
        ("进度", &["progress"]),
        ("键盘", &["key", "event"]),
        ("终端", &["terminal"]),
        ("退出", &["drop", "shutdown"]),
        ("恢复", &["restore", "disable_raw_mode"]),
        ("删除", &["delete", "clean", "remove"]),
        ("编码", &["encode"]),
        ("序列", &["sequence"]),
        ("彩色", &["color", "colored", "pretty"]),
        ("输出", &["print", "output"]),
    ] {
        if lower.contains(chinese) {
            terms.extend(english.iter().map(|term| (*term).to_owned()));
        }
    }
    terms.into_iter().collect()
}

pub fn frequencies(terms: &[String], text: &str) -> Vec<u32> {
    let counts: BTreeMap<_, _> =
        tokenize(text)
            .into_iter()
            .fold(BTreeMap::new(), |mut counts, token| {
                *counts.entry(token).or_insert(0u32) += 1;
                counts
            });
    terms
        .iter()
        .map(|term| counts.get(term).copied().unwrap_or(0))
        .collect()
}

#[derive(Default)]
pub struct Bm25Corpus {
    pub documents: u64,
    pub total_terms: u64,
    pub document_frequency: Vec<u64>,
}

impl Bm25Corpus {
    pub fn new(term_count: usize) -> Self {
        Self {
            document_frequency: vec![0; term_count],
            ..Self::default()
        }
    }

    pub fn observe(&mut self, frequencies: &[u32], length: usize) {
        self.documents += 1;
        self.total_terms += length as u64;
        for (df, &tf) in self.document_frequency.iter_mut().zip(frequencies) {
            if tf > 0 {
                *df += 1;
            }
        }
    }

    pub fn merge(&mut self, other: &Self) {
        self.documents += other.documents;
        self.total_terms += other.total_terms;
        if self.document_frequency.len() < other.document_frequency.len() {
            self.document_frequency
                .resize(other.document_frequency.len(), 0);
        }
        for (df, value) in self
            .document_frequency
            .iter_mut()
            .zip(&other.document_frequency)
        {
            *df += value;
        }
    }

    pub fn score(&self, frequencies: &[u32], length: usize) -> f32 {
        if self.documents == 0 {
            return 0.0;
        }
        let average_length = self.total_terms as f32 / self.documents as f32;
        let length_factor = 1.0 - BM25_B + BM25_B * length as f32 / average_length.max(1.0);
        frequencies
            .iter()
            .zip(&self.document_frequency)
            .map(|(&tf, &df)| {
                if tf == 0 {
                    return 0.0;
                }
                let idf =
                    (1.0 + (self.documents as f32 - df as f32 + 0.5) / (df as f32 + 0.5)).ln();
                idf * tf as f32 * (BM25_K1 + 1.0) / (tf as f32 + BM25_K1 * length_factor)
            })
            .sum()
    }
}

pub fn reciprocal_rank_fusion(vector_rank: Option<usize>, lexical_rank: Option<usize>) -> f32 {
    const K: f32 = 60.0;
    vector_rank.map_or(0.0, |rank| 1.0 / (K + rank as f32))
        + lexical_rank.map_or(0.0, |rank| 1.0 / (K + rank as f32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizes_snake_and_camel_case_identifiers() {
        let tokens = tokenize("retry_request HTTPServer XMLParser2");
        for expected in [
            "retry_request",
            "retry",
            "request",
            "httpserver",
            "http",
            "server",
            "xmlparser2",
            "xml",
            "parser2",
        ] {
            assert!(tokens.contains(&expected.to_owned()), "{tokens:?}");
        }
        assert_eq!(
            terms("HTTP_retry"),
            ["http", "http_retry", "retry"].map(str::to_owned)
        );
    }

    #[test]
    fn bm25_prefers_rare_terms_and_frequency() {
        let terms = terms("retry request");
        let common = frequencies(&terms, "retry common common common");
        let exact = frequencies(&terms, "retry request retry");
        let mut corpus = Bm25Corpus::new(terms.len());
        corpus.observe(&common, 4);
        corpus.observe(&exact, 3);
        corpus.observe(&frequencies(&terms, "common words only"), 3);
        assert!(corpus.score(&exact, 3) > corpus.score(&common, 4));
    }

    #[test]
    fn reciprocal_rank_fusion_surfaces_lexical_agreement() {
        let agreed = reciprocal_rank_fusion(Some(3), Some(2));
        let vector_only = reciprocal_rank_fusion(Some(1), None);
        assert!(agreed > vector_only);
    }
}
