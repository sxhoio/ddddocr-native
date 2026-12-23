use std::collections::{HashMap, HashSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{AppError, AppResult};

const CHARSET_OLD_JSON: &str = include_str!("../../assets/charset_old.json");
const CHARSET_BETA_JSON: &str = include_str!("../../assets/charset_beta.json");

const DIGITS: &str = "0123456789";
const LOWER: &str = "abcdefghijklmnopqrstuvwxyz";
const UPPER: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";

/// Built-in and custom charset range specification.
/// Accepts:
/// - integer presets 0..=7 (matching canonical ddddocr README / v1.5)
/// - string of allowed characters (e.g. `"0123456789+-x/="`)
/// - array of allowed tokens (e.g. `["0", "1", "a"]`)
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum CharsetRangeSpec {
    Preset(u8),
    Chars(String),
    List(Vec<String>),
}

impl CharsetRangeSpec {
    /// Parse a range coming from multipart/query form text.
    /// Single digit `"0"`..=`"7"` is treated as the corresponding preset ONLY when
    /// passed as JSON integer or explicitly via `parse_form_value`; for plain text,
    /// JSON arrays/numbers are parsed first and anything else is treated as literal chars.
    pub fn from_form_str(raw: &str) -> AppResult<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(AppError::BadRequest("charset_range cannot be empty".into()));
        }
        if trimmed.starts_with('[') {
            let list: Vec<String> = serde_json::from_str(trimmed)
                .map_err(|e| AppError::BadRequest(format!("invalid charset_range JSON array: {e}")))?;
            if list.is_empty() {
                return Err(AppError::BadRequest("charset_range array cannot be empty".into()));
            }
            return Ok(Self::List(list));
        }
        if trimmed.len() == 1 {
            if let Ok(preset) = trimmed.parse::<u8>() {
                if preset <= 7 {
                    return Ok(Self::Preset(preset));
                }
            }
        }
        Ok(Self::Chars(trimmed.to_string()))
    }
}

/// Custom model charset JSON file format exported by `dddd_trainer`.
#[derive(Debug, Clone, Deserialize)]
pub struct CustomCharsetFile {
    pub charset: Vec<String>,
    pub word: bool,
    pub image: [i32; 2],
    pub channel: u32,
}

impl CustomCharsetFile {
    pub fn load(path: &Path) -> AppResult<Self> {
        if !path.exists() {
            return Err(AppError::Model(format!(
                "custom charset file not found: {}",
                path.display()
            )));
        }
        let raw = std::fs::read_to_string(path).map_err(|e| {
            AppError::Model(format!(
                "failed to read custom charset file {}: {e}",
                path.display()
            ))
        })?;
        let parsed: Self = serde_json::from_str(&raw).map_err(|e| {
            AppError::Model(format!(
                "invalid custom charset JSON {}: {e}",
                path.display()
            ))
        })?;
        if parsed.charset.is_empty() {
            return Err(AppError::Model("custom charset cannot be empty".into()));
        }
        if parsed.channel != 1 && parsed.channel != 3 {
            return Err(AppError::Model(format!(
                "custom charset channel must be 1 or 3, got {}",
                parsed.channel
            )));
        }
        if parsed.image[1] <= 0 || (parsed.image[0] != -1 && parsed.image[0] <= 0) {
            return Err(AppError::Model(format!(
                "invalid custom charset image dimensions: {:?}",
                parsed.image
            )));
        }
        Ok(parsed)
    }
}

#[derive(Debug, Clone)]
pub struct ResolvedCharsetRange {
    /// Indices into the full model charset. Index 0 (CTC blank `""`) is always included first.
    pub valid_indices: Vec<usize>,
    /// Tokens corresponding 1:1 with `valid_indices`.
    pub tokens: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Charset {
    tokens: Vec<String>,
    index_map: HashMap<String, usize>,
}

impl Charset {
    pub fn from_tokens(tokens: Vec<String>) -> Self {
        let mut index_map = HashMap::with_capacity(tokens.len());
        for (idx, tok) in tokens.iter().enumerate() {
            index_map.entry(tok.clone()).or_insert(idx);
        }
        Self { tokens, index_map }
    }

    pub fn old_default() -> AppResult<Self> {
        let tokens: Vec<String> = serde_json::from_str(CHARSET_OLD_JSON)
            .map_err(|e| AppError::Internal(format!("failed to parse embedded old charset: {e}")))?;
        Ok(Self::from_tokens(tokens))
    }

    pub fn beta_default() -> AppResult<Self> {
        let tokens: Vec<String> = serde_json::from_str(CHARSET_BETA_JSON)
            .map_err(|e| AppError::Internal(format!("failed to parse embedded beta charset: {e}")))?;
        Ok(Self::from_tokens(tokens))
    }

    pub fn tokens(&self) -> &[String] {
        &self.tokens
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn get(&self, idx: usize) -> Option<&str> {
        self.tokens.get(idx).map(String::as_str)
    }

    pub fn resolve_range(&self, spec: &CharsetRangeSpec) -> AppResult<ResolvedCharsetRange> {
        let candidate_tokens: Vec<String> = match spec {
            CharsetRangeSpec::Preset(code) => match code {
                0 => DIGITS.chars().map(|c| c.to_string()).collect(),
                1 => LOWER.chars().map(|c| c.to_string()).collect(),
                2 => UPPER.chars().map(|c| c.to_string()).collect(),
                3 => LOWER.chars().chain(UPPER.chars()).map(|c| c.to_string()).collect(),
                4 => LOWER.chars().chain(DIGITS.chars()).map(|c| c.to_string()).collect(),
                5 => UPPER.chars().chain(DIGITS.chars()).map(|c| c.to_string()).collect(),
                6 => LOWER
                    .chars()
                    .chain(UPPER.chars())
                    .chain(DIGITS.chars())
                    .map(|c| c.to_string())
                    .collect(),
                7 => {
                    let excluded: HashSet<char> =
                        LOWER.chars().chain(UPPER.chars()).chain(DIGITS.chars()).collect();
                    self.tokens
                        .iter()
                        .filter(|tok| {
                            if tok.is_empty() {
                                return false;
                            }
                            let mut chars = tok.chars();
                            match (chars.next(), chars.next()) {
                                (Some(c), None) => !excluded.contains(&c),
                                _ => true,
                            }
                        })
                        .cloned()
                        .collect()
                }
                other => {
                    return Err(AppError::BadRequest(format!(
                        "unsupported charset_range preset {other}; expected 0..=7"
                    )));
                }
            },
            CharsetRangeSpec::Chars(s) => {
                if s.is_empty() {
                    return Err(AppError::BadRequest("charset_range string cannot be empty".into()));
                }
                s.chars().map(|c| c.to_string()).collect()
            }
            CharsetRangeSpec::List(list) => {
                if list.is_empty() {
                    return Err(AppError::BadRequest("charset_range list cannot be empty".into()));
                }
                list.clone()
            }
        };

        let mut seen = HashSet::with_capacity(candidate_tokens.len() + 1);
        let mut valid_indices = Vec::with_capacity(candidate_tokens.len() + 1);
        let mut tokens = Vec::with_capacity(candidate_tokens.len() + 1);

        // Always keep index 0 (CTC blank "") first so CTC blank competes against allowed tokens.
        if !self.tokens.is_empty() {
            seen.insert(0usize);
            valid_indices.push(0usize);
            tokens.push(self.tokens[0].clone());
        }

        for tok in candidate_tokens {
            if tok.is_empty() {
                continue;
            }
            if let Some(&idx) = self.index_map.get(&tok) {
                if seen.insert(idx) {
                    valid_indices.push(idx);
                    tokens.push(self.tokens[idx].clone());
                }
            }
        }

        if valid_indices.len() <= 1 {
            return Err(AppError::BadRequest(
                "none of the specified charset_range characters exist in the model charset".into(),
            ));
        }

        Ok(ResolvedCharsetRange {
            valid_indices,
            tokens,
        })
    }
}

pub fn preset_descriptions() -> Vec<(&'static str, u8, &'static str)> {
    vec![
        ("digits", 0, "0-9"),
        ("lowercase", 1, "a-z"),
        ("uppercase", 2, "A-Z"),
        ("alpha", 3, "a-z + A-Z"),
        ("lower_digits", 4, "a-z + 0-9"),
        ("upper_digits", 5, "A-Z + 0-9"),
        ("alphanumeric", 6, "a-z + A-Z + 0-9"),
        ("non_alphanumeric", 7, "default charset excluding a-z, A-Z, 0-9"),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_charsets_load() {
        let old = Charset::old_default().unwrap();
        let beta = Charset::beta_default().unwrap();
        assert_eq!(old.len(), 8210);
        assert_eq!(beta.len(), 8210);
        assert_eq!(old.get(0), Some(""));
        assert_eq!(beta.get(0), Some(""));
    }

    #[test]
    fn digits_preset_includes_blank_and_digits() {
        let old = Charset::old_default().unwrap();
        let resolved = old.resolve_range(&CharsetRangeSpec::Preset(0)).unwrap();
        assert_eq!(resolved.valid_indices[0], 0);
        assert_eq!(resolved.tokens[0], "");
        assert_eq!(resolved.tokens.len(), 11);
        for d in '0'..='9' {
            assert!(resolved.tokens.contains(&d.to_string()));
        }
    }

    #[test]
    fn invalid_preset_rejected() {
        let old = Charset::old_default().unwrap();
        assert!(old.resolve_range(&CharsetRangeSpec::Preset(9)).is_err());
    }
}
