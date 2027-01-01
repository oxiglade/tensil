use serde_json::Value;

struct Pattern {
    text: String,
    fallback: Vec<usize>,
    matched: usize,
}

impl Pattern {
    fn new(text: String) -> Self {
        let mut pattern = Self {
            fallback: vec![0; text.len()],
            text,
            matched: 0,
        };
        for i in 1..pattern.text.len() {
            pattern.fallback[i] =
                pattern.advance(pattern.fallback[i - 1], pattern.text.as_bytes()[i]);
        }
        pattern
    }

    // KMP fallback keeps overlapping prefixes without rescanning earlier fragments.
    fn advance(&self, mut n: usize, byte: u8) -> usize {
        while n > 0 && self.text.as_bytes()[n] != byte {
            n = self.fallback[n - 1];
        }
        n + usize::from(self.text.as_bytes()[n] == byte)
    }
}

pub struct Stops {
    patterns: Vec<Pattern>,
    stopped: bool,
}

impl Stops {
    pub fn new(stop: Option<Value>) -> Result<Self, &'static str> {
        const INVALID: &str = "stop must be a nonempty string or an array of 1–4 nonempty strings";
        let values = match stop {
            None | Some(Value::Null) => Vec::new(),
            Some(value @ Value::String(_)) => vec![value],
            Some(Value::Array(values)) if (1..=4).contains(&values.len()) => values,
            _ => return Err(INVALID),
        };
        let mut patterns = Vec::new();
        for value in values {
            match value {
                Value::String(text) if !text.is_empty() => patterns.push(Pattern::new(text)),
                _ => return Err(INVALID),
            }
        }
        Ok(Self {
            patterns,
            stopped: false,
        })
    }

    pub fn push(&mut self, text: &str) -> (String, bool) {
        if self.stopped {
            return (String::new(), true);
        }
        let Some(previous) = (0..self.patterns.len()).max_by_key(|&i| self.patterns[i].matched)
        else {
            return (text.to_owned(), false);
        };
        // The entire withheld suffix is already stored in the longest matching pattern.
        let held = self.patterns[previous].matched;
        let mut first = None;
        let mut pending = 0;
        for pattern in &mut self.patterns {
            for (i, byte) in text.bytes().enumerate() {
                pattern.matched = pattern.advance(pattern.matched, byte);
                if pattern.matched == pattern.text.len() {
                    let start = held + i + 1 - pattern.matched;
                    first = Some(first.unwrap_or(start).min(start));
                    break;
                }
            }
            pending = pending.max(pattern.matched);
        }
        let safe = first.unwrap_or(held + text.len() - pending);
        let mut output = self.patterns[previous].text[..held.min(safe)].to_owned();
        output.push_str(&text[..safe.saturating_sub(held)]);
        self.stopped = first.is_some();
        (output, self.stopped)
    }

    pub fn finish(self) -> String {
        if self.stopped {
            return String::new();
        }
        self.patterns
            .iter()
            .max_by_key(|p| p.matched)
            .map(|p| p.text[..p.matched].to_owned())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn validates_stop_values() {
        for value in [
            json!(false),
            json!(""),
            json!([]),
            json!(["a", null]),
            json!([""]),
            json!(["a", "b", "c", "d", "e"]),
        ] {
            assert!(Stops::new(Some(value)).is_err());
        }
        for value in [None, Some(Value::Null)] {
            assert_eq!(Stops::new(value).unwrap().push("ok"), ("ok".into(), false));
        }
    }

    #[test]
    fn releases_failed_prefix_and_flushes_partial_utf8_stop() {
        let mut stops = Stops::new(Some(json!("猫猫犬"))).unwrap();
        assert_eq!(stops.push("x猫猫"), ("x".into(), false));
        assert_eq!(stops.push("猫"), ("猫".into(), false));
        assert_eq!(stops.finish(), "猫猫");
    }

    #[test]
    fn earliest_start_wins_even_if_another_stop_ends_first() {
        let mut stops = Stops::new(Some(json!(["end", "b", "abc", "!"]))).unwrap();
        assert_eq!(stops.push("ok a"), ("ok ".into(), false));
        assert_eq!(stops.push("bc!end"), (String::new(), true));
        assert_eq!(stops.push("hidden"), (String::new(), true));
        assert_eq!(stops.finish(), "");
    }
}
