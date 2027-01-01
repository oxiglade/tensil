// argument translates and modifies Splash's convert_value and literal rules (Apache-2.0). See THIRD_PARTY.md.
use serde_json::{json, Map, Value};

pub(crate) const OPEN: &str = "<tool_call>\n<function=";
const CLOSE: &str = "</tool_call>";
const PARAM: &str = "<parameter=";
const END_PARAM: &str = "\n</parameter>\n";

#[derive(Default)]
pub struct Output {
    pub content: String,
    pub tool_calls: Vec<Value>,
}

pub struct Parser {
    schemas: Map<String, Value>,
    request: u64,
    index: usize,
    pending: String,
    whitespace: String,
    visible: bool,
}

impl Parser {
    pub fn new(tools: &[Value]) -> Self {
        let schemas = tools
            .iter()
            .filter_map(|tool| {
                let f = tool.get("function").unwrap_or(tool);
                Some((f["name"].as_str()?.to_owned(), f["parameters"].clone()))
            })
            .collect();
        Self {
            schemas,
            request: rand::random(),
            index: 0,
            pending: String::new(),
            whitespace: String::new(),
            visible: false,
        }
    }

    pub fn push(&mut self, chunk: &str) -> Output {
        let mut out = Output::default();
        if self.schemas.is_empty() {
            out.content.push_str(chunk);
            return out;
        }
        self.pending.push_str(chunk);
        let mut rest = self.pending.as_str();
        while !rest.is_empty() {
            if let Some(body) = rest.strip_prefix(OPEN) {
                // A parameter may quote the closing tag. Only a frame boundary ends the call.
                let offset = body
                    .floor_char_boundary(body.len().saturating_sub(chunk.len() + CLOSE.len() - 1));
                let Some(end) = body[offset..]
                    .match_indices(CLOSE)
                    .map(|(i, _)| offset + i)
                    .find(|&i| {
                        let before = &body[..i];
                        before.ends_with("</function>\n")
                            || before.ends_with(END_PARAM)
                            || !before.contains(PARAM)
                    })
                else {
                    break;
                };
                if let Some(call) = self.call(&body[..end]) {
                    out.tool_calls.push(call);
                    self.index += 1;
                    self.visible = false;
                    self.whitespace.clear();
                    rest = &body[end + CLOSE.len()..];
                    continue;
                }
            }
            if OPEN.starts_with(rest) {
                break;
            }
            let next = rest
                .char_indices()
                .skip(1)
                .find(|(_, c)| *c == '<')
                .map_or(rest.len(), |(i, _)| i);
            let text = &rest[..next];
            if !self.visible && text.trim().is_empty() {
                self.whitespace.push_str(text);
            } else {
                self.visible = true;
                out.content.push_str(&self.whitespace);
                self.whitespace.clear();
                out.content.push_str(text);
            }
            rest = &rest[next..];
        }
        self.pending.drain(..self.pending.len() - rest.len());
        out
    }

    fn call(&self, body: &str) -> Option<Value> {
        let function = parse_function(body, &self.schemas)?;
        Some(json!({
            "index": self.index, "id": format!("call_{:016x}_{}", self.request, self.index),
            "type": "function", "function": function,
        }))
    }

    pub fn finish(self) -> Output {
        let mut out = Output::default();
        if let Some(body) = self.pending.strip_prefix(OPEN) {
            // Qwen can stop after closing the function without the outer trailer.
            if body.trim_end().ends_with("</function>") {
                out.tool_calls.extend(self.call(body));
            }
        } else if self.index == 0 || !self.pending.is_empty() {
            out.content = self.whitespace + &self.pending;
        }
        out
    }
}

fn parse_function(body: &str, schemas: &Map<String, Value>) -> Option<Value> {
    let (name, mut rest) = body.split_once('>')?;
    let name = name.trim();
    if name.is_empty() || name.chars().count() > 256 || name.contains(['<', '\n', '\r']) {
        return None;
    }
    let mut matches = schemas.keys().filter(|key| key.eq_ignore_ascii_case(name));
    let name = match (matches.next(), matches.next()) {
        (Some(key), None) => key,
        _ => name,
    };
    let schema = schemas.get(name).unwrap_or(&Value::Null);
    let mut args = Map::new();
    rest = rest.trim_start();
    while let Some(param) = rest.strip_prefix(PARAM) {
        let (key, value) = param.split_once('>')?;
        let key = key.trim();
        let (end, _) = value.match_indices(END_PARAM).find(|(i, _)| {
            let after = &value[i + END_PARAM.len()..];
            after.starts_with(PARAM) || after.starts_with("</function>") || after.is_empty()
        })?;
        let raw = &value[..end];
        let raw = raw.strip_prefix('\n').unwrap_or(raw);
        let spec = schema["properties"]
            .get(key)
            .unwrap_or(&schema["additionalProperties"]);
        if !key.is_empty() {
            args.entry(key)
                .or_insert_with(|| argument(raw, &spec["type"]));
        }
        rest = &value[end + END_PARAM.len()..];
    }
    if !matches!(rest.trim(), "" | "</function>") {
        return None;
    }
    Some(json!({"name": name, "arguments": Value::Object(args).to_string()}))
}

fn argument(raw: &str, types: &Value) -> Value {
    let has = |kind: &str| {
        types == kind
            || types
                .as_array()
                .is_some_and(|a| a.iter().any(|v| v == kind))
    };
    if types.is_null() || types == "string" {
        return json!(raw);
    }
    let Ok(value) = serde_json::from_str::<Value>(raw) else {
        return match raw.trim() {
            "True" if !has("string") && has("boolean") => json!(true),
            "False" if !has("string") && has("boolean") => json!(false),
            "None" if !has("string") && has("null") => Value::Null,
            _ => json!(raw),
        };
    };
    if has("string")
        && !match &value {
            Value::Number(n) => has("number") || (!n.is_f64() && has("integer")),
            Value::Bool(_) => has("boolean"),
            Value::Null => has("null"),
            Value::Array(_) => has("array"),
            Value::Object(_) => has("object"),
            Value::String(_) => false,
        }
    {
        return json!(raw);
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streamed_calls() {
        let tools = [
            json!({"function":{"name":"read", "parameters":{"properties":{
                "path":{"type":"string"}, "limit":{"type":"integer"}
            }}}}),
        ];
        let mut parser = Parser::new(&tools);
        let call = "<tool_call>\n<function=read>\n<parameter=path>\n📁 </tool_call>\n</parameter>\n<parameter=limit>\n7\n</parameter>\n</function>\n</tool_call>";
        let mut calls = Vec::new();
        for c in format!("{call}\n{call}").chars() {
            let output = parser.push(&c.to_string());
            assert!(output.content.is_empty());
            calls.extend(output.tool_calls);
        }
        assert_eq!(calls.len(), 2);
        assert_ne!(calls[0]["id"], calls[1]["id"]);
        for (i, call) in calls.iter().enumerate() {
            assert_eq!(call["index"], i);
            assert_eq!(call["function"]["name"], "read");
            let args: Value =
                serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(args, json!({"path":"📁 </tool_call>", "limit":7}));
        }
        assert!(parser
            .push("<tool_call>\n<function=read>\n<parameter=path>\nx")
            .content
            .is_empty());
        let end = parser.finish();
        assert!(end.tool_calls.is_empty() && end.content.is_empty());
    }

    #[test]
    fn literal_markup() {
        let mut parser = Parser::new(&[json!({"function":{"name":"read"}})]);
        assert_eq!(parser.push("See <tool_").content, "See ");
        assert_eq!(parser.push("call> for <").content, "<tool_call> for ");
        assert_eq!(parser.finish().content, "<");
        assert_eq!(Parser::new(&[]).push(OPEN).content, OPEN);
        let mut parser = Parser::new(&[json!({"function":{"name":"read"}})]);
        assert!(parser
            .push("<tool_call>\n<function=read>\n</function>")
            .content
            .is_empty());
        assert_eq!(parser.finish().tool_calls[0]["function"]["arguments"], "{}");
    }
}
