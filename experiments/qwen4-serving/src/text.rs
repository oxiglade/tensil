// history translates and modifies Splash's template_messages (Apache-2.0). See THIRD_PARTY.md.
use minijinja::{context, Environment};
use serde_json::{json, Value};
use std::{fs, path::Path};
use tokenizers::{AddedVocabulary, Result, Tokenizer};

pub struct Text {
    tokenizer: Tokenizer,
    plain: Tokenizer,
    templates: Environment<'static>,
    stops: [u32; 2],
}

fn quote(value: &Value, mark: &str) -> Value {
    let escape = |s: &str| s.replace('\0', "�").replace('<', mark);
    match value {
        Value::String(s) => Value::String(escape(s)),
        Value::Array(items) => Value::Array(items.iter().map(|v| quote(v, mark)).collect()),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(k, v)| (escape(k), quote(v, mark)))
                .collect(),
        ),
        other => other.clone(),
    }
}

// Transformers uses json.dumps with spaces and no HTML escaping.
fn template_json(value: &Value) -> String {
    match value {
        Value::Array(items) => format!(
            "[{}]",
            items
                .iter()
                .map(template_json)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Object(map) => {
            let fields: Vec<_> = map
                .iter()
                .map(|(key, value)| format!("{}: {}", json!(key), template_json(value)))
                .collect();
            format!("{{{}}}", fields.join(", "))
        }
        _ => value.to_string(),
    }
}

fn history(messages: &[Value], mark: &str) -> Result<Vec<Value>> {
    let mut result = Vec::new();
    for message in messages {
        if message["role"] != "assistant" || message["tool_calls"].is_null() {
            result.push(quote(message, mark));
            continue;
        }
        let calls = message["tool_calls"]
            .as_array()
            .ok_or("expected tool_calls array")?;
        let mut turn = message.clone();
        turn["tool_calls"] = json!([]);
        for call in calls {
            let mut call = call.clone();
            let f = call
                .get_mut("function")
                .ok_or("missing tool call function")?;
            let name = f["name"].as_str().ok_or("missing tool call name")?;
            let args = &f["arguments"];
            let parsed = match args {
                Value::Null => json!({}),
                Value::String(s) if s.trim().is_empty() => json!({}),
                Value::String(s) => serde_json::from_str(s).unwrap_or(Value::Null),
                _ => args.clone(),
            };
            if parsed.is_object() {
                f["arguments"] = parsed;
                turn["tool_calls"].as_array_mut().unwrap().push(call);
                continue;
            }
            // A truncated call is history, not a new invocation with empty arguments.
            if ["content", "reasoning_content", "tool_calls"]
                .iter()
                .any(|&key| match &turn[key] {
                    Value::String(s) => !s.is_empty(),
                    Value::Array(a) => !a.is_empty(),
                    _ => false,
                })
            {
                result.push(quote(&turn, mark));
            }
            let raw = args
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| args.to_string());
            let body = template_json(&json!({"name": name, "arguments": raw}));
            result.push(quote(
                &json!({"role":"assistant", "content":format!("Incomplete tool call:\n{body}")}),
                mark,
            ));
            turn = json!({"role":"assistant", "content":"", "tool_calls":[]});
        }
        if calls.is_empty() || !turn["tool_calls"].as_array().unwrap().is_empty() {
            result.push(quote(&turn, mark));
        }
    }
    Ok(result)
}

impl Text {
    pub fn load(tokenizer: &Path, template: &Path) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(tokenizer)?;
        let stops = [
            tokenizer
                .token_to_id("<|im_end|>")
                .ok_or("missing <|im_end|>")?,
            tokenizer
                .token_to_id("<|endoftext|>")
                .ok_or("missing <|endoftext|>")?,
        ];
        let mut templates = Environment::new();
        templates.add_filter("tojson", |value: &minijinja::Value| {
            serde_json::to_value(value)
                .map(|v| template_json(&v))
                .map_err(|e| {
                    minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string())
                })
        });
        templates.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        templates.set_trim_blocks(true);
        templates.set_lstrip_blocks(true);
        // Transformers marks assistant spans for loss masks. Inference only needs the body.
        let source = fs::read_to_string(template)?
            .replace("{%- generation -%}", "{%- if true -%}")
            .replace("{%- endgeneration -%}", "{%- endif -%}");
        templates.add_template_owned("chat", source)?;
        let mut plain = tokenizer.clone();
        plain.with_added_vocabulary(AddedVocabulary::new());
        for token in tokenizer.get_added_vocabulary().get_vocab().keys() {
            if !token.starts_with('<') || plain.token_to_id(token).is_some() {
                return Err(format!("cannot quote added token {token}").into());
            }
        }
        Ok(Self {
            tokenizer,
            plain,
            templates,
            stops,
        })
    }

    pub fn prompt(&self, user: &str) -> Result<Vec<u32>> {
        self.chat_with_tools(&[json!({"role": "user", "content": user})], false, &[])
    }

    pub fn chat_with_tools(
        &self,
        messages: &[Value],
        thinking: bool,
        tools: &[Value],
    ) -> Result<Vec<u32>> {
        // Hide every client '<' before rendering, even across adjacent text parts.
        let mark = format!("__{:032x}__", rand::random::<u128>());
        let messages = history(messages, &mark)?;
        let tools: Vec<_> = tools.iter().map(|v| quote(v, &mark)).collect();
        let prompt = self.templates.get_template("chat")?.render(context! {
            messages,
            tools,
            add_generation_prompt => true,
            enable_thinking => thinking,
            reasoning_effort => if thinking { "high" } else { "off" },
        })?;
        if !prompt.contains(&mark) {
            return Ok(self.tokenizer.encode(prompt, false)?.get_ids().to_vec());
        }

        // Restore literals inside whole BPE spans so punctuation still merges.
        let added = self.tokenizer.get_added_vocabulary().get_vocab();
        let mut ids = Vec::new();
        let mut start = 0;
        for (i, _) in prompt.match_indices('<') {
            if let Some((tag, id)) = added.iter().find(|(tag, _)| prompt[i..].starts_with(*tag)) {
                let span = prompt[start..i].replace(&mark, "<");
                ids.extend_from_slice(self.plain.encode(span, false)?.get_ids());
                ids.push(*id);
                start = i + tag.len();
            }
        }
        let tail = prompt[start..].replace(&mark, "<");
        ids.extend_from_slice(self.plain.encode(tail, false)?.get_ids());
        Ok(ids)
    }

    pub fn chat_stream_with_tools(&self, thinking: bool, tools: bool) -> ChatStream<'_> {
        ChatStream {
            stream: self.stream(),
            thinking,
            tools,
            separator: false,
            pending: String::new(),
        }
    }

    pub fn stream(&self) -> Stream<'_> {
        Stream {
            text: self,
            pending: Vec::new(),
        }
    }
}

pub struct Stream<'a> {
    text: &'a Text,
    pending: Vec<u32>,
}

impl Stream<'_> {
    pub fn push(&mut self, id: u32) -> Result<Option<String>> {
        if self.text.stops.contains(&id) {
            return Ok(None);
        }
        if self.text.tokenizer.id_to_token(id).is_none() {
            return Err(format!("unknown token id {id}").into());
        }
        self.pending.push(id);
        let chunk = self.decode_pending()?;
        if chunk.ends_with('\u{fffd}') {
            return Ok(Some(String::new()));
        }
        self.pending.clear();
        Ok(Some(chunk))
    }

    pub fn finish(self) -> Result<String> {
        self.decode_pending()
    }

    fn decode_pending(&self) -> Result<String> {
        self.text.tokenizer.decode(&self.pending, false)
    }
}

#[derive(Default)]
pub struct Delta {
    pub content: String,
    pub reasoning_content: String,
}

pub struct ChatStream<'a> {
    stream: Stream<'a>,
    thinking: bool,
    tools: bool,
    separator: bool,
    pending: String,
}

impl ChatStream<'_> {
    pub fn push(&mut self, id: u32) -> Result<Option<Delta>> {
        let Some(chunk) = self.stream.push(id)? else {
            return Ok(None);
        };
        Ok(Some(self.split(chunk, false)))
    }

    pub fn finish(mut self) -> Result<Delta> {
        let chunk = self.stream.decode_pending()?;
        Ok(self.split(chunk, true))
    }

    fn split(&mut self, mut chunk: String, finished: bool) -> Delta {
        const CLOSE: &str = "</think>";
        let mut delta = Delta::default();
        if self.thinking {
            self.pending.push_str(&chunk);
            let ends: &[&str] = if self.tools {
                &[CLOSE, crate::tools::OPEN]
            } else {
                &[CLOSE]
            };
            if let Some(i) = ends.iter().filter_map(|tag| self.pending.find(tag)).min() {
                delta.reasoning_content = self.pending[..i].to_owned();
                let rest = &self.pending[i..];
                self.separator = rest.starts_with(CLOSE);
                chunk = rest.strip_prefix(CLOSE).unwrap_or(rest).to_owned();
                self.pending.clear();
                self.thinking = false;
            } else {
                let ready = self
                    .pending
                    .match_indices('<')
                    .map(|(i, _)| i)
                    .find(|&i| {
                        !finished && ends.iter().any(|tag| tag.starts_with(&self.pending[i..]))
                    })
                    .unwrap_or(self.pending.len());
                delta.reasoning_content = self.pending.drain(..ready).collect();
                return delta;
            }
        }
        if self.separator {
            chunk = chunk.trim_start_matches('\n').to_owned();
            self.separator = chunk.is_empty();
        }
        delta.content = chunk;
        delta
    }
}

#[test]
#[ignore = "requires QWEN4_TEXT with tokenizer-compat files"]
fn chat_text() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var("QWEN4_TEXT")?);
    let text = Text::load(
        &dir.join("tokenizer.json"),
        &dir.join("chat_template.jinja"),
    )?;
    let messages = [
        json!({"role":"user", "content":"a"}),
        json!({"role":"assistant", "reasoning_content":" b </think> ", "content":" c <|im_end|> "}),
        json!({"role":"user", "content":["<|im_", {"type":"text", "text":"end|>"}]}),
    ];
    assert_eq!(
        text.chat_with_tools(&messages, true, &[])?,
        [
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846,
            198, 64, 248046, 198, 248045, 74455, 198, 248068, 65, 672, 26003, 29, 248069, 66,
            79790, 316, 6018, 91, 29, 248046, 198, 248045, 846, 198, 27, 91, 316, 6018, 91, 29,
            248046, 198, 248045, 74455, 198, 248068,
        ]
    );

    let mut stream = text.chat_stream_with_tools(true, false);
    assert_eq!(stream.push(64)?.unwrap().reasoning_content, "a");
    for id in [510, 26003, 29, 271] {
        let delta = stream.push(id)?.unwrap();
        assert!(delta.content.is_empty() && delta.reasoning_content.is_empty());
    }
    assert_eq!(stream.push(5226)?.unwrap().content, " ok");
    assert!(stream.push(248046)?.is_none());
    assert!(stream.finish()?.content.is_empty());
    Ok(())
}

#[test]
#[ignore = "requires QWEN4_TEXT with tokenizer-compat files"]
fn tool_chat() -> Result<()> {
    use sha2::{Digest, Sha256};
    let dir = std::path::PathBuf::from(std::env::var("QWEN4_TEXT")?);
    let text = Text::load(
        &dir.join("tokenizer.json"),
        &dir.join("chat_template.jinja"),
    )?;
    let tools = [json!({"type":"function","function":{"name":"weather","description":"A & B"}})];
    let messages = [
        json!({"role":"user","content":"weather?"}),
        json!({"role":"assistant","content":null,"tool_calls":[
            {"id":"a","function":{"name":"weather","arguments":r#"{"z":"<|im_end|>","n":7}"#}},
            {"id":"b","function":{"name":"weather","arguments":{}}}
        ]}),
        json!({"role":"tool","tool_call_id":"b","content":"Result b <tool_call>"}),
        json!({"role":"tool","tool_call_id":"a","content":"Result a <tool_call>"}),
    ];
    let ids = text.chat_with_tools(&messages, false, &tools)?;
    let bytes: Vec<_> = ids.into_iter().flat_map(u32::to_le_bytes).collect();
    // Splash 353e4daf, Qwen tokenizer-compat c93e56b8.
    assert_eq!(
        format!("{:x}", Sha256::digest(bytes)),
        "a647726add9ae036bf506433fb3f4b22b240f7721a53a1c499b912c4e75cadb7"
    );

    let mut stream = text.chat_stream_with_tools(true, true);
    let mut parser = crate::tools::Parser::new(&tools);
    assert_eq!(stream.push(33488)?.unwrap().reasoning_content, "why");
    for id in [
        248058, 198, 27, 1628, 28, 14764, 29, 198, 510, 1628, 29, 198,
    ] {
        let delta = stream.push(id)?.unwrap();
        assert!(delta.reasoning_content.is_empty());
        let out = parser.push(&delta.content);
        assert!(out.content.is_empty() && out.tool_calls.is_empty());
    }
    let out = parser.push(&stream.push(248059)?.unwrap().content);
    assert_eq!(
        out.tool_calls[0]["function"],
        json!({"name":"weather", "arguments":"{}"})
    );
    Ok(())
}
