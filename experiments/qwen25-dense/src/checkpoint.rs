use crate::Result;
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, ErrorKind, Read, Seek, SeekFrom};
use std::path::Path;
use tensil::Linear;

#[derive(Deserialize)]
struct Index {
    weight_map: BTreeMap<String, String>,
}

#[derive(Clone, Copy, Deserialize)]
enum Dtype {
    #[serde(rename = "BF16")]
    Bf16,
    #[serde(rename = "F32")]
    F32,
}

#[derive(Deserialize)]
struct Entry {
    dtype: Dtype,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

pub struct Checkpoint {
    shards: Vec<File>,
    entries: BTreeMap<String, (usize, u64, Entry)>,
}

impl Checkpoint {
    pub fn open(dir: &Path) -> Result<Self> {
        let index = match File::open(dir.join("model.safetensors.index.json")) {
            Ok(file) => Some(serde_json::from_reader::<_, Index>(BufReader::new(file))?.weight_map),
            Err(e) if e.kind() == ErrorKind::NotFound => None,
            Err(e) => return Err(e.into()),
        };
        let names = index.as_ref().map_or_else(
            || BTreeSet::from(["model.safetensors"]),
            |index| index.values().map(String::as_str).collect::<BTreeSet<_>>(),
        );
        let mut shards = Vec::new();
        let mut entries = BTreeMap::new();
        for name in names {
            if Path::new(name).file_name().and_then(|p| p.to_str()) != Some(name)
                || !name.ends_with(".safetensors")
            {
                return Err(format!("invalid shard name: {name}").into());
            }
            let mut file = File::open(dir.join(name))?;
            let size = file.metadata()?.len();
            let mut len = [0; 8];
            file.read_exact(&mut len)?;
            let len = u64::from_le_bytes(len);
            if !(1..=100_000_000).contains(&len) || 8 + len > size {
                return Err(format!("{name}: invalid safetensors header length").into());
            }
            let start = 8 + len;
            let mut header = vec![0; len as usize];
            file.read_exact(&mut header)?;
            let mut header: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header)?;
            header.remove("__metadata__");
            let mut spans = Vec::with_capacity(header.len());
            for (key, entry) in header {
                let entry: Entry = serde_json::from_value(entry)
                    .map_err(|e| format!("{name}: {key}: only dense BF16/F32 supported: {e}"))?;
                let [first, end] = entry.data_offsets;
                let size_bytes = match entry.dtype {
                    Dtype::Bf16 => 2u64,
                    Dtype::F32 => 4,
                };
                let bytes = entry.shape.iter().try_fold(size_bytes, |n, &d| {
                    n.checked_mul(d as u64).filter(|&n| n != 0)
                });
                if bytes.is_none() || end.checked_sub(first) != bytes || end > size - start {
                    return Err(format!("{name}: invalid extent for {key}").into());
                }
                if index
                    .as_ref()
                    .is_some_and(|i| i.get(&key).map(String::as_str) != Some(name))
                {
                    return Err(format!("{name}: index disagrees for {key}").into());
                }
                spans.push((first, end));
                if entries
                    .insert(key, (shards.len(), start + first, entry))
                    .is_some()
                {
                    return Err(format!("{name}: duplicate tensor").into());
                }
            }
            spans.sort_unstable();
            let mut offset = 0;
            for (first, end) in spans {
                if first != offset {
                    return Err(format!("{name}: tensor extents overlap or leave a gap").into());
                }
                offset = end;
            }
            if offset != size - start {
                return Err(format!("{name}: tensor extents do not cover shard payload").into());
            }
            shards.push(file);
        }
        if index.is_some_and(|i| i.len() != entries.len()) {
            return Err("index names missing tensors".into());
        }
        Ok(Self { shards, entries })
    }

    fn tensor(&self, key: &str, shape: &[usize]) -> Result<(File, Dtype, usize)> {
        let (shard, offset, entry) = self
            .entries
            .get(key)
            .ok_or_else(|| format!("missing {key}"))?;
        if entry.shape != shape {
            return Err(format!("{key}: expected {shape:?}, found {:?}", entry.shape).into());
        }
        let mut file = self.shards[*shard].try_clone()?;
        file.seek(SeekFrom::Start(*offset))?;
        Ok((file, entry.dtype, shape.iter().product()))
    }

    pub fn linear(&self, key: &str, shape: [usize; 2]) -> Result<Linear> {
        let (file, dtype, count) = self.tensor(key, &shape)?;
        Ok(match dtype {
            Dtype::Bf16 => Linear::dense_bf16(shape, read(file, count, u16::from_le_bytes)?)?,
            Dtype::F32 => Linear::dense(shape, read(file, count, f32::from_le_bytes)?)?,
        })
    }

    pub fn joined_bf16(&self, parts: &[(String, usize)], inputs: usize) -> Result<Linear> {
        let outputs = parts.iter().map(|(_, rows)| rows).sum::<usize>();
        let mut weights = Vec::with_capacity(outputs * inputs);
        for (key, rows) in parts {
            let (file, dtype, count) = self.tensor(key, &[*rows, inputs])?;
            if !matches!(dtype, Dtype::Bf16) {
                return Err(format!("{key}: joined projection requires BF16").into());
            }
            read_into(file, count, u16::from_le_bytes, &mut weights)?;
        }
        Ok(Linear::dense_bf16([outputs, inputs], weights)?)
    }

    pub fn vector(&self, key: &str, width: usize) -> Result<Vec<f32>> {
        let (file, dtype, count) = self.tensor(key, &[width])?;
        Ok(match dtype {
            Dtype::Bf16 => read(file, count, |b| {
                f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16)
            })?,
            Dtype::F32 => read(file, count, f32::from_le_bytes)?,
        })
    }

    pub fn bytes(&self, key: &str) -> u64 {
        let [first, end] = self.entries[key].2.data_offsets;
        end - first
    }
}

fn read<T, const N: usize>(
    file: File,
    count: usize,
    decode: impl Fn([u8; N]) -> T,
) -> Result<Vec<T>> {
    let mut result = Vec::with_capacity(count);
    read_into(file, count, decode, &mut result)?;
    Ok(result)
}

fn read_into<T, const N: usize>(
    mut file: File,
    count: usize,
    decode: impl Fn([u8; N]) -> T,
    result: &mut Vec<T>,
) -> Result<()> {
    let end = result.len() + count;
    let mut bytes = [0; 64 * 1024];
    while result.len() < end {
        let n = (end - result.len()).min(bytes.len() / N) * N;
        file.read_exact(&mut bytes[..n])?;
        result.extend(bytes[..n].as_chunks::<N>().0.iter().copied().map(&decode));
    }
    Ok(())
}
