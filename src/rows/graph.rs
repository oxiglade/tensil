use super::{Error, Input, Result, Stage};
use std::{collections::HashMap, sync::Arc};

pub(super) enum Node {
    Input(u64),
    Apply(Stage, [Option<Arc<Node>>; 3]),
}

impl Node {
    fn take_parents(&mut self, pending: &mut Vec<Arc<Node>>) {
        if let Self::Apply(_, deps) = self {
            pending.extend(deps.iter_mut().filter_map(Option::take));
        }
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        // Dropping a long chain of last Arc references recursively exhausts the stack.
        let mut pending = Vec::new();
        self.take_parents(&mut pending);
        while let Some(parent) = pending.pop() {
            if let Some(mut node) = Arc::into_inner(parent) {
                node.take_parents(&mut pending);
            }
        }
    }
}

#[derive(Clone)]
pub(super) struct Value {
    pub node: Arc<Node>,
    pub inputs: Arc<Vec<(Input, u32)>>,
    pub width: usize,
    pub index_bound: Option<usize>,
}

pub(super) type Step = (Stage, u32, u32);

impl Value {
    pub fn input(input: &Input, dtype: u32) -> Self {
        Self {
            node: Arc::new(Node::Input(input.id)),
            inputs: Arc::new(vec![(input.clone(), dtype)]),
            width: input.width,
            index_bound: None,
        }
    }

    pub fn apply(
        stage: Stage,
        deps: [Option<Arc<Node>>; 3],
        inputs: Arc<Vec<(Input, u32)>>,
    ) -> Self {
        Self {
            width: stage.output_spec().0,
            index_bound: match stage {
                Stage::Argsort(width, _) => Some(width),
                _ => None,
            },
            node: Arc::new(Node::Apply(stage, deps)),
            inputs,
        }
    }

    pub fn schedule(
        outputs: &[Self],
        inputs: &[(Input, u32)],
        limit: usize,
    ) -> Result<(Vec<Step>, Vec<usize>)> {
        let n = inputs.len();
        let mut stages = Vec::new();
        let mut ids = HashMap::new();
        let mut pending: Vec<_> = outputs
            .iter()
            .rev()
            .map(|v| (v.node.as_ref(), false))
            .collect();
        let mut last = Vec::new();
        while let Some((node, visited)) = pending.pop() {
            let key = std::ptr::from_ref(node);
            if ids.contains_key(&key) {
                continue;
            }
            let id = match node {
                Node::Input(id) => inputs
                    .iter()
                    .position(|(input, _)| input.id == *id)
                    .unwrap(),
                Node::Apply(_, deps) if !visited => {
                    pending.push((node, true));
                    pending.extend(deps.iter().rev().flatten().map(|d| (d.as_ref(), false)));
                    continue;
                }
                Node::Apply(stage, deps) => {
                    let i = stages.len();
                    let reads = deps
                        .each_ref()
                        .map(|d| d.as_ref().map(|d| ids[&Arc::as_ptr(d)]));
                    for &src in reads.iter().flatten() {
                        if src >= n {
                            last[src - n] = i;
                        }
                    }
                    stages.push((stage, reads));
                    last.push(i);
                    n + i
                }
            };
            ids.insert(key, id);
        }
        let roots: Vec<_> = outputs.iter().map(|v| ids[&Arc::as_ptr(&v.node)]).collect();
        if roots.iter().any(|&id| id < n) {
            return Err(Error::Invalid("empty row program"));
        }
        if roots
            .iter()
            .enumerate()
            .any(|(i, id)| roots[..i].contains(id))
        {
            return Err(Error::Invalid("duplicate row output"));
        }
        if n.checked_add(stages.len())
            .is_none_or(|count| count > u32::MAX as usize)
        {
            return Err(Error::Invalid("too many row values"));
        }

        let rows = *inputs[0].0.rows.end();
        let mut locations: Vec<u32> = (0..n as u32).collect();
        let mut ends = Vec::new();
        let mut scratch: Vec<usize> = Vec::new();
        let mut steps = Vec::with_capacity(stages.len());
        for (i, (stage, reads)) in stages.into_iter().enumerate() {
            let (width, size) = stage.output_spec();
            let bytes = rows
                .checked_mul(width)
                .filter(|&count| count <= u32::MAX as usize)
                .and_then(|count| count.checked_mul(size))
                .filter(|&size| size <= isize::MAX as usize)
                .ok_or(Error::Invalid("row program exceeds index range"))?;
            let dst = if let Some(output) = roots.iter().position(|&root| root == n + i) {
                (n + output) as u32
            } else {
                let words = bytes.div_ceil(4);
                // Reads and writes of one dispatch can overlap in time.
                let free = (0..scratch.len())
                    .filter(|&s| ends[s] < i)
                    .min_by_key(|&s| (words.saturating_sub(scratch[s]), scratch[s]));
                let slot = free.unwrap_or_else(|| {
                    ends.push(0);
                    scratch.push(0);
                    ends.len() - 1
                });
                ends[slot] = last[i];
                scratch[slot] = scratch[slot].max(words);
                (n + roots.len() + slot) as u32
            };
            let [src, b, c] = reads.map(|r| r.map_or(u32::MAX, |id| locations[id]));
            let mut stage = stage.clone();
            if let Stage::Point(p) = &mut stage {
                p.b.slot = b;
                p.c.slot = c;
            } else if let Stage::Index(spec) = &mut stage {
                spec.b = b;
                spec.c = c;
            } else if let Stage::Indexed(_, spec) = &mut stage {
                spec.ids = b;
            }
            steps.push((stage, src, dst));
            locations.push(dst);
        }
        let bytes = scratch
            .iter()
            .try_fold(0usize, |sum, &n| sum.checked_add(n))
            .and_then(|n| n.checked_mul(4))
            .ok_or(Error::Invalid("row scratch too large"))?;
        if bytes > limit {
            return Err(Error::Capacity {
                needed: bytes,
                available: limit,
            });
        }
        Ok((steps, scratch))
    }
}
