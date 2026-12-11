use super::*;
use std::sync::{mpsc, Mutex, RwLock};
use std::thread::{self, Thread};

// Blocking on the standard channel can allocate waiter storage on a hot call.
struct Sender<T>(Option<mpsc::SyncSender<T>>, Thread);

impl<T> Sender<T> {
    fn send(&self, item: T) -> std::result::Result<(), &'static str> {
        self.0
            .as_ref()
            .unwrap()
            .try_send(item)
            .map_err(|_| "worker channel unavailable")?;
        self.1.unpark();
        Ok(())
    }
}

impl<T> Drop for Sender<T> {
    fn drop(&mut self) {
        self.0.take();
        self.1.unpark();
    }
}

fn recv<T>(rx: &mpsc::Receiver<T>) -> Option<T> {
    loop {
        match rx.try_recv() {
            Ok(v) => return Some(v),
            Err(mpsc::TryRecvError::Empty) => thread::park(),
            Err(mpsc::TryRecvError::Disconnected) => return None,
        }
    }
}

pub(super) fn bench(device: Device, dir: &Path, order: &str) -> Result<()> {
    let Layer {
        blocks,
        xs,
        ys,
        positions,
        parts,
        ..
    } = Layer::prepare(device, dir, MAX_TOKENS, MAX_TOKENS)?;
    let mut buffers = vec![(xs, ys)];
    for _ in 1..TOP {
        buffers.push((
            device.buffer_for(&blocks[0].0)?,
            device.reserve_io(MAX_TOKENS * K)?,
        ));
    }
    let blocks: Vec<_> = blocks.into_iter().map(Mutex::new).collect();
    // Darwin's first lock can allocate even when no other worker owns the expert.
    for block in &blocks {
        drop(block.lock().unwrap());
    }
    let routes = RwLock::new((positions, [0; EXPERTS]));
    let parts = Mutex::new(parts);
    let mut dst = vec![GUARD; (MAX_TOKENS + 1) * K];
    let mut sizes = [1, 32, MAX_TOKENS];
    if order == "workers-reverse" {
        sizes.reverse();
    }
    let batches = sizes
        .map(|n| Batch::read(dir, n))
        .into_iter()
        .collect::<Result<Vec<_>>>()?;

    std::thread::scope(|scope| -> Result<()> {
        let mut workers = Vec::with_capacity(TOP);
        for (lane, (mut xs, mut ys)) in buffers.into_iter().enumerate() {
            let mut ws = device.workspace()?;
            blocks[0].lock().unwrap().1.reserve_workspace(&mut ws)?;
            let (jobs, requests) = mpsc::sync_channel::<(&Batch, usize)>(1);
            let (finish, results) = mpsc::sync_channel(1);
            let finish = Sender(Some(finish), thread::current());
            let (routes, blocks, parts) = (&routes, &blocks, &parts);
            let worker = scope.spawn(move || {
                let mut previous = None;
                while let Some((batch, shift)) = recv(&requests) {
                    let result = (|| -> std::result::Result<(), tensil::Error> {
                        let route = routes.read().unwrap();
                        let (mut begin, mut next) = (0, shift);
                        for (expert, &end) in route.1.iter().enumerate() {
                            if begin == end {
                                continue;
                            }
                            if next % TOP == lane {
                                let slots = &route.0[begin..end];
                                let x = xs.fill_rows(..slots.len(), |i, row| {
                                    row.copy_from_slice(&batch.x[slots[i] / TOP * K..][..K]);
                                })?;
                                let mut plan = blocks[expert].lock().unwrap();
                                let (input, block) = &mut *plan;
                                block.run_into(&mut ws, input.bind(&x), &mut ys)?;
                                let y = ys.read()?;
                                let mut parts = parts.lock().unwrap();
                                for (&slot, row) in slots.iter().zip(y.as_chunks::<K>().0) {
                                    parts[slot * K..][..K].copy_from_slice(row);
                                }
                            }
                            begin = end;
                            next += 1;
                        }
                        Ok(())
                    })();
                    let now = ALLOCS.get();
                    if let Some(count) = previous.replace(now) {
                        assert_eq!(now, count, "worker {lane} allocated");
                    }
                    if finish.send(result).is_err() {
                        break;
                    }
                }
            });
            workers.push((Sender(Some(jobs), worker.thread().clone()), results));
        }
        for (n, batch) in sizes.into_iter().zip(&batches) {
            dst.fill(GUARD);
            let warm = Instant::now();
            let mut samples = [0.; 101];
            let (mut i, mut calls) = (0, 0);
            while i < samples.len() {
                let before = ALLOCS.get();
                let start = Instant::now();
                {
                    let mut route = routes.write().unwrap();
                    route.1 = group(&batch.ids, &mut route.0);
                }
                for (jobs, _) in &workers {
                    jobs.send((batch, calls % TOP))?;
                }
                for (_, results) in &workers {
                    recv(results).ok_or("worker stopped")??;
                }
                combine(&mut dst[..n * K], &parts.lock().unwrap(), &batch.gates);
                black_box(&dst[..n * K]);
                let ms = start.elapsed().as_secs_f64() * 1e3;
                if calls != 0 {
                    assert_eq!(ALLOCS.get(), before, "coordinator allocated");
                }
                let timed = warm.elapsed().as_secs() >= 3;
                if calls == 0 || order == "workers-check" || (timed && (i == 0 || i == 100)) {
                    let err = check(&dst[..n * K], &batch.reference);
                    assert!(dst[n * K..].iter().all(|v| *v == GUARD));
                    println!("checked tokens={n} shift={} max_abs={err:e}", calls % TOP);
                }
                calls += 1;
                if order == "workers-check" && calls == TOP {
                    break;
                }
                if timed {
                    samples[i] = ms;
                    i += 1;
                }
            }
            if order != "workers-check" {
                println!("whole_samples_ms tokens={n} {samples:?}");
            }
        }
        Ok(())
    })
}
