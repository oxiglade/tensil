use crate::{Error, Result};
use std::{
    cell::RefCell,
    ffi::c_void,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
};

unsafe extern "C" {
    #[cfg(all(test, tensil_metal_test_hooks))]
    fn tensil_metal_test_fail_command(command: *mut c_void);
    fn tensil_metal_finish_rows(
        commands: *mut *mut c_void,
        origins: *const u64,
        count: usize,
    ) -> usize;
}

const WINDOW: usize = 64;
static NEXT_ORIGIN: AtomicU64 = AtomicU64::new(1);

pub(crate) struct Drain(pub(super) Option<Arc<Mutex<Pending>>>);

impl Drain {
    pub(crate) fn complete(mut self) {
        self.0 = None;
    }
}

impl Drop for Drain {
    fn drop(&mut self) {
        if let Some(queue) = &self.0 {
            queue.lock().unwrap_or_else(|p| p.into_inner()).finish();
        }
    }
}

#[derive(Default)]
pub(crate) struct Usage {
    last: RefCell<Option<(Arc<Mutex<Pending>>, u64)>>,
    invalid: Arc<AtomicU64>,
}

impl Usage {
    pub(super) fn bind(&self, workspace: Option<&Arc<Mutex<Pending>>>, reads: bool) -> Result<()> {
        if let Some((queue, seq)) = self.last.borrow().as_ref() {
            if !workspace.is_some_and(|ws| Arc::ptr_eq(ws, queue)) {
                let mut pending = queue.lock().unwrap_or_else(|p| p.into_inner());
                if *seq > pending.completed {
                    pending.finish();
                }
            }
        }
        let origin = self.invalid.load(Ordering::Acquire);
        if reads && origin != 0 {
            Err(Error::Submission(origin))
        } else {
            Ok(())
        }
    }

    pub(crate) fn host(&self, reads: bool) -> Result<()> {
        self.bind(None, reads)
    }
    pub(super) fn idle_after_bind(&self, queue: &Arc<Mutex<Pending>>, pending: &Pending) -> bool {
        // bind already drained any use on another queue.
        self.last
            .borrow()
            .as_ref()
            .is_none_or(|(last, seq)| !Arc::ptr_eq(last, queue) || *seq <= pending.completed)
    }
    pub(crate) fn reset(&self) {
        self.invalid.store(0, Ordering::Release);
    }
}

pub(crate) struct Pending {
    commands: Vec<*mut c_void>,
    origins: [u64; WINDOW],
    writes: Vec<(u64, Arc<AtomicU64>)>,
    completed: u64,
    error: Option<Error>,
    #[cfg(test)]
    fail_at: Option<usize>,
}

// Each retained command is owned by this list and inspected only while locked.
unsafe impl Send for Pending {}

impl Default for Pending {
    fn default() -> Self {
        Self {
            commands: Vec::with_capacity(WINDOW),
            origins: [0; WINDOW],
            writes: Vec::new(),
            completed: 0,
            error: None,
            #[cfg(test)]
            fail_at: None,
        }
    }
}

impl Pending {
    pub(super) fn reserve(&mut self, outputs: usize) -> Result<()> {
        self.finish();
        self.writes
            .try_reserve(
                outputs
                    .checked_mul(WINDOW)
                    .ok_or(Error::Invalid("submission window overflow"))?,
            )
            .map_err(|_| Error::Device("could not reserve submission window"))
    }

    pub(super) fn is_idle(&self) -> bool {
        self.commands.is_empty()
    }

    pub(super) fn check(&mut self, synchronous: bool, outputs: usize) -> Result<()> {
        if synchronous
            || self.commands.len() == WINDOW
            || self.writes.capacity() - self.writes.len() < outputs
        {
            self.finish();
        }
        if let Some(error) = self.error.take() {
            return Err(error);
        }
        if !synchronous
            && (self.writes.capacity() < outputs || self.completed > u64::MAX - WINDOW as u64)
        {
            return Err(Error::Invalid("submission exceeds reserved window"));
        }
        Ok(())
    }

    pub(super) fn record(
        &mut self,
        queue: &Arc<Mutex<Self>>,
        command: *mut c_void,
        args: &[&Usage],
        outputs: &[&Usage],
    ) {
        self.origins[self.commands.len()] = NEXT_ORIGIN.fetch_add(1, Ordering::Relaxed);
        self.commands.push(command);
        let seq = self.completed + self.commands.len() as u64;
        for usage in args.iter().chain(outputs) {
            usage.last.replace(Some((queue.clone(), seq)));
        }
        for usage in outputs {
            usage.reset();
            self.writes.push((seq, usage.invalid.clone()));
        }
    }

    pub(super) fn finish(&mut self) {
        if self.commands.is_empty() {
            return;
        }
        let n = self.commands.len();
        #[cfg(all(test, tensil_metal_test_hooks))]
        if let Some(i) = self.fail_at.take() {
            unsafe { tensil_metal_test_fail_command(self.commands[i]) };
        }
        let first = unsafe {
            tensil_metal_finish_rows(self.commands.as_mut_ptr(), self.origins.as_ptr(), n)
        };
        #[cfg(all(test, not(tensil_metal_test_hooks)))]
        let first = first.min(self.fail_at.take().unwrap_or(n));
        if first < n {
            let origin = self.origins[first];
            self.error.get_or_insert(Error::Submission(origin));
            for (seq, invalid) in &self.writes {
                if *seq > self.completed + first as u64 {
                    invalid.store(origin, Ordering::Release);
                }
            }
        }
        self.completed += n as u64;
        self.commands.clear();
        self.writes.clear();
    }
}

#[test]
fn lookup_defers_for_proven_or_idle_in_range_ids() -> Result<()> {
    let _counters = super::COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    use crate::{Device, Input, Linear, Outputs, Tensor};
    let d = Device::Metal;
    let mut ws = d.workspace()?;
    let pending = |ws: &crate::Workspace| match &ws.0 {
        crate::storage::Queue::Metal(q) => q.2.lock().unwrap().commands.len(),
        _ => unreachable!(),
    };
    let slot = Input::<1, u32>::new([1])?;
    let scores = Input::<1>::new([3])?;
    let mut outputs = Outputs::new();
    let table = Linear::from_rows(vec![[10., 11.], [20., 21.]])?;
    let row = outputs.request(&Tensor::input(&slot).embedding(&table)?);
    let lookup = outputs.prepare(&mut ws)?;
    let mut outputs = Outputs::new();
    let pick = outputs.request(&Tensor::input(&scores).argmax(0)?);
    let choose = outputs.prepare(&mut ws)?;
    let mut ids = slot.reserve(d)?;
    let mut x = scores.reserve(d)?;
    let mut y = row.reserve(d)?;
    let run = |ws: &mut _, ids: &_, y: &mut _| lookup.run(ws, [slot.bind(ids)], [row.bind(y)]);

    ids.fill(1, |_| 2)?;
    assert_eq!(
        run(&mut ws, &ids, &mut y),
        Err(crate::rows::CHECKED_INDEX_ERROR)
    );
    assert_eq!(y.shape(), None);
    ids.fill(1, |_| 1)?;
    run(&mut ws, &ids, &mut y)?;
    assert_eq!(pending(&ws), 1);
    assert_eq!(y.read()?, &[20., 21.]);

    for completed in [false, true] {
        x.fill(3, |i| f32::from(i == 0))?;
        choose.run(&mut ws, [scores.bind(&x)], [pick.bind(&mut ids)])?;
        if completed {
            assert_eq!(ids.read()?, &[0]);
        }
        run(&mut ws, &ids, &mut y)?;
        assert_eq!(pending(&ws), usize::from(completed));
        assert_eq!(y.read()?, &[10., 11.]);
    }

    let columns = Input::<2, u32>::new([1, 1])?;
    let mut outputs = Outputs::new();
    let selected = outputs.request(
        &Tensor::input(&slot)
            .embedding(&table)?
            .take_along(1, &Tensor::input(&columns))?,
    );
    let mixed = outputs.prepare(&mut ws)?;
    let mut bad = columns.reserve(d)?;
    bad.fill([1, 1], |_| 2)?;
    let mut out = selected.reserve(d)?;
    assert_eq!(
        mixed.run(
            &mut ws,
            [columns.bind(&bad), slot.bind(&ids)],
            [selected.bind(&mut out)]
        ),
        Err(crate::rows::CHECKED_INDEX_ERROR)
    );
    assert_eq!(pending(&ws), 0);
    assert_eq!(out.shape(), None);

    let mut ws = d.workspace()?;
    let wide = Linear::from_rows(vec![[10., 11.], [20., 21.], [30., 31.]])?;
    let s = Tensor::input(&scores);
    let width = crate::Dim::dynamic(1..=3)?;
    let dynamic = Input::<1>::new([width])?;
    let min = Tensor::input(&dynamic)
        .reshape((width, 1))?
        .argmin(0)?
        .reshape([1])?;
    x.fill(3, |i| i as f32)?;
    for (ids, input, weights, queued, expected) in [
        (s.topk_indices(0, 1)?, &scores, &wide, 1, [30., 31.]),
        (s.argmax(0)?, &scores, &wide, 1, [30., 31.]),
        (min.clone(), &dynamic, &wide, 1, [10., 11.]),
        (min, &dynamic, &table, 0, [10., 11.]),
    ] {
        let mut outputs = Outputs::new();
        let row = outputs.request(&ids.embedding(weights)?);
        let lookup = outputs.prepare(&mut ws)?;
        lookup.run(&mut ws, [input.bind(&x)], [row.bind(&mut y)])?;
        assert_eq!(pending(&ws), queued);
        assert_eq!(y.read()?, &expected);
    }
    Ok(())
}

#[test]
fn failed_submission_poisons_only_the_suffix() -> Result<()> {
    let _counters = super::COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    use crate::{Device, Dim, Input, Outputs, Tensor};
    let d = Device::Metal;
    let mut ws = d.workspace()?;
    let input = Input::<2>::new([1, 2])?;
    let mut outputs = Outputs::new();
    let (_, appended) = Tensor::input(&input).append_rows(Dim::dynamic(1..=4)?, &mut outputs)?;
    let plan = outputs.prepare(&mut ws)?;
    let mut x = input.reserve(d)?;
    x.fill([1, 2], |i| (3 + i) as f32)?;
    let [mut a, mut b, mut c] = [(); 3].map(|_| appended.reserve(d).unwrap());
    let up = crate::Linear::from_rows(vec![[1.], [0.]])?;
    let down = crate::Linear::from_rows(vec![[1.]])?;
    let slot = up.input(1..=2);
    let mut expert = d.prepare_gpt_oss_expert_plan(&up.forward(&slot), &[0.; 2], &down, &[0.])?;
    expert.reserve_workspace(&mut ws)?;
    let mut source = d.reserve_io(2)?;
    source.fill(2, |_| 1.)?;
    let mut untouched = d.reserve_io(2)?;
    untouched.fill(2, |_| 99.)?;
    for out in [&mut a, &mut b, &mut c] {
        plan.run(&mut ws, [input.bind(&x)], [appended.bind(out)])?;
    }
    let crate::storage::Queue::Metal(ref queue) = ws.0 else {
        unreachable!()
    };
    let error = {
        let mut window = queue.2.lock().unwrap();
        let batched = std::env::var_os("TENSIL_DECODE_ONE_CB").is_some();
        assert_ne!(window.commands[0], window.commands[1]);
        assert_eq!(window.commands[1] == window.commands[2], batched);
        // With hooks, fail C's actual command buffer. Its first write was B's append.
        window.fail_at = Some(if batched && cfg!(tensil_metal_test_hooks) {
            2
        } else {
            1
        });
        Error::Submission(window.origins[1])
    };
    std::thread::scope(|s| s.spawn(|| assert_eq!(c.read(), Err(error))).join().unwrap());
    assert_eq!(a.read()?, &[3., 4.]);
    assert_eq!(b.read(), Err(error));
    let mut other = d.workspace()?;
    plan.reserve_workspace(&mut other)?;
    assert_eq!(
        plan.run(&mut other, [input.bind(&x)], [appended.bind(&mut b)]),
        Err(error)
    );
    drop(c);
    b.clear();
    assert_eq!(
        expert.run_into(&mut ws, slot.bind_io(&source)?, &mut untouched),
        Err(error)
    );
    assert_eq!(untouched.read()?, &[99., 99.]);
    plan.run(&mut ws, [input.bind(&x)], [appended.bind(&mut b)])?;
    assert_eq!(b.read()?, &[3., 4.]);
    Ok(())
}

#[test]
fn empty_materializations_report_failed_submissions_before_resizing() -> Result<()> {
    let _counters = super::COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    use crate::{Device, Input, Layout, Outputs, Tensor};
    let d = Device::Metal;
    let mut ws = d.workspace()?;
    let input = Input::<1>::new([1])?;
    let mut outputs = Outputs::new();
    let dst = outputs.request(&(&Tensor::input(&input) * 2.));
    let plan = outputs.prepare(&mut ws)?;
    let mut x = input.reserve(d)?;
    x.fill(1, |_| 1.)?;
    let mut y = dst.reserve(d)?;
    let source = d.reserve_io(1)?;
    let mut out = d.reserve_io(1)?;
    let mut other = d.workspace()?;
    let empty = d.prepare_copy(Layout::contiguous([0])?)?;
    let rows = d.prepare_copy(Layout::contiguous([1])?)?;
    let no_columns = d.prepare_copy(Layout::strided(1, [1, 0], [1, 1], 0)?)?;
    for active_rows in [false, true] {
        for (read_first, replace_failed, foreign) in [
            (false, false, false),
            (true, false, false),
            (true, true, false),
            (false, true, true),
        ] {
            out.fill(1, |_| 99f32)?;
            plan.run(&mut ws, [input.bind(&x)], [dst.bind(&mut y)])?;
            let crate::storage::Queue::Metal(ref queue) = ws.0 else {
                unreachable!()
            };
            let error = {
                let mut pending = queue.2.lock().unwrap();
                pending.fail_at = Some(0);
                Error::Submission(pending.origins[0])
            };
            if read_first {
                assert_eq!(y.read(), Err(error));
            }
            let copy = |ws: &mut _, out: &mut _| {
                if active_rows {
                    rows.run_active_rows_into(ws, &source, out)
                } else {
                    empty.run_into(ws, &source, out)
                }
            };
            if foreign {
                copy(&mut other, &mut y)?;
                assert!(y.read()?.is_empty());
                assert_eq!(copy(&mut ws, &mut out), Err(error));
                assert_eq!(out.read()?, &[99.]);
            } else {
                let target = if replace_failed { &mut y } else { &mut out };
                assert_eq!(copy(&mut ws, target), Err(error));
                if replace_failed {
                    assert_eq!(target.read(), Err(error));
                } else {
                    assert_eq!(target.read()?, &[99.]);
                }
                copy(&mut ws, target)?;
                assert!(target.read()?.is_empty());
            }
        }
        out.fill(1, |_| 99.)?;
        plan.run(&mut ws, [input.bind(&x)], [dst.bind(&mut y)])?;
        let crate::storage::Queue::Metal(ref queue) = ws.0 else {
            unreachable!()
        };
        let error = {
            let mut pending = queue.2.lock().unwrap();
            pending.fail_at = Some(0);
            Error::Submission(pending.origins[0])
        };
        let result = if active_rows {
            no_columns.run_active_rows_into(&mut other, &y, &mut out)
        } else {
            no_columns.run_into(&mut other, &y, &mut out)
        };
        assert_eq!(result, Err(error));
        assert_eq!(out.read()?, &[99.]);
        assert_eq!(rows.run_into(&mut ws, &x, &mut out), Err(error));
        assert_eq!(out.read()?, &[99.]);
    }
    Ok(())
}

#[test]
fn failed_owned_handoff_keeps_consumer_destination() -> Result<()> {
    let _counters = super::COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    use crate::{Device, Input, Outputs, Tensor};
    let d = Device::Metal;
    let a = Input::<1>::new([2])?;
    let b = Input::<1>::new([2])?;
    let mut outputs = Outputs::new();
    let mid = outputs.request(&(&Tensor::input(&a) * 2.));
    let mut producer = outputs.with_scratch_limit(64).prepare_in(d.workspace()?)?;
    let mut outputs = Outputs::new();
    let dst = outputs.request(&(&Tensor::input(&b) * -3.));
    let mut consumer = outputs.with_scratch_limit(64).prepare_in(d.workspace()?)?;
    let (mut x, mut y, mut z) = (a.reserve(d)?, mid.reserve(d)?, dst.reserve(d)?);
    x.fill(2, |i| i as f32 + 3.)?;
    z.fill(2, |_| 99.)?;
    producer.run(&x, [mid.bind(&mut y)])?;
    let error = {
        let crate::Memory::Metal(buffer) = &y.memory else {
            unreachable!()
        };
        let last = buffer.usage.last.borrow();
        let mut queue = last.as_ref().unwrap().0.lock().unwrap();
        queue.fail_at = Some(0);
        Error::Submission(queue.origins[0])
    };
    assert_eq!(consumer.run([b.bind(&y)], [dst.bind(&mut z)]), Err(error));
    assert_eq!(z.read()?, &[99., 99.]);
    Ok(())
}

#[test]
fn synchronous_consumers_drain_open_submissions() -> Result<()> {
    let _counters = super::COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    use crate::storage::{Memory, Queue};
    use crate::{Device, Input, Layout, Linear, Outputs, Tensor};
    let d = Device::Metal;
    let mut ws = d.workspace()?;
    let input = Input::<1>::new([2])?;
    let mut outputs = Outputs::new();
    let dst = outputs.request(&(&Tensor::input(&input) * 2.));
    let plan = outputs.prepare(&mut ws)?;
    let mut x = input.reserve(d)?;
    let mut y = dst.reserve(d)?;
    let mut out = d.reserve_io(2)?;
    let copy = d.prepare_copy(Layout::contiguous([2])?)?;
    let up = Linear::from_rows(vec![[1.], [0.]])?;
    let down = Linear::from_rows(vec![[1.]])?;
    let slot = up.input(1..=2);
    let mut expert = d.prepare_gpt_oss_expert_plan(&up.forward(&slot), &[0.; 2], &down, &[0.])?;
    expert.reserve_workspace(&mut ws)?;
    let mut projection = super::Plan::new(&down, &(1..=2), false, false)?;
    let mut submit = |ws: &mut _, y: &mut _, value: f32| -> Result<()> {
        x.fill(2, |i| value + i as f32)?;
        plan.run(ws, [input.bind(&x)], [dst.bind(y)])?;
        plan.run(ws, [input.bind(&x)], [dst.bind(y)])
    };
    submit(&mut ws, &mut y, 1.)?;
    copy.run_into(&mut ws, &y, &mut out)?;
    assert_eq!(out.read()?, &[2., 4.]);
    submit(&mut ws, &mut y, 2.)?;
    expert.run_into(&mut ws, slot.bind_io(&y)?, &mut out)?;
    for (&got, t) in out.read()?.iter().zip([4f32, 6.]) {
        assert!((got - t / (1. + (-1.702 * t).exp())).abs() < 2e-5);
    }
    submit(&mut ws, &mut y, 3.)?;
    let (Queue::Metal(queue), Memory::Metal(src), Memory::Metal(dst)) =
        (&mut ws.0, &y.memory, &mut out.memory)
    else {
        unreachable!()
    };
    projection.run(queue, src, None, dst, 2)?;
    assert_eq!(dst.as_slice(), &[6., 8.]);
    Ok(())
}

#[test]
fn dependent_work_crosses_workspaces_and_survives_unwind() -> Result<()> {
    let _counters = super::COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    use crate::{Device, Input, Outputs, Tensor};
    let d = Device::Metal;
    let slot = Input::<1>::new([2])?;
    let mut outputs = Outputs::new();
    let dst = outputs.request(&(&Tensor::input(&slot) * 2.));
    let mut a = d.workspace()?;
    let plan = outputs.prepare(&mut a)?;
    let mut b = d.workspace()?;
    plan.reserve_workspace(&mut b)?;
    let mut x = slot.reserve(d)?;
    let mut y = dst.reserve(d)?;
    let mut z = dst.reserve(d)?;
    x.fill(2, |i| (i + 2) as f32)?;
    plan.run(&mut a, [slot.bind(&x)], [dst.bind(&mut z)])?;
    plan.run(&mut a, [slot.bind(&x)], [dst.bind(&mut y)])?;
    std::thread::scope(|s| {
        let (b, y, z, plan, slot, dst) = (&mut b, &mut y, &mut z, &plan, &slot, &dst);
        s.spawn(move || plan.run(b, [slot.bind(y)], [dst.bind(z)]))
            .join()
            .unwrap()
    })?;
    y.fill(2, |_| -1.)?;
    assert_eq!(z.read()?, &[8., 12.]);
    plan.run(&mut a, [slot.bind(&x)], [dst.bind(&mut z)])?;
    plan.run(&mut a, [slot.bind(&x)], [dst.bind(&mut y)])?;
    std::thread::scope(|s| -> Result<()> {
        let reader = s.spawn(|| assert_eq!(y.read().unwrap(), &[4., 6.]));
        for _ in 0..64 {
            plan.run(&mut a, [slot.bind(&x)], [dst.bind(&mut z)])?;
        }
        reader.join().unwrap();
        Ok(())
    })?;
    assert_eq!(z.read()?, &[4., 6.]);
    y.fill(2, |_| -1.)?;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut ws = a;
        plan.run(&mut ws, [slot.bind(&x)], [dst.bind(&mut z)])
            .unwrap();
        plan.run(&mut ws, [slot.bind(&y)], [dst.bind(&mut z)])
            .unwrap();
        panic!("after submit");
    }));
    assert!(result.is_err());
    assert_eq!(z.read()?, &[-2., -2.]);
    Ok(())
}

#[test]
fn sixty_fifth_submission_drains_and_dropping_its_input_fences_it() -> Result<()> {
    let _counters = super::COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    use crate::{Device, Input, Outputs, Tensor};
    let mut ws = Device::Metal.workspace()?;
    let input = Input::<1>::new([2])?;
    let mut outputs = Outputs::new();
    let dst = outputs.request(&(&Tensor::input(&input) * 2.));
    let plan = outputs.prepare(&mut ws)?;
    let mut x = input.reserve(Device::Metal)?;
    let mut y = dst.reserve(Device::Metal)?;
    x.fill(2, |i| i as f32 + 1.)?;
    let crate::storage::Queue::Metal(ref workspace) = ws.0 else {
        unreachable!()
    };
    let queue = workspace.2.clone();
    for _ in 0..WINDOW + 1 {
        plan.run(&mut ws, [input.bind(&x)], [dst.bind(&mut y)])?;
    }
    assert_eq!(queue.lock().unwrap().completed, WINDOW as u64);
    let _ = std::panic::catch_unwind(|| {
        let _guard = queue.lock().unwrap();
        panic!("poison queue before drop");
    });
    drop(x);
    assert_eq!(
        queue.lock().unwrap_or_else(|p| p.into_inner()).completed,
        WINDOW as u64 + 1
    );
    assert_eq!(y.read()?, &[2., 4.]);
    Ok(())
}
