//! Statistics for the change marking order, see [`crate::mark_order`].
//!
//! Enabled by `BEVY_MATERIAL_SPECIALIZE_STATS=<frames>`, like the
//! specialization memo. Every `<frames>` frames one log line reports, per
//! frame, the entries of `DirtySpecializations::changed_renderables`, how
//! many of them were already there in the previous frame (same entity),
//! the echoes added by the check mode, the check results and the system
//! times of material, prepass and shadow specialization and queuing.

use std::sync::Mutex;

use bevy_ecs::prelude::*;
use bevy_log::{error, info};
use bevy_platform::time::Instant;
use bevy_render::{camera::DirtySpecializations, sync_world::MainEntityHashSet};

use crate::mark_order::{self, MarkOrderCheck, MarkOrderEchoes};
use crate::specialization_memo::{self, percentile};

/// Systems whose time is recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Slot {
    SpecializeMaterial,
    QueueMaterial,
    SpecializePrepass,
    QueuePrepass,
    SpecializeShadows,
    QueueShadows,
}

const SLOTS: usize = 6;
const SLOT_NAMES: [&str; SLOTS] = [
    "spec",
    "queue",
    "prepass_spec",
    "prepass_queue",
    "shadow_spec",
    "shadow_queue",
];

/// Microseconds per slot accumulated during the current frame.
static FRAME_TIMES: Mutex<[u32; SLOTS]> = Mutex::new([0; SLOTS]);

/// Measures one system run and adds it to its slot when dropped. Does
/// nothing without statistics.
pub(crate) struct SystemTimer {
    slot: Slot,
    start: Option<Instant>,
}

impl SystemTimer {
    pub(crate) fn start(slot: Slot) -> Self {
        Self {
            slot,
            start: specialization_memo::stats_start(),
        }
    }
}

impl Drop for SystemTimer {
    fn drop(&mut self) {
        if let Some(start) = self.start {
            let micros = specialization_memo::micros_since(start);
            if let Ok(mut times) = FRAME_TIMES.lock() {
                let slot = &mut times[self.slot as usize];
                *slot = slot.saturating_add(micros);
            }
        }
    }
}

/// Counters of one frame.
#[derive(Clone, Copy, Default)]
struct Frame {
    entries: u32,
    repeats: u32,
    echoes: u32,
    times: [u32; SLOTS],
}

/// Rolling window of frames.
#[derive(Default)]
pub(crate) struct MarkOrderStats {
    frames: Vec<Frame>,
    previous: MainEntityHashSet,
}

/// Records the current frame; runs after all queue systems.
pub(crate) fn record_mark_order_stats(
    dirty: Res<DirtySpecializations>,
    echoes: Option<Res<MarkOrderEchoes>>,
    mut check: ResMut<MarkOrderCheck>,
    mut stats: Local<MarkOrderStats>,
) {
    if check.frame.mismatches > 0 {
        error!(
            "material mark order check: {} phase entries changed by echoes in one frame",
            check.frame.mismatches
        );
    }
    let every = specialization_memo::stats_every() as usize;
    if every == 0 {
        check.take_frame();
        return;
    }
    let times = FRAME_TIMES
        .lock()
        .map(|mut times| core::mem::take(&mut *times))
        .unwrap_or_default();
    let changed = &dirty.changed_renderables;
    let repeats = changed
        .iter()
        .filter(|entity| stats.previous.contains(*entity))
        .count();
    let frame = Frame {
        entries: count(changed.len()),
        repeats: count(repeats),
        echoes: echoes.map_or(0, |echoes| count(echoes.len())),
        times,
    };
    stats.previous.clone_from(changed);
    stats.frames.push(frame);
    if stats.frames.len() >= every {
        stats.flush(&mut check);
    }
}

fn count(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

impl MarkOrderStats {
    fn flush(&mut self, check: &mut MarkOrderCheck) {
        let frames = &self.frames;
        let total = check.take_window();
        let sum = |f: fn(&Frame) -> u32| frames.iter().map(|x| u64::from(f(x))).sum::<u64>();
        let mut line = format!(
            "material mark order stats: mode={:?} frames={} entries={} repeats={} echoes={} \
             max_entries={} max_repeats={} check_compared={} check_unchanged={} \
             check_mismatches={} check_reordered={} check_gone={} check_new={}",
            mark_order::mark_order(),
            frames.len(),
            sum(|f| f.entries),
            sum(|f| f.repeats),
            sum(|f| f.echoes),
            frames.iter().map(|f| f.entries).max().unwrap_or(0),
            frames.iter().map(|f| f.repeats).max().unwrap_or(0),
            total.compared,
            total.unchanged,
            total.mismatches,
            total.reordered,
            total.gone,
            total.new,
        );
        for (slot, name) in SLOT_NAMES.iter().enumerate() {
            let mut times: Vec<u32> = frames.iter().map(|f| f.times[slot]).collect();
            let mean = if times.is_empty() {
                0.0
            } else {
                times.iter().map(|v| f64::from(*v)).sum::<f64>() / times.len() as f64
            };
            let max = times.iter().copied().max().unwrap_or(0);
            let p95 = percentile(&mut times, 95);
            line.push_str(&format!(
                " {name}_us_mean={mean:.1} {name}_us_p95={p95} {name}_us_max={max}"
            ));
        }
        info!("{line}");
        self.frames.clear();
    }
}
