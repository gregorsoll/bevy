//! Per-frame memoization of material pipeline specialization.
//!
//! [`specialize_material_meshes`](crate::material) calls the material's
//! `base_specialize` once per work item. Many work items in one frame share
//! the same material type, mesh pipeline key, material key and vertex buffer
//! layout. The default `base_specialize` clones the [`MeshPipeline`] and goes
//! through [`SpecializedMeshPipelines`] every time, whose cache is keyed by
//! exactly that `(layout, ErasedMaterialPipelineKey)` pair. Remembering the
//! successful result for a pair within one frame therefore returns the same
//! [`CachedRenderPipelineId`] as calling `base_specialize` again. Errors are
//! never remembered, so failing items are retried as before.
//!
//! Environment switches, read once:
//! - `BEVY_MATERIAL_SPECIALIZE_MEMO`: `0`/`off` disables the memo (old path),
//!   `check` keeps the memo but also calls `base_specialize` on every hit and
//!   reports any differing pipeline id. Default: on.
//! - `BEVY_MATERIAL_SPECIALIZE_STATS=<frames>`: logs work item counts, distinct
//!   keys and system time every `<frames>` frames. Default: off.
//!
//! [`MeshPipeline`]: crate::MeshPipeline
//! [`SpecializedMeshPipelines`]: bevy_render::render_resource::SpecializedMeshPipelines

use std::sync::{Mutex, OnceLock};

use bevy_log::{error, info};
use bevy_material::key::ErasedMaterialPipelineKey;
use bevy_mesh::MeshVertexBufferLayoutRef;
use bevy_platform::collections::{HashMap, HashSet};
use bevy_platform::hash::FixedHasher;
use bevy_platform::time::Instant;
use bevy_render::render_resource::CachedRenderPipelineId;

use crate::queue_skip::SkipCounts;

/// How the memo behaves, from the environment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemoMode {
    /// Call `base_specialize` for every work item.
    Off,
    /// Reuse results within a frame.
    On,
    /// Reuse results, but also recompute every hit and compare.
    Check,
}

impl MemoMode {
    /// Parses the value of `BEVY_MATERIAL_SPECIALIZE_MEMO`.
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("0") | Some("off") | Some("false") => MemoMode::Off,
            Some("check") => MemoMode::Check,
            _ => MemoMode::On,
        }
    }
}

struct Settings {
    mode: MemoMode,
    stats_every: u32,
}

fn settings() -> &'static Settings {
    static SETTINGS: OnceLock<Settings> = OnceLock::new();
    SETTINGS.get_or_init(|| {
        let mode = MemoMode::parse(
            std::env::var("BEVY_MATERIAL_SPECIALIZE_MEMO")
                .ok()
                .as_deref(),
        );
        let stats_every = std::env::var("BEVY_MATERIAL_SPECIALIZE_STATS")
            .ok()
            .and_then(|value| value.trim().parse().ok())
            .unwrap_or(0);
        if mode != MemoMode::On || stats_every > 0 {
            info!("material specialization memo: mode={mode:?} stats_every={stats_every}");
        }
        Settings { mode, stats_every }
    })
}

/// The memo mode chosen by the environment.
pub(crate) fn memo_mode() -> MemoMode {
    settings().mode
}

/// Full key of one `base_specialize` call. The material type is part of
/// [`ErasedMaterialPipelineKey`].
pub(crate) type MemoKey = (ErasedMaterialPipelineKey, MeshVertexBufferLayoutRef);

/// Results of one frame, cleared at the start of every frame.
#[derive(Default)]
pub(crate) struct FrameMemo {
    entries: HashMap<MemoKey, CachedRenderPipelineId, FixedHasher>,
}

impl FrameMemo {
    /// Forgets the previous frame.
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    /// Returns the remembered pipeline for `key`, if any.
    pub(crate) fn get(&self, key: &MemoKey) -> Option<CachedRenderPipelineId> {
        self.entries.get(key).copied()
    }

    /// Remembers a successful specialization.
    pub(crate) fn insert(&mut self, key: MemoKey, id: CachedRenderPipelineId) {
        self.entries.insert(key, id);
    }

    /// Number of distinct keys remembered this frame.
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Counters of one frame of `specialize_material_meshes`.
#[derive(Default, Clone, Copy)]
pub(crate) struct SpecializeFrame {
    pub(crate) items: u32,
    pub(crate) distinct: u32,
    pub(crate) base_calls: u32,
    pub(crate) mismatches: u32,
    pub(crate) micros: u32,
}

/// Counters of one frame of `queue_material_meshes`.
#[derive(Default, Clone, Copy)]
pub(crate) struct QueueFrame {
    pub(crate) items: u32,
    pub(crate) distinct_pipelines: u32,
    pub(crate) micros: u32,
    pub(crate) skip: SkipCounts,
}

/// Rolling statistics, logged every `BEVY_MATERIAL_SPECIALIZE_STATS` frames.
#[derive(Default)]
pub(crate) struct SpecializeStats {
    specialize: Vec<SpecializeFrame>,
}

/// Queue frames, handed over from `queue_material_meshes`, a separate system.
static QUEUE_FRAMES: Mutex<Vec<QueueFrame>> = Mutex::new(Vec::new());

/// Records one frame of `queue_material_meshes`.
pub(crate) fn push_queue(frame: QueueFrame) {
    if let Ok(mut frames) = QUEUE_FRAMES.lock() {
        frames.push(frame);
    }
}

/// True when statistics are requested.
pub(crate) fn stats_enabled() -> bool {
    settings().stats_every > 0
}

/// Start time for the statistics, `None` without statistics.
pub(crate) fn stats_start() -> Option<Instant> {
    stats_enabled().then(Instant::now)
}

/// Microseconds since `start`, saturated.
pub(crate) fn micros_since(start: Instant) -> u32 {
    u32::try_from(start.elapsed().as_micros()).unwrap_or(u32::MAX)
}

/// Collects distinct pipeline ids of one queue frame.
#[derive(Default)]
pub struct QueueCounter {
    items: u32,
    pipelines: HashSet<CachedRenderPipelineId, FixedHasher>,
    /// Counters of the queue skip, see [`crate::queue_skip`].
    pub(crate) skip: SkipCounts,
}

impl QueueCounter {
    /// Counts one queued mesh with its pipeline.
    pub(crate) fn count(&mut self, pipeline: CachedRenderPipelineId) {
        self.items += 1;
        self.pipelines.insert(pipeline);
    }

    /// Hands the frame over to the statistics and resets the counter.
    pub(crate) fn finish(&mut self, start: Instant) {
        let micros = micros_since(start);
        self.report_mismatches();
        push_queue(QueueFrame {
            items: self.items,
            distinct_pipelines: u32::try_from(self.pipelines.len()).unwrap_or(u32::MAX),
            micros,
            skip: self.skip,
        });
        self.items = 0;
        self.pipelines.clear();
        self.skip = SkipCounts::default();
    }

    /// Logs wrong skip decisions of this frame (check mode) and resets the
    /// skip counters when no statistics are collected.
    pub(crate) fn report_mismatches(&mut self) {
        if self.skip.mismatches > 0 {
            error!(
                "material queue skip: {} skip decisions differ from the old path in one frame",
                self.skip.mismatches
            );
        }
        if !stats_enabled() {
            self.skip = SkipCounts::default();
        }
    }
}

impl SpecializeStats {
    /// Records one frame of `specialize_material_meshes`.
    pub(crate) fn push_specialize(&mut self, frame: SpecializeFrame) {
        if frame.mismatches > 0 {
            error!(
                "material specialization memo: {} pipeline id mismatches in one frame",
                frame.mismatches
            );
        }
        self.specialize.push(frame);
        let every = settings().stats_every as usize;
        if every > 0 && self.specialize.len() >= every {
            self.flush();
        }
    }

    fn flush(&mut self) {
        let mode = settings().mode;
        let queue: Vec<QueueFrame> = QUEUE_FRAMES
            .lock()
            .map(|mut frames| core::mem::take(&mut *frames))
            .unwrap_or_default();
        let s = &self.specialize;
        let busy: Vec<&SpecializeFrame> = s.iter().filter(|f| f.items > 0).collect();
        let sum = |f: fn(&SpecializeFrame) -> u32| s.iter().map(|x| u64::from(f(x))).sum::<u64>();
        let mut times: Vec<u32> = s.iter().map(|f| f.micros).collect();
        let mut q_times: Vec<u32> = queue.iter().map(|f| f.micros).collect();
        let q_items: u64 = queue.iter().map(|f| u64::from(f.items)).sum();
        let q_distinct: u64 = queue.iter().map(|f| u64::from(f.distinct_pipelines)).sum();
        let q_max = queue.iter().map(|f| f.items).max().unwrap_or(0);
        let q_skip =
            |f: fn(&SkipCounts) -> u32| queue.iter().map(|x| u64::from(f(&x.skip))).sum::<u64>();
        let q_skip_max = queue.iter().map(|f| f.skip.skipped).max().unwrap_or(0);
        let max_items = s.iter().map(|f| f.items).max().unwrap_or(0);
        let max_distinct = s.iter().map(|f| f.distinct).max().unwrap_or(0);
        info!(
            "material specialization stats: mode={:?} frames={} busy_frames={} items={} \
             distinct={} base_calls={} mismatches={} max_items={} max_distinct={} \
             us_mean={:.1} us_p95={} us_max={} queue_items={} queue_distinct_pipelines={} \
             queue_max_items={} queue_us_mean={:.1} queue_us_p95={} queue_us_max={} \
             skip_mode={:?} skip_candidates={} skip_skipped={} skip_max_skipped={} \
             skip_unchanged={} skip_mismatches={}",
            mode,
            s.len(),
            busy.len(),
            sum(|f| f.items),
            sum(|f| f.distinct),
            sum(|f| f.base_calls),
            sum(|f| f.mismatches),
            max_items,
            max_distinct,
            mean(&times),
            percentile(&mut times, 95),
            times.iter().copied().max().unwrap_or(0),
            q_items,
            q_distinct,
            q_max,
            mean(&q_times),
            percentile(&mut q_times, 95),
            q_times.iter().copied().max().unwrap_or(0),
            crate::queue_skip::skip_mode(),
            q_skip(|c| c.candidates),
            q_skip(|c| c.skipped),
            q_skip_max,
            q_skip(|c| c.unchanged),
            q_skip(|c| c.mismatches),
        );
        self.specialize.clear();
    }
}

fn mean(values: &[u32]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().map(|v| f64::from(*v)).sum::<f64>() / values.len() as f64
}

/// Nearest-rank percentile; sorts `values`.
pub(crate) fn percentile(values: &mut [u32], pct: usize) -> u32 {
    if values.is_empty() {
        return 0;
    }
    values.sort_unstable();
    let rank = (values.len() * pct).div_ceil(100).max(1);
    values[rank - 1]
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_material::key::{ErasedMaterialKey, ErasedMeshPipelineKey};
    use bevy_mesh::{
        MeshAttributeCompressionFlags, MeshVertexBufferLayout, MeshVertexBufferLayouts,
        VertexBufferLayout, VertexFormat,
    };
    use core::any::TypeId;
    use wgpu_types::VertexStepMode;

    struct MaterialA;
    struct MaterialB;

    fn layout(
        layouts: &mut MeshVertexBufferLayouts,
        formats: &[VertexFormat],
    ) -> MeshVertexBufferLayoutRef {
        layouts.insert(MeshVertexBufferLayout::new(
            Vec::new(),
            VertexBufferLayout::from_vertex_formats(
                VertexStepMode::Vertex,
                formats.iter().copied(),
            ),
            MeshAttributeCompressionFlags::empty(),
        ))
    }

    fn key<M: 'static>(mesh_bits: u64, material: u32) -> ErasedMaterialPipelineKey {
        ErasedMaterialPipelineKey {
            mesh_key: ErasedMeshPipelineKey::new(mesh_bits),
            material_key: ErasedMaterialKey::new(material),
            type_id: TypeId::of::<M>(),
        }
    }

    #[test]
    fn parse_mode() {
        assert_eq!(MemoMode::parse(None), MemoMode::On);
        assert_eq!(MemoMode::parse(Some("1")), MemoMode::On);
        assert_eq!(MemoMode::parse(Some("0")), MemoMode::Off);
        assert_eq!(MemoMode::parse(Some(" off ")), MemoMode::Off);
        assert_eq!(MemoMode::parse(Some("check")), MemoMode::Check);
    }

    #[test]
    fn memo_hits_only_on_the_full_key() {
        let mut layouts = MeshVertexBufferLayouts::default();
        let pos = layout(&mut layouts, &[VertexFormat::Float32x3]);
        let pos_again = layout(&mut layouts, &[VertexFormat::Float32x3]);
        let pos_uv = layout(
            &mut layouts,
            &[VertexFormat::Float32x3, VertexFormat::Float32x2],
        );

        let mut memo = FrameMemo::default();
        memo.insert(
            (key::<MaterialA>(1, 7), pos.clone()),
            CachedRenderPipelineId::new(3),
        );

        // Same parts, built separately: same pipeline.
        assert_eq!(
            memo.get(&(key::<MaterialA>(1, 7), pos_again)),
            Some(CachedRenderPipelineId::new(3))
        );
        // Any differing part misses.
        assert_eq!(memo.get(&(key::<MaterialB>(1, 7), pos.clone())), None);
        assert_eq!(memo.get(&(key::<MaterialA>(2, 7), pos.clone())), None);
        assert_eq!(memo.get(&(key::<MaterialA>(1, 8), pos.clone())), None);
        assert_eq!(memo.get(&(key::<MaterialA>(1, 7), pos_uv)), None);

        memo.clear();
        assert_eq!(memo.len(), 0);
        assert_eq!(memo.get(&(key::<MaterialA>(1, 7), pos)), None);
    }

    #[test]
    fn nearest_rank_percentile() {
        assert_eq!(percentile(&mut [], 95), 0);
        assert_eq!(percentile(&mut [5], 95), 5);
        let mut values: Vec<u32> = (1..=100).rev().collect();
        assert_eq!(percentile(&mut values, 95), 95);
        assert_eq!(percentile(&mut values, 50), 50);
    }
}
