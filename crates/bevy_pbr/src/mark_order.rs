//! Order of `mark_meshes_as_changed_if_their_materials_changed` and
//! `check_entities_needing_specialization`.
//!
//! When a mesh's `MeshMaterial3d<M>` or its material asset changes, the mark
//! system sets the change tick of its `Mesh3d`, so that the mesh is
//! re-extracted. The check system collects every entity whose `Mesh3d` or
//! `MeshMaterial3d<M>` (or their assets) changed into
//! `DirtySpecializations::changed_renderables`, which makes specialization
//! and queuing (main pass, prepass, shadows) redo the entity. Upstream, both
//! systems had no order. When the check runs first, it already sees the
//! material change, and in the next frame sees the `Mesh3d` tick the mark
//! system set afterwards: the entity is marked dirty a second time without
//! any change (an *echo*). Running the mark system first removes the echo,
//! because the check then sees both changes in the same frame. Every other
//! write to `Mesh3d` is still seen, the mark only no longer echoes itself.
//!
//! Environment switch `BEVY_MATERIAL_MARK_ORDER`, read once:
//! - `0`/`off`/`false`: the old, unordered systems.
//! - `check`: mark before check, and in addition every entity the mark
//!   system touched in the previous frame and that is not dirty now is added
//!   back as an echo, which reproduces the old path at its worst. The phase
//!   placement (batch set key, bin key, phase type) of each echo in every
//!   binned phase (opaque, alpha mask, prepass, deferred, shadow) is taken
//!   before queuing and compared afterwards. A placement is the batch set
//!   key, the bin key, the phase type and the position of the instance in its
//!   bin. A different key is a mismatch and is reported as an error. The same
//!   key at another position is counted as reordered: this is the move within
//!   the bin that the old path makes on every echo (`swap_remove`, then
//!   append), and that the new order no longer makes. Unbatchable and
//!   non-mesh items have no position, their bins are hash maps.
//! - anything else: mark before check.

use core::hash::{BuildHasher, Hash, Hasher};
use core::marker::PhantomData;
use std::sync::OnceLock;

use bevy_app::App;
use bevy_asset::prelude::AssetChanged;
use bevy_core_pipeline::core_3d::{AlphaMask3d, Opaque3d};
use bevy_core_pipeline::deferred::{AlphaMask3dDeferred, Opaque3dDeferred};
use bevy_core_pipeline::prepass::{AlphaMask3dPrepass, Opaque3dPrepass};
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::prelude::*;
use bevy_ecs::system::SystemParam;
use bevy_log::info;
use bevy_mesh::Mesh3d;
use bevy_platform::collections::{HashMap, HashSet};
use bevy_platform::hash::FixedHasher;
use bevy_render::camera::DirtySpecializationSystems;
use bevy_render::render_phase::{BinnedPhaseItem, BinnedRenderPhase, ViewBinnedRenderPhases};
use bevy_render::sync_world::{MainEntity, MainEntityHashSet};
use bevy_render::view::RetainedViewEntity;
use bevy_render::{Extract, ExtractSchedule, Render, RenderApp, RenderSystems};

use crate::mark_order_stats::record_mark_order_stats;

use crate::{EntitiesNeedingSpecialization, Material, MeshMaterial3d, Shadow};

/// Order of the mark and check systems, from the environment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MarkOrder {
    /// No order, as upstream.
    Off,
    /// Mark before check.
    On,
    /// Mark before check, echoes re-added and compared.
    Check,
}

impl MarkOrder {
    /// Parses the value of `BEVY_MATERIAL_MARK_ORDER`.
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("0") | Some("off") | Some("false") => MarkOrder::Off,
            Some("check") => MarkOrder::Check,
            _ => MarkOrder::On,
        }
    }
}

/// The order chosen by the environment.
pub(crate) fn mark_order() -> MarkOrder {
    static ORDER: OnceLock<MarkOrder> = OnceLock::new();
    *ORDER.get_or_init(|| {
        let order = MarkOrder::parse(std::env::var("BEVY_MATERIAL_MARK_ORDER").ok().as_deref());
        if order != MarkOrder::On {
            info!("material mark order: mode={order:?}");
        }
        order
    })
}

/// Main world, check mode: entities the mark system touched in the last
/// frame, and the echoes added in this frame.
#[derive(Resource)]
pub(crate) struct MarkEchoes<M> {
    last: Vec<Entity>,
    echoes: Vec<Entity>,
    _marker: PhantomData<M>,
}

impl<M> Default for MarkEchoes<M> {
    fn default() -> Self {
        Self {
            last: Vec::new(),
            echoes: Vec::new(),
            _marker: PhantomData,
        }
    }
}

/// Check mode, after `check_entities_needing_specialization`: adds the echoes
/// the old order would have produced.
pub(crate) fn add_mark_echoes<M: Material>(
    marked: Query<Entity, Or<(Changed<MeshMaterial3d<M>>, AssetChanged<MeshMaterial3d<M>>)>>,
    alive: Query<(), (With<Mesh3d>, With<MeshMaterial3d<M>>)>,
    mut echoes: ResMut<MarkEchoes<M>>,
    mut needs: ResMut<EntitiesNeedingSpecialization<M>>,
) {
    let echoes = &mut *echoes;
    echoes.echoes.clear();
    let dirty: HashSet<Entity, FixedHasher> = needs.changed.iter().copied().collect();
    for entity in echoes.last.drain(..) {
        if !dirty.contains(&entity) && alive.contains(entity) {
            echoes.echoes.push(entity);
        }
    }
    needs.changed.extend(echoes.echoes.iter().copied());
    echoes.last.extend(marked.iter());
}

/// Render world, check mode: echoes of this frame, over all materials.
#[derive(Resource, Default, Deref, DerefMut)]
pub(crate) struct MarkOrderEchoes(MainEntityHashSet);

pub(crate) fn clear_mark_order_echoes(mut echoes: ResMut<MarkOrderEchoes>) {
    echoes.clear();
}

pub(crate) fn extract_mark_echoes<M: Material>(
    main: Extract<Res<MarkEchoes<M>>>,
    mut echoes: ResMut<MarkOrderEchoes>,
) {
    echoes.extend(main.echoes.iter().map(|entity| MainEntity::from(*entity)));
}

/// Registers the render systems of the check mode, once for all materials.
pub(crate) fn add_check_render_systems(app: &mut App) {
    let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
        return;
    };
    render_app
        .init_resource::<MarkOrderEchoes>()
        .add_systems(
            ExtractSchedule,
            clear_mark_order_echoes.in_set(DirtySpecializationSystems::Clear),
        )
        .add_systems(
            Render,
            (
                snapshot_echo_placements.in_set(RenderSystems::Specialize),
                compare_echo_placements
                    .in_set(RenderSystems::PhaseSort)
                    .before(record_mark_order_stats),
            ),
        );
}

/// Results of the comparison.
#[derive(Clone, Copy, Default)]
pub(crate) struct CheckCounts {
    pub(crate) compared: u64,
    pub(crate) unchanged: u64,
    pub(crate) mismatches: u64,
    pub(crate) reordered: u64,
    pub(crate) gone: u64,
    pub(crate) new: u64,
}

impl CheckCounts {
    fn add(&mut self, other: &CheckCounts) {
        self.compared += other.compared;
        self.unchanged += other.unchanged;
        self.mismatches += other.mismatches;
        self.reordered += other.reordered;
        self.gone += other.gone;
        self.new += other.new;
    }
}

type PlacementKey = (u8, RetainedViewEntity, MainEntity);

/// Placement of a queued entity in a binned phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Placement {
    /// Hash of batch set key, bin key and phase type.
    pub(crate) key: u64,
    /// Position of the instance in its bin, if the bin keeps an order.
    pub(crate) position: Option<u32>,
}

/// Render world: placements of the echoes before queuing and the counts.
#[derive(Resource, Default)]
pub(crate) struct MarkOrderCheck {
    before: HashMap<PlacementKey, Placement, FixedHasher>,
    pub(crate) frame: CheckCounts,
    window: CheckCounts,
}

impl MarkOrderCheck {
    /// Moves the frame counts into the window.
    pub(crate) fn take_frame(&mut self) {
        self.window.add(&self.frame);
        self.frame = CheckCounts::default();
    }

    /// Returns and resets the window, including the current frame.
    pub(crate) fn take_window(&mut self) -> CheckCounts {
        self.take_frame();
        core::mem::take(&mut self.window)
    }

    /// Compares one placement after queuing with the one before.
    fn compare(&mut self, key: PlacementKey, after: Option<Placement>) {
        let before = self.before.remove(&key);
        record(&mut self.frame, before, after);
    }
}

/// Counts one placement pair.
pub(crate) fn record(
    counts: &mut CheckCounts,
    before: Option<Placement>,
    after: Option<Placement>,
) {
    match (before, after) {
        (Some(a), Some(b)) => {
            counts.compared += 1;
            if a.key != b.key {
                counts.mismatches += 1;
            } else if a.position != b.position {
                counts.reordered += 1;
            } else {
                counts.unchanged += 1;
            }
        }
        (Some(_), None) => counts.gone += 1,
        (None, Some(_)) => counts.new += 1,
        (None, None) => {}
    }
}

/// All binned phases that queue material meshes.
#[derive(SystemParam)]
pub(crate) struct BinnedPhases<'w> {
    opaque: Option<Res<'w, ViewBinnedRenderPhases<Opaque3d>>>,
    alpha_mask: Option<Res<'w, ViewBinnedRenderPhases<AlphaMask3d>>>,
    opaque_prepass: Option<Res<'w, ViewBinnedRenderPhases<Opaque3dPrepass>>>,
    alpha_mask_prepass: Option<Res<'w, ViewBinnedRenderPhases<AlphaMask3dPrepass>>>,
    opaque_deferred: Option<Res<'w, ViewBinnedRenderPhases<Opaque3dDeferred>>>,
    alpha_mask_deferred: Option<Res<'w, ViewBinnedRenderPhases<AlphaMask3dDeferred>>>,
    shadow: Option<Res<'w, ViewBinnedRenderPhases<Shadow>>>,
}

impl BinnedPhases<'_> {
    /// Calls `f` for every echo in every view of every phase.
    fn visit(
        &self,
        echoes: &MainEntityHashSet,
        f: &mut impl FnMut(PlacementKey, Option<Placement>),
    ) {
        visit_phase(0, self.opaque.as_deref(), echoes, f);
        visit_phase(1, self.alpha_mask.as_deref(), echoes, f);
        visit_phase(2, self.opaque_prepass.as_deref(), echoes, f);
        visit_phase(3, self.alpha_mask_prepass.as_deref(), echoes, f);
        visit_phase(4, self.opaque_deferred.as_deref(), echoes, f);
        visit_phase(5, self.alpha_mask_deferred.as_deref(), echoes, f);
        visit_phase(6, self.shadow.as_deref(), echoes, f);
    }
}

fn visit_phase<BPI: BinnedPhaseItem>(
    kind: u8,
    phases: Option<&ViewBinnedRenderPhases<BPI>>,
    echoes: &MainEntityHashSet,
    f: &mut impl FnMut(PlacementKey, Option<Placement>),
) {
    let Some(phases) = phases else {
        return;
    };
    for (view, phase) in phases.iter() {
        for entity in echoes {
            f((kind, *view, *entity), placement(phase, entity));
        }
    }
}

/// Placement of an entity, `None` if it isn't queued.
pub(crate) fn placement<BPI: BinnedPhaseItem>(
    phase: &BinnedRenderPhase<BPI>,
    entity: &MainEntity,
) -> Option<Placement> {
    let cached = phase.cached_entity(entity)?;
    let mut hasher = FixedHasher.build_hasher();
    match &cached.cached_bin_key {
        Some(key) => {
            1u8.hash(&mut hasher);
            key.batch_set_key.hash(&mut hasher);
            key.bin_key.hash(&mut hasher);
            core::mem::discriminant(&key.phase_type).hash(&mut hasher);
        }
        None => 0u8.hash(&mut hasher),
    }
    Some(Placement {
        key: hasher.finish(),
        position: phase.instance_position(entity),
    })
}

/// Check mode, before queuing: remembers the placement of every echo.
pub(crate) fn snapshot_echo_placements(
    echoes: Res<MarkOrderEchoes>,
    phases: BinnedPhases,
    mut check: ResMut<MarkOrderCheck>,
) {
    check.before.clear();
    let before = &mut check.before;
    phases.visit(&echoes, &mut |key, placement| {
        if let Some(placement) = placement {
            before.insert(key, placement);
        }
    });
}

/// Check mode, after queuing: compares the placement of every echo.
pub(crate) fn compare_echo_placements(
    echoes: Res<MarkOrderEchoes>,
    phases: BinnedPhases,
    mut check: ResMut<MarkOrderCheck>,
) {
    phases.visit(&echoes, &mut |key, placement| check.compare(key, placement));
    // Views that disappeared during queuing.
    let gone = check.before.len() as u64;
    check.frame.gone += gone;
    check.before.clear();
}

#[cfg(test)]
#[path = "mark_order_tests.rs"]
mod tests;
