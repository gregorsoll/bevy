//! Skipping unchanged entities in `queue_material_meshes`.
//!
//! `queue_material_meshes` removes every entity listed in
//! [`DirtySpecializations::changed_renderables`] from the phases and bins it
//! again. An entity lands there whenever its mesh or material component or
//! asset changed, for example when a material asset is mutated every frame to
//! animate it. Most of these entities end up in exactly the same bin with the
//! same input uniform index as before.
//!
//! With the skip enabled, such an entity is not removed up front. When the
//! queue loop reaches it, its binned placement (phase, batch set key, bin key,
//! phase type and input uniform index) is computed exactly like the binning
//! code does it. If the opaque or alpha mask phase already holds the entity
//! with that placement, the entity stays where it is. Otherwise it is removed
//! from all phases and queued the old way. Sorted phases (transmissive,
//! transparent) always take the old way, because their items store the mesh
//! center at queue time.
//!
//! The resulting phases contain the same bins, entities and input uniform
//! indices as with the old path. Bins and batch sets are sorted by key before
//! batching, so their order is the same too. Only the order of entities inside
//! one bin, which Bevy leaves unspecified, can differ.
//!
//! Environment switch `BEVY_MATERIAL_QUEUE_SKIP`, read once:
//! - `0`/`off`/`false`: old path.
//! - `check`: old path, but every candidate's placement is computed before
//!   its removal and compared with what the old path produced afterwards.
//!   Wrong skip decisions are counted as mismatches.
//! - anything else or unset: skip enabled.
//!
//! The counters are part of the `BEVY_MATERIAL_SPECIALIZE_STATS` output.
//!
//! [`DirtySpecializations::changed_renderables`]: bevy_render::camera::DirtySpecializations

use std::sync::OnceLock;

use bevy_core_pipeline::core_3d::{AlphaMask3d, Opaque3d, Opaque3dBatchSetKey, Opaque3dBinKey};
use bevy_core_pipeline::prepass::{OpaqueNoLightmap3dBatchSetKey, OpaqueNoLightmap3dBinKey};
use bevy_log::info;
use bevy_render::batching::gpu_preprocessing::GpuPreprocessingSupport;
use bevy_render::mesh::allocator::MeshSlabs;
use bevy_render::render_phase::{BinnedRenderPhase, BinnedRenderPhaseType, CachedBinnedEntity};
use bevy_render::render_resource::CachedRenderPipelineId;
use bevy_render::sync_world::MainEntity;

use bevy_material::{OpaqueRendererMethod, RenderPhaseType};

use crate::{
    AlphaMode, MainPassAlphaMaskDrawFunction, MainPassOpaqueDrawFunction, PreparedMaterial,
    RenderMeshQueueData,
};

/// How the skip behaves, from the environment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SkipMode {
    /// Re-queue every dirty entity.
    Off,
    /// Leave entities whose placement didn't change in their bins.
    On,
    /// Re-queue every dirty entity and verify the skip decisions.
    Check,
}

impl SkipMode {
    /// Parses the value of `BEVY_MATERIAL_QUEUE_SKIP`.
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("0") | Some("off") | Some("false") => SkipMode::Off,
            Some("check") => SkipMode::Check,
            _ => SkipMode::On,
        }
    }
}

/// The skip mode chosen by the environment.
pub(crate) fn skip_mode() -> SkipMode {
    static MODE: OnceLock<SkipMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = SkipMode::parse(std::env::var("BEVY_MATERIAL_QUEUE_SKIP").ok().as_deref());
        if mode != SkipMode::On {
            info!("material queue skip: mode={mode:?}");
        }
        mode
    })
}

/// Where the binning code of `queue_material_meshes` would put an entity.
pub(crate) enum Placement {
    /// Opaque phase, binned or (deferred) cached without a bin.
    Opaque(CachedBinnedEntity<Opaque3d>),
    /// Alpha mask phase, binned or (deferred) cached without a bin.
    AlphaMask(CachedBinnedEntity<AlphaMask3d>),
    /// A sorted phase, or the entity isn't queued at all: no skip.
    Other,
}

/// Everything the binning code reads for one entity.
pub(crate) struct PlacementInput<'a> {
    pub(crate) pipeline_id: CachedRenderPipelineId,
    pub(crate) material: &'a PreparedMaterial,
    pub(crate) mesh_instance: &'a RenderMeshQueueData<'a>,
    pub(crate) mesh_slabs: MeshSlabs,
    pub(crate) has_transmission: bool,
    pub(crate) gpu_preprocessing_support: &'a GpuPreprocessingSupport,
}

/// Computes the placement exactly as the binning code in
/// `queue_material_meshes` does for the opaque and alpha mask phases.
pub(crate) fn placement(
    input: &PlacementInput,
    opaque_phase: &BinnedRenderPhase<Opaque3d>,
    alpha_mask_phase: &BinnedRenderPhase<AlphaMask3d>,
) -> Placement {
    let properties = &input.material.properties;
    let render_phase_type = if !input.has_transmission {
        match properties.alpha_mode {
            AlphaMode::Blend | AlphaMode::Premultiplied | AlphaMode::Add | AlphaMode::Multiply => {
                RenderPhaseType::Transparent
            }
            AlphaMode::Opaque | AlphaMode::AlphaToCoverage => RenderPhaseType::Opaque,
            AlphaMode::Mask(_) => RenderPhaseType::AlphaMask,
        }
    } else {
        properties.render_phase_type
    };
    let deferred = properties.render_method == OpaqueRendererMethod::Deferred;
    let mesh_instance = input.mesh_instance;
    let phase_type = BinnedRenderPhaseType::mesh(
        mesh_instance.should_batch(),
        input.gpu_preprocessing_support,
    );
    match render_phase_type {
        RenderPhaseType::Opaque if deferred => Placement::Opaque(unbinned()),
        RenderPhaseType::Opaque => {
            let Some(draw_function) = properties.get_draw_function(MainPassOpaqueDrawFunction)
            else {
                return Placement::Other;
            };
            let batch_set_key = Opaque3dBatchSetKey {
                pipeline: input.pipeline_id,
                draw_function,
                material_bind_group_index: Some(input.material.binding.group.0),
                slabs: input.mesh_slabs,
                lightmap_slab: mesh_instance
                    .shared
                    .lightmap_slab_index()
                    .map(|index| *index),
            };
            let bin_key = Opaque3dBinKey {
                asset_id: mesh_instance.mesh_asset_id().into(),
            };
            Placement::Opaque(opaque_phase.expected_cached_entity(
                batch_set_key,
                bin_key,
                mesh_instance.current_uniform_index,
                phase_type,
            ))
        }
        RenderPhaseType::AlphaMask if deferred => Placement::AlphaMask(unbinned()),
        RenderPhaseType::AlphaMask => {
            let Some(draw_function) = properties.get_draw_function(MainPassAlphaMaskDrawFunction)
            else {
                return Placement::Other;
            };
            let batch_set_key = OpaqueNoLightmap3dBatchSetKey {
                draw_function,
                pipeline: input.pipeline_id,
                material_bind_group_index: Some(input.material.binding.group.0),
                slabs: input.mesh_slabs,
            };
            let bin_key = OpaqueNoLightmap3dBinKey {
                asset_id: mesh_instance.mesh_asset_id().into(),
            };
            Placement::AlphaMask(alpha_mask_phase.expected_cached_entity(
                batch_set_key,
                bin_key,
                mesh_instance.current_uniform_index,
                phase_type,
            ))
        }
        RenderPhaseType::Transmissive | RenderPhaseType::Transparent => Placement::Other,
    }
}

/// The cache entry `update_cache(entity, None)` leaves for deferred meshes.
fn unbinned<BPI: bevy_render::render_phase::BinnedPhaseItem>() -> CachedBinnedEntity<BPI> {
    CachedBinnedEntity {
        cached_bin_key: None,
        input_uniform_index: Default::default(),
    }
}

/// True if the phases already hold `main_entity` exactly at `placement`.
pub(crate) fn already_placed(
    placement: &Placement,
    main_entity: MainEntity,
    opaque_phase: &BinnedRenderPhase<Opaque3d>,
    alpha_mask_phase: &BinnedRenderPhase<AlphaMask3d>,
) -> bool {
    match placement {
        Placement::Opaque(expected) => {
            opaque_phase.is_cached_as(main_entity, expected)
                && alpha_mask_phase.cached_entity(main_entity).is_none()
        }
        Placement::AlphaMask(expected) => {
            alpha_mask_phase.is_cached_as(main_entity, expected)
                && opaque_phase.cached_entity(main_entity).is_none()
        }
        Placement::Other => false,
    }
}

/// What the opaque and alpha mask phases held for one entity before the old
/// path removed it, recorded in check mode.
pub struct CheckSnapshot {
    pub(crate) opaque: Option<CachedBinnedEntity<Opaque3d>>,
    pub(crate) alpha_mask: Option<CachedBinnedEntity<AlphaMask3d>>,
    /// Whether the skip would have left the entity in place.
    pub(crate) would_skip: bool,
}

impl CheckSnapshot {
    /// Records the state of `main_entity` before its removal.
    pub(crate) fn take(
        main_entity: MainEntity,
        opaque_phase: &BinnedRenderPhase<Opaque3d>,
        alpha_mask_phase: &BinnedRenderPhase<AlphaMask3d>,
    ) -> Self {
        CheckSnapshot {
            opaque: opaque_phase.cached_entity(main_entity).cloned(),
            alpha_mask: alpha_mask_phase.cached_entity(main_entity).cloned(),
            would_skip: false,
        }
    }

    /// True if the old path left the binned phases as they were.
    pub(crate) fn unchanged_after(
        &self,
        main_entity: MainEntity,
        opaque_phase: &BinnedRenderPhase<Opaque3d>,
        alpha_mask_phase: &BinnedRenderPhase<AlphaMask3d>,
    ) -> bool {
        opaque_phase.cached_entity(main_entity) == self.opaque.as_ref()
            && alpha_mask_phase.cached_entity(main_entity) == self.alpha_mask.as_ref()
    }
}

/// Skip counters of one frame.
#[derive(Default, Clone, Copy)]
pub(crate) struct SkipCounts {
    /// Dirty entities whose removal was postponed (on) or recorded (check).
    pub(crate) candidates: u32,
    /// Entities left in place (on) or that would have been (check).
    pub(crate) skipped: u32,
    /// Check: candidates the old path re-queued into the same placement.
    pub(crate) unchanged: u32,
    /// Check: skip decisions that disagree with the old path's result.
    pub(crate) mismatches: u32,
}

#[cfg(test)]
mod tests {
    use super::SkipMode;

    #[test]
    fn parse_mode() {
        assert_eq!(SkipMode::parse(None), SkipMode::On);
        assert_eq!(SkipMode::parse(Some("1")), SkipMode::On);
        assert_eq!(SkipMode::parse(Some("0")), SkipMode::Off);
        assert_eq!(SkipMode::parse(Some(" off ")), SkipMode::Off);
        assert_eq!(SkipMode::parse(Some("false")), SkipMode::Off);
        assert_eq!(SkipMode::parse(Some("check")), SkipMode::Check);
    }
}
