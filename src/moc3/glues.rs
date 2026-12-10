use crate::{
    Result,
    core::{Vector2, affect_art_mesh_pair},
};

use super::{
    Moc3CountInfo, Moc3DrawableMesh, Moc3Header, Moc3KeyformBindings, Moc3MeshBinding,
    Moc3SectionOffsets,
    parse::{
        invalid_moc3, read_f32_section, read_i32_section, read_u16_section, to_usize,
        validate_count_range,
    },
};

const GLUE_BINDING_INDICES_SLOT: usize = 91;
const GLUE_KEYFORM_BEGIN_INDICES_SLOT: usize = 92;
const GLUE_KEYFORM_COUNTS_SLOT: usize = 93;
const GLUE_ART_MESH_INDICES_A_SLOT: usize = 94;
const GLUE_ART_MESH_INDICES_B_SLOT: usize = 95;
const GLUE_INFO_BEGIN_INDICES_SLOT: usize = 96;
const GLUE_INFO_COUNTS_SLOT: usize = 97;
const GLUE_INFO_WEIGHTS_SLOT: usize = 98;
const GLUE_INFO_POSITION_INDICES_SLOT: usize = 99;
const GLUE_KEYFORM_INTENSITIES_SLOT: usize = 100;

#[derive(Debug, Clone, PartialEq)]
pub struct Moc3Glues {
    binding_indices: Vec<i32>,
    keyform_begin_indices: Vec<i32>,
    keyform_counts: Vec<i32>,
    art_mesh_indices_a: Vec<i32>,
    art_mesh_indices_b: Vec<i32>,
    info_begin_indices: Vec<i32>,
    info_counts: Vec<i32>,
    info_weights: Vec<f32>,
    info_position_indices: Vec<u16>,
    keyform_intensities: Vec<f32>,
}

/// A glue can consume vertices already modified by an earlier glue. Rebuild
/// and replay each affected connected component in the original glue order.
#[derive(Debug, Default, Clone)]
pub(crate) struct Moc3GlueUpdate {
    glue_components: Vec<u16>,
    dirty: Vec<bool>,
}

pub(super) const NO_GLUE_COMPONENT: u16 = u16::MAX;
const NO_GLUE_ROOT: usize = usize::MAX;

impl Moc3GlueUpdate {
    pub(super) fn has_components(&self) -> bool {
        !self.dirty.is_empty()
    }

    pub(super) fn mark_mesh_dirty(&mut self, binding: &Moc3MeshBinding) {
        if binding.glue_component != NO_GLUE_COMPONENT {
            self.dirty[usize::from(binding.glue_component)] = true;
        }
    }

    pub(super) fn mesh_is_dirty(&self, binding: &Moc3MeshBinding) -> bool {
        let component = binding.glue_component;
        component != NO_GLUE_COMPONENT && self.dirty[usize::from(component)]
    }
}

fn glue_root(parents: &mut [usize], mut index: usize) -> usize {
    if parents[index] == NO_GLUE_ROOT {
        parents[index] = index;
    }
    while parents[index] != index {
        let parent = parents[index];
        parents[index] = parents[parent];
        index = parent;
    }
    index
}

impl Moc3Glues {
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        binding_indices: Vec<i32>,
        keyform_begin_indices: Vec<i32>,
        keyform_counts: Vec<i32>,
        art_mesh_indices_a: Vec<i32>,
        art_mesh_indices_b: Vec<i32>,
        info_begin_indices: Vec<i32>,
        info_counts: Vec<i32>,
        info_weights: Vec<f32>,
        info_position_indices: Vec<u16>,
        keyform_intensities: Vec<f32>,
    ) -> Result<Self> {
        let glue_count = binding_indices.len();
        if keyform_begin_indices.len() != glue_count
            || keyform_counts.len() != glue_count
            || art_mesh_indices_a.len() != glue_count
            || art_mesh_indices_b.len() != glue_count
            || info_begin_indices.len() != glue_count
            || info_counts.len() != glue_count
            || info_weights.len() != info_position_indices.len()
        {
            return Err(invalid_moc3("glue metadata lengths do not match"));
        }

        for index in 0..glue_count {
            validate_count_range(
                info_begin_indices[index],
                info_counts[index],
                info_weights.len(),
                index,
                "glue",
                "info",
            )?;
            validate_count_range(
                keyform_begin_indices[index],
                keyform_counts[index],
                keyform_intensities.len(),
                index,
                "glue",
                "keyform",
            )?;
        }

        Ok(Self {
            binding_indices,
            keyform_begin_indices,
            keyform_counts,
            art_mesh_indices_a,
            art_mesh_indices_b,
            info_begin_indices,
            info_counts,
            info_weights,
            info_position_indices,
            keyform_intensities,
        })
    }

    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let header = Moc3Header::parse(bytes)?;
        let offsets = Moc3SectionOffsets::parse(bytes)?;
        let counts = Moc3CountInfo::parse(bytes)?;
        let endianness = header.endianness();
        let glue_count = to_usize(counts.glue(), "glue count")?;
        let glue_info_count = to_usize(counts.glue_info(), "glue info count")?;
        let glue_keyform_count = to_usize(counts.glue_keyforms(), "glue keyform count")?;

        Self::from_parts(
            read_i32_section(
                bytes,
                &offsets,
                GLUE_BINDING_INDICES_SLOT,
                glue_count,
                endianness,
            )?,
            read_i32_section(
                bytes,
                &offsets,
                GLUE_KEYFORM_BEGIN_INDICES_SLOT,
                glue_count,
                endianness,
            )?,
            read_i32_section(
                bytes,
                &offsets,
                GLUE_KEYFORM_COUNTS_SLOT,
                glue_count,
                endianness,
            )?,
            read_i32_section(
                bytes,
                &offsets,
                GLUE_ART_MESH_INDICES_A_SLOT,
                glue_count,
                endianness,
            )?,
            read_i32_section(
                bytes,
                &offsets,
                GLUE_ART_MESH_INDICES_B_SLOT,
                glue_count,
                endianness,
            )?,
            read_i32_section(
                bytes,
                &offsets,
                GLUE_INFO_BEGIN_INDICES_SLOT,
                glue_count,
                endianness,
            )?,
            read_i32_section(
                bytes,
                &offsets,
                GLUE_INFO_COUNTS_SLOT,
                glue_count,
                endianness,
            )?,
            read_f32_section(
                bytes,
                &offsets,
                GLUE_INFO_WEIGHTS_SLOT,
                glue_info_count,
                endianness,
            )?,
            read_u16_section(
                bytes,
                &offsets,
                GLUE_INFO_POSITION_INDICES_SLOT,
                glue_info_count,
                endianness,
            )?,
            read_f32_section(
                bytes,
                &offsets,
                GLUE_KEYFORM_INTENSITIES_SLOT,
                glue_keyform_count,
                endianness,
            )?,
        )
    }

    pub fn len(&self) -> usize {
        self.binding_indices.len()
    }

    pub fn is_empty(&self) -> bool {
        self.binding_indices.is_empty()
    }

    pub(crate) fn update_state(&self, meshes: &mut [Moc3MeshBinding]) -> Moc3GlueUpdate {
        if self.is_empty() {
            return Moc3GlueUpdate::default();
        }

        let mesh_count = meshes.len();
        let mut roots = vec![NO_GLUE_ROOT; mesh_count];
        let endpoints = (0..self.len()).map(|index| {
            let a = self.art_mesh_indices_a[index] as usize;
            let b = self.art_mesh_indices_b[index] as usize;
            (self.info_counts[index] > 0 && a < mesh_count && b < mesh_count).then_some((a, b))
        });
        for (a, b) in endpoints.clone().flatten() {
            let root_a = glue_root(&mut roots, a);
            let root_b = glue_root(&mut roots, b);
            roots[root_b] = root_a;
        }
        let mut component_count = 0;
        for (index, &root) in roots.iter().enumerate() {
            if root == index {
                // Extremely large models can conservatively replay disconnected
                // components together once the compact index space is full.
                let component = component_count.min(usize::from(NO_GLUE_COMPONENT - 1));
                meshes[index].glue_component = component as u16;
                component_count = component + 1;
            }
        }
        for index in 0..meshes.len() {
            if roots[index] != NO_GLUE_ROOT {
                let root = glue_root(&mut roots, index);
                meshes[index].glue_component = meshes[root].glue_component;
            }
        }
        let glue_components = endpoints
            .map(|edge| edge.map_or(NO_GLUE_COMPONENT, |(a, _)| meshes[a].glue_component))
            .collect();
        Moc3GlueUpdate {
            glue_components,
            dirty: vec![false; component_count],
        }
    }

    pub(super) fn mark_dirty_components(
        &self,
        state: &mut Moc3GlueUpdate,
        bindings: &Moc3KeyformBindings,
        values: &[f32],
        previous: Option<&[u32]>,
    ) {
        state.dirty.fill(false);
        for (index, &component) in state.glue_components.iter().enumerate() {
            let dirty = state.dirty.get_mut(usize::from(component));
            if let Some(dirty) = dirty
                && !*dirty
                && bindings.pose_changed(
                    self.binding_indices[index],
                    super::blend_shapes::BlendTarget::Glue(index),
                    values,
                    previous,
                )
            {
                *dirty = true;
            }
        }
    }

    pub(crate) fn apply(
        &self,
        meshes: &mut [Moc3DrawableMesh],
        bindings: &Moc3KeyformBindings,
        parameter_values: &[f32],
    ) -> Option<()> {
        self.apply_with_slots(meshes, bindings, parameter_values, &mut Vec::new(), None)
    }

    pub(crate) fn apply_with_slots(
        &self,
        meshes: &mut [Moc3DrawableMesh],
        bindings: &Moc3KeyformBindings,
        parameter_values: &[f32],
        slots: &mut Vec<super::keyform_bindings::Moc3KeyformSlot>,
        update: Option<&Moc3GlueUpdate>,
    ) -> Option<()> {
        for index in 0..self.len() {
            if update.is_some_and(|state| {
                let component = state.glue_components[index];
                state.dirty.get(usize::from(component)) == Some(&false)
            }) {
                continue;
            }
            let info_count = usize::try_from(*self.info_counts.get(index)?).ok()?;
            if info_count == 0 {
                continue;
            }
            if info_count % 2 != 0 {
                return None;
            }

            let mesh_a = usize::try_from(*self.art_mesh_indices_a.get(index)?).ok()?;
            let mesh_b = usize::try_from(*self.art_mesh_indices_b.get(index)?).ok()?;
            if !meshes.get(mesh_a)?.is_enabled() || !meshes.get(mesh_b)?.is_enabled() {
                continue;
            }
            let intensity = self.interpolate_intensity(index, bindings, parameter_values, slots)?;
            let info_begin = usize::try_from(*self.info_begin_indices.get(index)?).ok()?;
            let info_end = info_begin.checked_add(info_count)?;
            let weights = self.info_weights.get(info_begin..info_end)?;
            let position_indices = self.info_position_indices.get(info_begin..info_end)?;

            apply_glue_to_mesh_pair(meshes, mesh_a, mesh_b, weights, position_indices, intensity)?;
        }

        Some(())
    }

    fn interpolate_intensity(
        &self,
        index: usize,
        bindings: &Moc3KeyformBindings,
        parameter_values: &[f32],
        slots: &mut Vec<super::keyform_bindings::Moc3KeyformSlot>,
    ) -> Option<f32> {
        let keyform_count = usize::try_from(*self.keyform_counts.get(index)?).ok()?;
        bindings.keyform_slots_into(
            *self.binding_indices.get(index)?,
            keyform_count,
            parameter_values,
            slots,
        )?;
        let begin = usize::try_from(*self.keyform_begin_indices.get(index)?).ok()?;
        let mut intensity = 0.0f32;
        bindings
            .blend_shapes
            .append_glue_slots(index, parameter_values, slots)?;
        for slot in slots {
            let keyform_index = slot.index(begin)?;
            intensity += *self.keyform_intensities.get(keyform_index)? * slot.weight;
        }
        Some(intensity)
    }
}

fn apply_glue_to_mesh_pair(
    meshes: &mut [Moc3DrawableMesh],
    mesh_a: usize,
    mesh_b: usize,
    weights: &[f32],
    position_indices: &[u16],
    intensity: f32,
) -> Option<()> {
    if mesh_a == mesh_b {
        return None;
    }

    let (mesh_a, mesh_b) = mutable_pair(meshes, mesh_a, mesh_b)?;
    let vertices_a = mesh_a.vertices_mut();
    let vertices_b = mesh_b.vertices_mut();
    let (pairs, _) = position_indices.as_chunks::<2>();
    let (weights, _) = weights.as_chunks::<2>();

    for (&[index_a, index_b], &[weight_a, weight_b]) in pairs.iter().zip(weights) {
        let vertex_a = vertices_a.get_mut(usize::from(index_a))?;
        let vertex_b = vertices_b.get_mut(usize::from(index_b))?;
        let [ax, ay] = vertex_a.position();
        let [bx, by] = vertex_b.position();
        let (position_a, position_b) = affect_art_mesh_pair(
            Vector2::new(ax, ay),
            Vector2::new(bx, by),
            weight_a,
            weight_b,
            intensity,
        );
        vertex_a.set_position([position_a.x(), position_a.y()]);
        vertex_b.set_position([position_b.x(), position_b.y()]);
    }

    Some(())
}

fn mutable_pair<T>(slice: &mut [T], a: usize, b: usize) -> Option<(&mut T, &mut T)> {
    if a < b {
        let (left, right) = slice.split_at_mut(b);
        Some((left.get_mut(a)?, right.get_mut(0)?))
    } else {
        let (left, right) = slice.split_at_mut(a);
        Some((right.get_mut(0)?, left.get_mut(b)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moc3::Moc3DrawableVertex;

    #[test]
    fn replay_keeps_glue_order_and_leaves_disconnected_components_unchanged() {
        let bytes = std::fs::read("assets/models/Hiyori/Hiyori.moc3").unwrap();
        let bindings = Moc3KeyformBindings::parse(&bytes).unwrap();
        let values = bindings.parameter_default_values();
        let previous: Vec<_> = values.iter().map(|v| v.to_bits()).collect();
        let glues = Moc3Glues::from_parts(
            vec![-1; 3],
            vec![0; 3],
            vec![1; 3],
            vec![0, 3, 1],
            vec![1, 4, 2],
            vec![0, 2, 4],
            vec![2; 3],
            vec![0.25; 6],
            vec![0; 6],
            vec![1.0],
        )
        .unwrap();
        let original: Vec<_> = (0..5)
            .map(|i| {
                Moc3DrawableMesh::from_parts(
                    0,
                    0,
                    1.0,
                    0.0,
                    vec![Moc3DrawableVertex::new([i as f32, 0.0], [0.0; 2])],
                    vec![0; 3],
                    Vec::new(),
                )
            })
            .collect();

        let mut sparse = original.clone();
        glues.apply(&mut sparse, &bindings, values).unwrap();
        let mut full = original;
        full[2].vertices_mut()[0].set_position([7.0, 0.0]);

        let mut mesh_bindings = vec![
            Moc3MeshBinding {
                pose_dirty: false,
                glue_component: NO_GLUE_COMPONENT,
                opacity: 1.0,
                enabled: true,
                band: -1,
                parent: -1,
                render_order: 0,
            };
            full.len()
        ];
        let mut state = glues.update_state(&mut mesh_bindings);
        glues.mark_dirty_components(&mut state, &bindings, values, Some(&previous));
        state.mark_mesh_dirty(&mesh_bindings[2]);
        for ((target, source), binding) in sparse.iter_mut().zip(&full).zip(&mesh_bindings) {
            if state.mesh_is_dirty(binding) {
                *target = source.clone();
            }
        }
        glues
            .apply_with_slots(
                &mut sparse,
                &bindings,
                values,
                &mut Vec::new(),
                Some(&state),
            )
            .unwrap();
        glues.apply(&mut full, &bindings, values).unwrap();
        assert_eq!(sparse, full);
    }
}
