use crate::core::Vector2;

use super::{
    Moc3ArtMeshKeyforms, Moc3ArtMeshes, Moc3Deformers, Moc3DrawableMesh, Moc3Ids,
    Moc3KeyformBindings, Moc3MeshBinding, Moc3OffscreenInfo, build_moc3_drawable_mesh,
    compose::ComposedDeformers, keyform_bindings::Moc3KeyformSlot,
};

#[derive(Debug, Default, Clone)]
pub(crate) struct Moc3MeshUpdateScratch {
    positions: Vec<Vector2>,
    pub(crate) slots: Vec<Moc3KeyformSlot>,
    composed: ComposedDeformers,
}

pub fn build_moc3_drawable_meshes_for_default_pose(
    art_meshes: &Moc3ArtMeshes,
    art_mesh_keyforms: &Moc3ArtMeshKeyforms,
    deformers: &Moc3Deformers,
    bindings: &Moc3KeyformBindings,
) -> Option<Vec<Moc3DrawableMesh>> {
    build_moc3_drawable_meshes_with_parameters(
        art_meshes,
        art_mesh_keyforms,
        deformers,
        bindings,
        bindings.parameter_default_values(),
    )
}

pub fn build_moc3_drawable_meshes_with_parameters(
    art_meshes: &Moc3ArtMeshes,
    art_mesh_keyforms: &Moc3ArtMeshKeyforms,
    deformers: &Moc3Deformers,
    bindings: &Moc3KeyformBindings,
    parameter_values: &[f32],
) -> Option<Vec<Moc3DrawableMesh>> {
    build_moc3_drawable_poses(
        art_meshes,
        art_mesh_keyforms,
        deformers,
        bindings,
        parameter_values,
        &mut Moc3MeshUpdateScratch::default(),
    )
}

pub(crate) fn build_moc3_drawable_poses(
    art_meshes: &Moc3ArtMeshes,
    art_mesh_keyforms: &Moc3ArtMeshKeyforms,
    deformers: &Moc3Deformers,
    bindings: &Moc3KeyformBindings,
    parameter_values: &[f32],
    scratch: &mut Moc3MeshUpdateScratch,
) -> Option<Vec<Moc3DrawableMesh>> {
    deformers.compose_into(
        bindings,
        parameter_values,
        None,
        &mut scratch.composed,
        &mut scratch.slots,
    )?;
    let mut meshes = Vec::with_capacity(art_meshes.meshes().len());
    for index in 0..art_meshes.meshes().len() {
        let binding = art_meshes.mesh_binding(index)?;
        let count = art_mesh_keyforms.art_mesh_keyforms(index)?.len();
        bindings.keyform_slots_into(binding.band, count, parameter_values, &mut scratch.slots)?;
        let mut mesh = build_moc3_drawable_mesh(
            art_meshes,
            art_mesh_keyforms,
            index,
            scratch.slots.first()?.local_index,
        )?;
        apply_drawable_pose(
            &mut mesh,
            scratch,
            binding,
            art_mesh_keyforms,
            bindings,
            parameter_values,
            index,
        )?;
        meshes.push(mesh);
    }

    Some(meshes)
}

pub fn build_moc3_drawable_meshes_for_default_pose_with_offscreen_state(
    art_meshes: &Moc3ArtMeshes,
    art_mesh_keyforms: &Moc3ArtMeshKeyforms,
    deformers: &Moc3Deformers,
    bindings: &Moc3KeyformBindings,
    ids: &Moc3Ids,
    offscreen: &Moc3OffscreenInfo,
) -> Option<Vec<Moc3DrawableMesh>> {
    build_moc3_drawable_meshes_with_parameters_and_offscreen_state(
        art_meshes,
        art_mesh_keyforms,
        deformers,
        bindings,
        ids,
        offscreen,
        bindings.parameter_default_values(),
    )
}

pub fn build_moc3_drawable_meshes_with_parameters_and_offscreen_state(
    art_meshes: &Moc3ArtMeshes,
    art_mesh_keyforms: &Moc3ArtMeshKeyforms,
    deformers: &Moc3Deformers,
    bindings: &Moc3KeyformBindings,
    ids: &Moc3Ids,
    offscreen: &Moc3OffscreenInfo,
    parameter_values: &[f32],
) -> Option<Vec<Moc3DrawableMesh>> {
    build_moc3_drawable_meshes_with_parameters_offscreen_and_part_opacities(
        art_meshes,
        art_mesh_keyforms,
        deformers,
        bindings,
        ids,
        offscreen,
        parameter_values,
        &[],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_moc3_drawable_meshes_with_parameters_offscreen_and_part_opacities(
    art_meshes: &Moc3ArtMeshes,
    art_mesh_keyforms: &Moc3ArtMeshKeyforms,
    deformers: &Moc3Deformers,
    bindings: &Moc3KeyformBindings,
    _ids: &Moc3Ids,
    _offscreen: &Moc3OffscreenInfo,
    parameter_values: &[f32],
    drawable_part_opacities: &[f32],
) -> Option<Vec<Moc3DrawableMesh>> {
    let mut meshes = build_moc3_drawable_meshes_with_parameters(
        art_meshes,
        art_mesh_keyforms,
        deformers,
        bindings,
        parameter_values,
    )?;

    for (drawable_index, part_opacity) in drawable_part_opacities.iter().copied().enumerate() {
        let mesh = meshes.get_mut(drawable_index)?;
        mesh.set_opacity(mesh.opacity() * part_opacity);
    }

    Some(meshes)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn update_moc3_drawable_poses(
    meshes: &mut [Moc3DrawableMesh],
    scratch: &mut Moc3MeshUpdateScratch,
    mesh_bindings: &mut [Moc3MeshBinding],
    keyforms: &Moc3ArtMeshKeyforms,
    deformers: &Moc3Deformers,
    bindings: &Moc3KeyformBindings,
    parameter_values: &[f32],
    previous: Option<&[u32]>,
) -> Option<()> {
    if meshes.len() != mesh_bindings.len() {
        return None;
    }
    deformers.compose_into(
        bindings,
        parameter_values,
        previous,
        &mut scratch.composed,
        &mut scratch.slots,
    )?;
    for (index, (mesh, binding)) in meshes.iter_mut().zip(mesh_bindings).enumerate() {
        if !binding.glued
            && !scratch.composed.parent_changed(binding.parent)
            && !bindings.pose_changed(
                binding.band,
                super::blend_shapes::BlendTarget::Mesh(index),
                parameter_values,
                previous,
            )
        {
            mesh.set_render_order(binding.render_order);
            continue;
        }
        let count = keyforms.art_mesh_keyforms(index)?.len();
        bindings.keyform_slots_into(binding.band, count, parameter_values, &mut scratch.slots)?;
        apply_drawable_pose(
            mesh,
            scratch,
            *binding,
            keyforms,
            bindings,
            parameter_values,
            index,
        )?;
        binding.opacity = mesh.opacity();
    }
    Some(())
}

fn apply_drawable_pose(
    mesh: &mut Moc3DrawableMesh,
    scratch: &mut Moc3MeshUpdateScratch,
    binding: Moc3MeshBinding,
    keyforms: &Moc3ArtMeshKeyforms,
    bindings: &Moc3KeyformBindings,
    values: &[f32],
    index: usize,
) -> Option<()> {
    let Moc3MeshUpdateScratch {
        positions,
        slots,
        composed,
    } = scratch;
    bindings
        .blend_shapes
        .append_mesh_slots(index, values, slots)?;
    let mut opacity = 0.0f32;
    let mut draw_order = 0.0f32;
    let mut multiply = [0.0f32; 3];
    let mut screen = [0.0f32; 3];
    positions.clear();
    positions.resize(mesh.vertices().len(), Vector2::default());
    for &slot in slots.iter() {
        let key = keyforms.slot_keyform(index, slot)?;
        opacity += key.opacity() * slot.weight;
        draw_order += key.draw_order() * slot.weight;
        // Cubism 4.2 has no blend shape color deltas.
        if slot.global_index.is_none() || keyforms.has_blend_shape_colors() {
            for channel in 0..3 {
                multiply[channel] += key.multiply_color()[channel] * slot.weight;
                screen[channel] += key.screen_color()[channel] * slot.weight;
            }
        }
        let source = keyforms.positions_for_keyform(index, key)?;
        let (pairs, remainder) = source.as_chunks::<2>();
        if !remainder.is_empty() || pairs.len() != positions.len() {
            return None;
        }
        for (target, xy) in positions.iter_mut().zip(pairs) {
            *target = Vector2::new(
                target.x() + xy[0] * slot.weight,
                target.y() + xy[1] * slot.weight,
            );
        }
    }
    composed.transform_vertices(binding.parent, positions)?;
    for (vertex, position) in mesh.vertices_mut().iter_mut().zip(positions) {
        vertex.set_position([position.x(), -position.y()]);
    }

    let (parent_multiply, parent_screen) = composed.deformer_colors(binding.parent);
    for channel in 0..3 {
        multiply[channel] =
            (multiply[channel].clamp(0.0, 1.0) * parent_multiply[channel]).clamp(0.0, 1.0);
        screen[channel] =
            (screen[channel].clamp(0.0, 1.0) + parent_screen[channel]).clamp(0.0, 1.0);
    }
    mesh.set_enabled(
        binding.enabled
            && composed.deformer_is_enabled(binding.parent)
            && bindings.band_is_in_range(binding.band, values)?
            && bindings.blend_shapes.mesh_is_in_range(index, values)?,
    );
    mesh.set_opacity(opacity.clamp(0.0, 1.0) * composed.deformer_opacity(binding.parent));
    mesh.set_draw_order(draw_order);
    mesh.set_render_order(binding.render_order);
    mesh.set_multiply_color(multiply);
    mesh.set_screen_color(screen);
    Some(())
}
