use std::sync::Arc;

use crate::{
    Result,
    core::{Vector2, WarpInterpolation},
};

use super::{
    Moc3CountInfo, Moc3Header, Moc3SectionOffsets,
    compose::{
        ComposedDeformer, ComposedDeformers, ComposedRotation, ComposedWarp, apply_composed_parent,
        compose_rotation_axes, parent_colors, parent_is_enabled, parent_opacity_accum,
        parent_scale_accum,
    },
    keyform_bindings::{Moc3KeyformBindings, Moc3KeyformSlot},
    parse::{
        invalid_moc3, read_bool_section, read_f32_section, read_f32_section_or_default,
        read_i32_section, read_i32_section_or_default, to_usize,
    },
};

const DEFORMER_PARENT_DEFORMER_INDICES_SLOT: usize = 16;
const DEFORMER_TYPES_SLOT: usize = 17;
const DEFORMER_SPECIFIC_INDICES_SLOT: usize = 18;
const WARP_KEYFORM_BINDING_BAND_INDICES_SLOT: usize = 19;
const WARP_KEYFORM_BEGIN_INDICES_SLOT: usize = 20;
const WARP_KEYFORM_COUNTS_SLOT: usize = 21;
const WARP_VERTEX_COUNTS_SLOT: usize = 22;
const WARP_ROWS_SLOT: usize = 23;
const WARP_COLS_SLOT: usize = 24;
const ROTATION_KEYFORM_BINDING_BAND_INDICES_SLOT: usize = 25;
const ROTATION_KEYFORM_BEGIN_INDICES_SLOT: usize = 26;
const ROTATION_KEYFORM_COUNTS_SLOT: usize = 27;
const ROTATION_BASE_ANGLES_SLOT: usize = 28;
const WARP_KEYFORM_OPACITIES_SLOT: usize = 59;
const WARP_KEYFORM_POSITION_BEGIN_INDICES_SLOT: usize = 60;
const ROTATION_KEYFORM_OPACITIES_SLOT: usize = 61;
const ROTATION_KEYFORM_ANGLES_SLOT: usize = 62;
const ROTATION_KEYFORM_ORIGIN_XS_SLOT: usize = 63;
const ROTATION_KEYFORM_ORIGIN_YS_SLOT: usize = 64;
const ROTATION_KEYFORM_SCALES_SLOT: usize = 65;
const ROTATION_KEYFORM_REFLECT_XS_SLOT: usize = 66;
const ROTATION_KEYFORM_REFLECT_YS_SLOT: usize = 67;
const KEYFORM_POSITION_XYS_SLOT: usize = 71;
const WARP_KEYFORM_COLOR_BEGIN_INDICES_SLOT: usize = 105;
const ROTATION_KEYFORM_COLOR_BEGIN_INDICES_SLOT: usize = 106;
const KEYFORM_MULTIPLY_COLOR_SLOTS: [usize; 3] = [108, 109, 110];
const KEYFORM_SCREEN_COLOR_SLOTS: [usize; 3] = [111, 112, 113];

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum Moc3DeformerKind {
    Warp,
    Rotation,
}

impl Moc3DeformerKind {
    fn from_raw(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Warp),
            1 => Some(Self::Rotation),
            _ => None,
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq)]
struct InterpolatedRotation {
    angle_degrees: f32,
    translation: Vector2,
    scale: f32,
    flip_x: bool,
    flip_y: bool,
}

#[derive(Debug, Clone, PartialEq)]
struct KeyformColorIndices {
    multiply: Vec<i32>,
    screen: Vec<i32>,
}

impl KeyformColorIndices {
    fn parse(
        bytes: &[u8],
        offsets: &Moc3SectionOffsets,
        header: Moc3Header,
        first_slot: usize,
        count: usize,
    ) -> Result<Option<Self>> {
        if !matches!(
            header.version(),
            super::Moc3Version::V5_0_0 | super::Moc3Version::V5_3_0
        ) || offsets
            .section_offset(first_slot)
            .is_none_or(|offset| offset == 0)
        {
            return Ok(None);
        }
        Ok(Some(Self {
            multiply: read_i32_section(bytes, offsets, first_slot, count, header.endianness())?,
            screen: read_i32_section(bytes, offsets, first_slot + 1, count, header.endianness())?,
        }))
    }

    fn interpolate(
        &self,
        begin: usize,
        slots: &[Moc3KeyformSlot],
        multiply_colors: &[Vec<f32>; 3],
        screen_colors: &[Vec<f32>; 3],
    ) -> Option<([f32; 3], [f32; 3])> {
        let mut multiply = [0.0; 3];
        let mut screen = [0.0; 3];
        for slot in slots {
            let keyform = slot.index(begin)?;
            let multiply_index = usize::try_from(*self.multiply.get(keyform)?).ok()?;
            let screen_index = usize::try_from(*self.screen.get(keyform)?).ok()?;
            for channel in 0..3 {
                multiply[channel] += *multiply_colors[channel].get(multiply_index)? * slot.weight;
                screen[channel] += *screen_colors[channel].get(screen_index)? * slot.weight;
            }
        }
        Some((
            multiply.map(|v| v.clamp(0.0, 1.0)),
            screen.map(|v| v.clamp(0.0, 1.0)),
        ))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Moc3Deformers {
    enabled: Vec<bool>,
    parent_deformer_indices: Vec<i32>,
    composition_order: Vec<usize>,
    deformer_kinds: Vec<Moc3DeformerKind>,
    specific_indices: Vec<i32>,
    warp_keyform_binding_band_indices: Vec<i32>,
    warp_keyform_begin_indices: Vec<i32>,
    warp_keyform_counts: Vec<i32>,
    warp_vertex_counts: Vec<i32>,
    warp_rows: Vec<i32>,
    warp_cols: Vec<i32>,
    warp_interpolations: Vec<WarpInterpolation>,
    warp_keyform_opacities: Vec<f32>,
    rotation_keyform_binding_band_indices: Vec<i32>,
    rotation_keyform_begin_indices: Vec<i32>,
    rotation_keyform_counts: Vec<i32>,
    rotation_base_angles: Vec<f32>,
    warp_keyform_position_begin_indices: Vec<i32>,
    rotation_keyform_angles: Vec<f32>,
    rotation_keyform_origin_xs: Vec<f32>,
    rotation_keyform_origin_ys: Vec<f32>,
    rotation_keyform_scales: Vec<f32>,
    rotation_keyform_reflect_xs: Vec<bool>,
    rotation_keyform_reflect_ys: Vec<bool>,
    rotation_keyform_opacities: Vec<f32>,
    keyform_position_xys: Arc<Vec<f32>>,
    warp_keyform_color_begin_indices: Vec<i32>,
    rotation_keyform_color_begin_indices: Vec<i32>,
    keyform_multiply_colors: [Vec<f32>; 3],
    keyform_screen_colors: [Vec<f32>; 3],
    warp_keyform_color_indices: Option<KeyformColorIndices>,
    rotation_keyform_color_indices: Option<KeyformColorIndices>,
}

impl Moc3Deformers {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        Self::parse_with_positions(bytes, None)
    }

    pub(crate) fn parse_with_positions(
        bytes: &[u8],
        positions: Option<Arc<Vec<f32>>>,
    ) -> Result<Self> {
        let header = Moc3Header::parse(bytes)?;
        let offsets = Moc3SectionOffsets::parse(bytes)?;
        let counts = Moc3CountInfo::parse(bytes)?;
        let endianness = header.endianness();
        let deformer_count = to_usize(counts.deformers(), "deformer count")?;
        let warp_count = to_usize(counts.warp_deformers(), "warp deformer count")?;
        let rotation_count = to_usize(counts.rotation_deformers(), "rotation deformer count")?;
        let warp_keyform_count = to_usize(
            counts.warp_deformer_keyforms(),
            "warp deformer keyform count",
        )?;
        let rotation_keyform_count = to_usize(
            counts.rotation_deformer_keyforms(),
            "rotation deformer keyform count",
        )?;
        let keyform_multiply_color_count = to_usize(
            counts.keyform_multiply_colors(),
            "keyform multiply color count",
        )?;
        let keyform_screen_color_count =
            to_usize(counts.keyform_screen_colors(), "keyform screen color count")?;

        let deformer_types = read_i32_section(
            bytes,
            &offsets,
            DEFORMER_TYPES_SLOT,
            deformer_count,
            endianness,
        )?;
        let deformer_kinds = deformer_types
            .iter()
            .copied()
            .map(|value| {
                Moc3DeformerKind::from_raw(value)
                    .ok_or_else(|| invalid_moc3(format!("unsupported deformer type {value}")))
            })
            .collect::<Result<Vec<_>>>()?;

        let parent_deformer_indices = read_i32_section(
            bytes,
            &offsets,
            DEFORMER_PARENT_DEFORMER_INDICES_SLOT,
            deformer_count,
            endianness,
        )?;
        let mut composition_order: Vec<_> = (0..deformer_count).collect();
        composition_order.sort_by_cached_key(|&i| deformer_depth(&parent_deformer_indices, i));

        Ok(Self {
            enabled: read_i32_section_or_default(
                bytes,
                &offsets,
                14,
                deformer_count,
                endianness,
                1,
            )?
            .into_iter()
            .map(|flag| flag != 0)
            .collect(),
            parent_deformer_indices,
            composition_order,
            deformer_kinds,
            specific_indices: read_i32_section(
                bytes,
                &offsets,
                DEFORMER_SPECIFIC_INDICES_SLOT,
                deformer_count,
                endianness,
            )?,
            warp_keyform_binding_band_indices: read_i32_section(
                bytes,
                &offsets,
                WARP_KEYFORM_BINDING_BAND_INDICES_SLOT,
                warp_count,
                endianness,
            )?,
            warp_keyform_begin_indices: read_i32_section(
                bytes,
                &offsets,
                WARP_KEYFORM_BEGIN_INDICES_SLOT,
                warp_count,
                endianness,
            )?,
            warp_keyform_counts: read_i32_section(
                bytes,
                &offsets,
                WARP_KEYFORM_COUNTS_SLOT,
                warp_count,
                endianness,
            )?,
            warp_vertex_counts: read_i32_section(
                bytes,
                &offsets,
                WARP_VERTEX_COUNTS_SLOT,
                warp_count,
                endianness,
            )?,
            warp_rows: read_i32_section(bytes, &offsets, WARP_ROWS_SLOT, warp_count, endianness)?,
            warp_cols: read_i32_section(bytes, &offsets, WARP_COLS_SLOT, warp_count, endianness)?,
            warp_interpolations: if header.version() == super::Moc3Version::V3_0_0 {
                vec![WarpInterpolation::Triangle; warp_count]
            } else {
                read_i32_section_or_default(bytes, &offsets, 101, warp_count, endianness, 0)?
                    .into_iter()
                    .map(|flag| {
                        if flag == 0 {
                            WarpInterpolation::Triangle
                        } else {
                            WarpInterpolation::Quad
                        }
                    })
                    .collect()
            },
            warp_keyform_opacities: read_f32_section_or_default(
                bytes,
                &offsets,
                WARP_KEYFORM_OPACITIES_SLOT,
                warp_keyform_count,
                endianness,
                1.0,
            )?,
            rotation_keyform_binding_band_indices: read_i32_section(
                bytes,
                &offsets,
                ROTATION_KEYFORM_BINDING_BAND_INDICES_SLOT,
                rotation_count,
                endianness,
            )?,
            rotation_keyform_begin_indices: read_i32_section(
                bytes,
                &offsets,
                ROTATION_KEYFORM_BEGIN_INDICES_SLOT,
                rotation_count,
                endianness,
            )?,
            rotation_keyform_counts: read_i32_section(
                bytes,
                &offsets,
                ROTATION_KEYFORM_COUNTS_SLOT,
                rotation_count,
                endianness,
            )?,
            rotation_base_angles: read_f32_section(
                bytes,
                &offsets,
                ROTATION_BASE_ANGLES_SLOT,
                rotation_count,
                endianness,
            )?,
            warp_keyform_position_begin_indices: read_i32_section(
                bytes,
                &offsets,
                WARP_KEYFORM_POSITION_BEGIN_INDICES_SLOT,
                warp_keyform_count,
                endianness,
            )?,
            rotation_keyform_angles: read_f32_section(
                bytes,
                &offsets,
                ROTATION_KEYFORM_ANGLES_SLOT,
                rotation_keyform_count,
                endianness,
            )?,
            rotation_keyform_origin_xs: read_f32_section(
                bytes,
                &offsets,
                ROTATION_KEYFORM_ORIGIN_XS_SLOT,
                rotation_keyform_count,
                endianness,
            )?,
            rotation_keyform_origin_ys: read_f32_section(
                bytes,
                &offsets,
                ROTATION_KEYFORM_ORIGIN_YS_SLOT,
                rotation_keyform_count,
                endianness,
            )?,
            rotation_keyform_scales: read_f32_section(
                bytes,
                &offsets,
                ROTATION_KEYFORM_SCALES_SLOT,
                rotation_keyform_count,
                endianness,
            )?,
            rotation_keyform_reflect_xs: read_bool_section(
                bytes,
                &offsets,
                ROTATION_KEYFORM_REFLECT_XS_SLOT,
                rotation_keyform_count,
                endianness,
            )?,
            rotation_keyform_reflect_ys: read_bool_section(
                bytes,
                &offsets,
                ROTATION_KEYFORM_REFLECT_YS_SLOT,
                rotation_keyform_count,
                endianness,
            )?,
            rotation_keyform_opacities: read_f32_section_or_default(
                bytes,
                &offsets,
                ROTATION_KEYFORM_OPACITIES_SLOT,
                rotation_keyform_count,
                endianness,
                1.0,
            )?,
            keyform_position_xys: match positions {
                Some(positions) => {
                    if positions.len()
                        != to_usize(counts.keyform_positions(), "keyform position count")?
                    {
                        return Err(invalid_moc3("shared keyform position count does not match"));
                    }
                    positions
                }
                None => Arc::new(read_f32_section(
                    bytes,
                    &offsets,
                    KEYFORM_POSITION_XYS_SLOT,
                    to_usize(counts.keyform_positions(), "keyform position count")?,
                    endianness,
                )?),
            },
            warp_keyform_color_begin_indices: read_i32_section_or_default(
                bytes,
                &offsets,
                WARP_KEYFORM_COLOR_BEGIN_INDICES_SLOT,
                warp_count,
                endianness,
                -1,
            )?,
            rotation_keyform_color_begin_indices: read_i32_section_or_default(
                bytes,
                &offsets,
                ROTATION_KEYFORM_COLOR_BEGIN_INDICES_SLOT,
                rotation_count,
                endianness,
                -1,
            )?,
            keyform_multiply_colors: read_color_channels(
                bytes,
                &offsets,
                KEYFORM_MULTIPLY_COLOR_SLOTS,
                keyform_multiply_color_count,
                endianness,
                1.0,
            )?,
            keyform_screen_colors: read_color_channels(
                bytes,
                &offsets,
                KEYFORM_SCREEN_COLOR_SLOTS,
                keyform_screen_color_count,
                endianness,
                0.0,
            )?,
            warp_keyform_color_indices: KeyformColorIndices::parse(
                bytes,
                &offsets,
                header,
                137,
                warp_keyform_count,
            )?,
            rotation_keyform_color_indices: KeyformColorIndices::parse(
                bytes,
                &offsets,
                header,
                139,
                rotation_keyform_count,
            )?,
        })
    }

    #[cfg(test)]
    pub(super) fn compose(
        &self,
        bindings: &Moc3KeyformBindings,
        parameter_values: &[f32],
    ) -> Option<ComposedDeformers> {
        let mut composed = ComposedDeformers::default();
        self.compose_into(
            bindings,
            parameter_values,
            None,
            &mut composed,
            &mut Vec::new(),
        )?;
        Some(composed)
    }

    pub(super) fn compose_into(
        &self,
        bindings: &Moc3KeyformBindings,
        parameter_values: &[f32],
        previous: Option<&[u32]>,
        output: &mut ComposedDeformers,
        slots: &mut Vec<Moc3KeyformSlot>,
    ) -> Option<()> {
        output
            .deformers
            .resize_with(self.deformer_kinds.len(), || None);
        output.changed.resize(self.deformer_kinds.len(), true);
        for &idx in &self.composition_order {
            let parent = *self.parent_deformer_indices.get(idx)?;
            let specific = usize::try_from(*self.specific_indices.get(idx)?).ok()?;
            use super::blend_shapes::BlendTarget;
            let kind = *self.deformer_kinds.get(idx)?;
            let (band, target) = match kind {
                Moc3DeformerKind::Warp => (
                    *self.warp_keyform_binding_band_indices.get(specific)?,
                    BlendTarget::Warp(specific),
                ),
                Moc3DeformerKind::Rotation => (
                    *self.rotation_keyform_binding_band_indices.get(specific)?,
                    BlendTarget::Rotation(specific),
                ),
            };
            let dirty = output.deformers.get(idx)?.is_none()
                || output.parent_changed(parent)
                || bindings.pose_changed(band, target, parameter_values, previous);
            output.changed[idx] = dirty;
            if !dirty {
                continue;
            }
            let composed = &mut output.deformers;
            let composed_deformer = match kind {
                Moc3DeformerKind::Warp => {
                    let count = usize::try_from(*self.warp_keyform_counts.get(specific)?).ok()?;
                    bindings.keyform_slots_into(band, count, parameter_values, slots)?;
                    bindings
                        .blend_shapes
                        .append_warp_slots(specific, parameter_values, slots)?;
                    let mut grid = match composed.get_mut(idx)?.take() {
                        Some(ComposedDeformer::Warp(warp)) => warp.grid,
                        _ => Vec::new(),
                    };
                    self.interpolate_warp_grid_into(specific, slots, &mut grid)?;
                    let cols = usize::try_from(*self.warp_cols.get(specific)?).ok()?;
                    let rows = usize::try_from(*self.warp_rows.get(specific)?).ok()?;
                    if parent >= 0 && !grid.is_empty() {
                        composed
                            .get(parent as usize)?
                            .as_ref()?
                            .transform()
                            .apply_to_vertices(&mut grid)?;
                    }
                    let scale_accum = parent_scale_accum(composed, parent);
                    let opacity = self.interpolated_warp_opacity(specific, slots)?;
                    let opacity_accum = opacity * parent_opacity_accum(composed, parent);
                    let (multiply_color, screen_color) = compose_colors(
                        self.interpolated_warp_colors(specific, slots)?,
                        parent_colors(composed, parent),
                    );
                    ComposedDeformer::Warp(ComposedWarp {
                        enabled: self.enabled[idx]
                            && parent_is_enabled(composed, parent)
                            && bindings.band_is_in_range(band, parameter_values)?
                            && bindings
                                .blend_shapes
                                .warp_is_in_range(specific, parameter_values)?,
                        grid,
                        cols,
                        rows,
                        interpolation: *self.warp_interpolations.get(specific)?,
                        scale_accum,
                        opacity_accum,
                        multiply_color,
                        screen_color,
                    })
                }
                Moc3DeformerKind::Rotation => {
                    let count =
                        usize::try_from(*self.rotation_keyform_counts.get(specific)?).ok()?;
                    bindings.keyform_slots_into(band, count, parameter_values, slots)?;
                    bindings.blend_shapes.append_rotation_slots(
                        specific,
                        parameter_values,
                        slots,
                    )?;
                    let rotation = self.interpolated_rotation(specific, slots)?;
                    let origin = apply_composed_parent(composed, parent, rotation.translation)?;
                    let (angle_degrees, flip_x, flip_y) = compose_rotation_axes(
                        composed,
                        parent,
                        origin,
                        rotation.translation,
                        rotation.angle_degrees,
                        rotation.flip_x,
                        rotation.flip_y,
                    )?;
                    let scale_accum = parent_scale_accum(composed, parent);
                    let opacity = self.interpolated_rotation_opacity(specific, slots)?;
                    let opacity_accum = opacity * parent_opacity_accum(composed, parent);
                    let (multiply_color, screen_color) = compose_colors(
                        self.interpolated_rotation_colors(specific, slots)?,
                        parent_colors(composed, parent),
                    );
                    ComposedDeformer::Rotation(ComposedRotation {
                        enabled: self.enabled[idx]
                            && parent_is_enabled(composed, parent)
                            && bindings.band_is_in_range(band, parameter_values)?
                            && bindings
                                .blend_shapes
                                .rotation_is_in_range(specific, parameter_values)?,
                        origin,
                        angle_degrees,
                        scale: rotation.scale * scale_accum,
                        flip_x,
                        flip_y,
                        scale_accum: rotation.scale * scale_accum,
                        opacity_accum,
                        multiply_color,
                        screen_color,
                    })
                }
            };
            *composed.get_mut(idx)? = Some(composed_deformer);
        }

        Some(())
    }

    fn interpolate_warp_grid_into(
        &self,
        warp_index: usize,
        slots: &[Moc3KeyformSlot],
        grid: &mut Vec<Vector2>,
    ) -> Option<()> {
        let begin = usize::try_from(*self.warp_keyform_begin_indices.get(warp_index)?).ok()?;
        let vertex_count = usize::try_from(*self.warp_vertex_counts.get(warp_index)?).ok()?;
        grid.clear();
        grid.resize(vertex_count, Vector2::default());

        for slot in slots {
            let keyform_index = slot.index(begin)?;
            let source = self.warp_grid(warp_index, keyform_index)?;
            if source.len() != grid.len() {
                return None;
            }
            for (target, source) in grid.iter_mut().zip(source) {
                *target = Vector2::new(
                    target.x() + source[0] * slot.weight,
                    target.y() + source[1] * slot.weight,
                );
            }
        }

        Some(())
    }

    fn interpolated_rotation(
        &self,
        rotation_index: usize,
        slots: &[Moc3KeyformSlot],
    ) -> Option<InterpolatedRotation> {
        let begin =
            usize::try_from(*self.rotation_keyform_begin_indices.get(rotation_index)?).ok()?;
        let mut angle = 0.0f32;
        let mut translation = Vector2::default();
        let mut scale = 0.0f32;
        let first = slots
            .iter()
            .find(|slot| slot.global_index.is_none() && slot.weight > 0.0)?;
        let first_index = first.index(begin)?;
        let flip_x = *self.rotation_keyform_reflect_xs.get(first_index)?;
        let flip_y = *self.rotation_keyform_reflect_ys.get(first_index)?;

        for slot in slots {
            let keyform_index = slot.index(begin)?;
            angle += *self.rotation_keyform_angles.get(keyform_index)? * slot.weight;
            translation = Vector2::new(
                translation.x()
                    + *self.rotation_keyform_origin_xs.get(keyform_index)? * slot.weight,
                translation.y()
                    + *self.rotation_keyform_origin_ys.get(keyform_index)? * slot.weight,
            );
            scale += *self.rotation_keyform_scales.get(keyform_index)? * slot.weight;
        }

        Some(InterpolatedRotation {
            angle_degrees: *self.rotation_base_angles.get(rotation_index)? + angle,
            translation,
            scale,
            flip_x,
            flip_y,
        })
    }

    fn interpolated_warp_opacity(
        &self,
        warp_index: usize,
        slots: &[Moc3KeyformSlot],
    ) -> Option<f32> {
        let begin = usize::try_from(*self.warp_keyform_begin_indices.get(warp_index)?).ok()?;
        let mut opacity = 0.0f32;
        for slot in slots {
            let keyform_index = slot.index(begin)?;
            opacity += *self.warp_keyform_opacities.get(keyform_index)? * slot.weight;
        }
        Some(opacity.clamp(0.0, 1.0))
    }

    fn interpolated_warp_colors(
        &self,
        warp_index: usize,
        slots: &[Moc3KeyformSlot],
    ) -> Option<([f32; 3], [f32; 3])> {
        if let Some(indices) = &self.warp_keyform_color_indices {
            let begin = usize::try_from(*self.warp_keyform_begin_indices.get(warp_index)?).ok()?;
            return indices.interpolate(
                begin,
                slots,
                &self.keyform_multiply_colors,
                &self.keyform_screen_colors,
            );
        }
        let begin = *self.warp_keyform_color_begin_indices.get(warp_index)?;
        interpolate_colors(
            begin,
            slots,
            &self.keyform_multiply_colors,
            &self.keyform_screen_colors,
        )
    }

    fn interpolated_rotation_opacity(
        &self,
        rotation_index: usize,
        slots: &[Moc3KeyformSlot],
    ) -> Option<f32> {
        let begin =
            usize::try_from(*self.rotation_keyform_begin_indices.get(rotation_index)?).ok()?;
        let mut opacity = 0.0f32;
        for slot in slots {
            let keyform_index = slot.index(begin)?;
            opacity += *self.rotation_keyform_opacities.get(keyform_index)? * slot.weight;
        }
        Some(opacity.clamp(0.0, 1.0))
    }

    fn interpolated_rotation_colors(
        &self,
        rotation_index: usize,
        slots: &[Moc3KeyformSlot],
    ) -> Option<([f32; 3], [f32; 3])> {
        if let Some(indices) = &self.rotation_keyform_color_indices {
            let begin =
                usize::try_from(*self.rotation_keyform_begin_indices.get(rotation_index)?).ok()?;
            return indices.interpolate(
                begin,
                slots,
                &self.keyform_multiply_colors,
                &self.keyform_screen_colors,
            );
        }
        let begin = *self
            .rotation_keyform_color_begin_indices
            .get(rotation_index)?;
        interpolate_colors(
            begin,
            slots,
            &self.keyform_multiply_colors,
            &self.keyform_screen_colors,
        )
    }

    fn warp_grid(&self, warp_index: usize, keyform_index: usize) -> Option<&[[f32; 2]]> {
        let start = usize::try_from(
            *self
                .warp_keyform_position_begin_indices
                .get(keyform_index)?,
        )
        .ok()?;
        let vertex_count = usize::try_from(*self.warp_vertex_counts.get(warp_index)?).ok()?;
        let len = vertex_count.checked_mul(2)?;
        let values = self
            .keyform_position_xys
            .get(start..start.checked_add(len)?)?;

        Some(values.as_chunks::<2>().0)
    }
}

fn deformer_depth(parents: &[i32], index: usize) -> usize {
    let mut current = index;
    let mut depth = 0;
    while let Some(parent) = parents.get(current).and_then(|&p| usize::try_from(p).ok()) {
        depth += 1;
        if depth > parents.len() {
            break;
        }
        current = parent;
    }
    depth
}

fn read_color_channels(
    bytes: &[u8],
    offsets: &Moc3SectionOffsets,
    slots: [usize; 3],
    count: usize,
    endianness: super::Endianness,
    default: f32,
) -> Result<[Vec<f32>; 3]> {
    Ok([
        read_f32_section_or_default(bytes, offsets, slots[0], count, endianness, default)?,
        read_f32_section_or_default(bytes, offsets, slots[1], count, endianness, default)?,
        read_f32_section_or_default(bytes, offsets, slots[2], count, endianness, default)?,
    ])
}

fn interpolate_colors(
    begin: i32,
    slots: &[Moc3KeyformSlot],
    multiply_colors: &[Vec<f32>; 3],
    screen_colors: &[Vec<f32>; 3],
) -> Option<([f32; 3], [f32; 3])> {
    if begin < 0 {
        return Some(([1.0, 1.0, 1.0], [0.0, 0.0, 0.0]));
    }
    let begin = usize::try_from(begin).ok()?;
    let mut multiply = [0.0; 3];
    let mut screen = [0.0; 3];
    for slot in slots {
        if slot.global_index.is_some() {
            continue;
        }
        let color_index = begin.checked_add(slot.local_index)?;
        for channel in 0..3 {
            multiply[channel] += multiply_colors[channel].get(color_index).copied()? * slot.weight;
            screen[channel] += screen_colors[channel].get(color_index).copied()? * slot.weight;
        }
    }
    Some((multiply, screen))
}

fn compose_colors(
    local: ([f32; 3], [f32; 3]),
    parent: ([f32; 3], [f32; 3]),
) -> ([f32; 3], [f32; 3]) {
    let mut multiply = [0.0; 3];
    let mut screen = [0.0; 3];
    for channel in 0..3 {
        multiply[channel] = local.0[channel] * parent.0[channel];
        screen[channel] = (local.1[channel] + parent.1[channel]).clamp(0.0, 1.0);
    }
    (multiply, screen)
}

#[cfg(test)]
mod memory_tests {
    use super::*;
    use crate::moc3::Moc3ArtMeshKeyforms;

    #[test]
    fn inherited_screen_colors_add_and_saturate() {
        let colors = compose_colors(([1.0; 3], [0.4, 0.7, 0.0]), ([0.5; 3], [0.3, 0.6, 0.5]));
        assert_eq!(colors.0, [0.5; 3]);
        for (actual, expected) in colors.1.into_iter().zip([0.7, 1.0, 0.5]) {
            assert!((actual - expected).abs() < 0.00001);
        }
    }

    #[test]
    #[ignore = "set NEOCARI_TEST_MOC3 to a real .moc3 file"]
    fn shared_positions_match_the_standalone_parser() {
        let path = std::env::var_os("NEOCARI_TEST_MOC3").expect("set NEOCARI_TEST_MOC3");
        let bytes = std::fs::read(path).unwrap();
        let keyforms = Moc3ArtMeshKeyforms::parse(&bytes).unwrap();
        let positions = keyforms.shared_position_xys();
        let reference = Moc3Deformers::parse(&bytes).unwrap();
        let shared =
            Moc3Deformers::parse_with_positions(&bytes, Some(Arc::clone(&positions))).unwrap();
        assert_eq!(reference, shared, "all float values must remain identical");
        assert!(Arc::ptr_eq(&positions, &shared.keyform_position_xys));
        assert!(Arc::ptr_eq(&positions, &keyforms.shared_position_xys()));
        eprintln!(
            "shared {} keyform coordinate bytes",
            positions.len() * size_of::<f32>()
        );
        assert!(Moc3Deformers::parse_with_positions(&bytes, Some(Arc::new(vec![]))).is_err());
    }
}
