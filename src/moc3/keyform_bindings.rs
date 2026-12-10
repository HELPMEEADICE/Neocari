use crate::{
    Result,
    core::{Vector2, compute_keyform_axis_interval},
};

use super::{
    Moc3CountInfo, Moc3Header, Moc3SectionOffsets,
    parse::{invalid_moc3, read_f32_section, read_i32_section, to_usize},
};

const PARAMETER_MAX_VALUES_SLOT: usize = 51;
const PARAMETER_MIN_VALUES_SLOT: usize = 52;
const PARAMETER_DEFAULT_VALUES_SLOT: usize = 53;
const PARAMETER_BINDING_BEGIN_INDICES_SLOT: usize = 56;
const KEYFORM_BINDING_INDICES_SLOT: usize = 72;
const KEYFORM_BINDING_BAND_BEGIN_INDICES_SLOT: usize = 73;
const KEYFORM_BINDING_BAND_COUNTS_SLOT: usize = 74;
const KEYFORM_BINDING_KEYS_BEGIN_INDICES_SLOT: usize = 75;
const KEYFORM_BINDING_KEYS_COUNTS_SLOT: usize = 76;
const KEY_VALUES_SLOT: usize = 77;

#[derive(Debug, Clone, PartialEq)]
pub struct Moc3KeyformBindings {
    pub(super) blend_shapes: super::blend_shapes::BlendShapes,
    parameter_min_values: Vec<f32>,
    parameter_max_values: Vec<f32>,
    parameter_default_values: Vec<f32>,
    binding_parameter_indices: Vec<usize>,
    keyform_binding_indices: Vec<i32>,
    band_begin_indices: Vec<i32>,
    band_counts: Vec<i32>,
    keys_begin_indices: Vec<i32>,
    keys_counts: Vec<i32>,
    key_values: Vec<f32>,
}

#[derive(Debug, Copy, Clone, PartialEq)]
pub(crate) struct Moc3KeyformSlot {
    pub(super) keyform_index: usize,
    pub(super) weight: f32,
    pub(super) is_blend_shape: bool,
}

impl Moc3KeyformSlot {
    pub(super) fn index(self, begin: usize) -> Option<usize> {
        if self.is_blend_shape {
            Some(self.keyform_index)
        } else {
            begin.checked_add(self.keyform_index)
        }
    }

    pub(super) fn accumulate_positions(
        self,
        target: &mut [Vector2],
        source: &[[f32; 2]],
        first: bool,
    ) -> Option<()> {
        if target.len() != source.len() {
            return None;
        }
        let weight = self.weight;
        if first {
            // Preserve the initial addition to positive zero, even for -0.0.
            for (target, source) in target.iter_mut().zip(source) {
                *target = Vector2::new(0.0 + source[0] * weight, 0.0 + source[1] * weight);
            }
        } else {
            for (target, source) in target.iter_mut().zip(source) {
                *target = Vector2::new(
                    target.x() + source[0] * weight,
                    target.y() + source[1] * weight,
                );
            }
        }
        Some(())
    }
}

impl Moc3KeyformBindings {
    /// Both the ordinary bindings and Blend Shape weight limits can change a pose.
    pub(super) fn pose_changed(
        &self,
        band: i32,
        target: super::blend_shapes::BlendTarget,
        values: &[f32],
        previous: Option<&[u32]>,
    ) -> bool {
        let Some(previous) = previous else {
            return true;
        };
        let changed = |parameter: usize| {
            previous.get(parameter).copied() != values.get(parameter).map(|v| v.to_bits())
        };
        if band >= 0
            && !self.band_begin_indices.is_empty()
            && self.band_keyform_bindings(band).is_none_or(|bindings| {
                bindings.iter().any(|&i| {
                    usize::try_from(i)
                        .ok()
                        .and_then(|i| self.binding_parameter_indices.get(i))
                        .is_none_or(|&p| changed(p))
                })
            })
        {
            return true;
        }
        self.blend_shapes.depends_on_change(target, changed)
    }

    pub(super) fn band_is_in_range(
        &self,
        band_index: i32,
        parameter_values: &[f32],
    ) -> Option<bool> {
        if band_index < 0 || self.band_begin_indices.is_empty() {
            return Some(true);
        }
        for &binding in self.band_keyform_bindings(band_index)? {
            let binding = usize::try_from(binding).ok()?;
            let keys = self.binding_keys(binding)?;
            let parameter = *self.binding_parameter_indices.get(binding)?;
            if !keyform_value_is_in_range(keys, *parameter_values.get(parameter)?) {
                return Some(false);
            }
        }
        Some(true)
    }
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let header = Moc3Header::parse(bytes)?;
        let offsets = Moc3SectionOffsets::parse(bytes)?;
        let counts = Moc3CountInfo::parse(bytes)?;
        let endianness = header.endianness();
        let parameter_count = to_usize(counts.parameters(), "parameter count")?;
        let parameter_binding_count =
            to_usize(counts.parameter_bindings(), "parameter binding count")?;

        let parameter_binding_begin_indices = read_i32_section(
            bytes,
            &offsets,
            PARAMETER_BINDING_BEGIN_INDICES_SLOT,
            parameter_count,
            endianness,
        )?;
        let binding_parameter_indices = expand_binding_parameter_indices(
            &parameter_binding_begin_indices,
            parameter_binding_count,
        )
        .ok_or_else(|| invalid_moc3("invalid parameter binding begin indices"))?;

        Ok(Self {
            blend_shapes: super::blend_shapes::BlendShapes::parse(bytes)?,
            binding_parameter_indices,
            parameter_min_values: read_f32_section(
                bytes,
                &offsets,
                PARAMETER_MIN_VALUES_SLOT,
                parameter_count,
                endianness,
            )?,
            parameter_max_values: read_f32_section(
                bytes,
                &offsets,
                PARAMETER_MAX_VALUES_SLOT,
                parameter_count,
                endianness,
            )?,
            parameter_default_values: read_f32_section(
                bytes,
                &offsets,
                PARAMETER_DEFAULT_VALUES_SLOT,
                parameter_count,
                endianness,
            )?,
            keyform_binding_indices: read_i32_section(
                bytes,
                &offsets,
                KEYFORM_BINDING_INDICES_SLOT,
                to_usize(
                    counts.parameter_binding_indices(),
                    "keyform binding index count",
                )?,
                endianness,
            )?,
            band_begin_indices: read_i32_section(
                bytes,
                &offsets,
                KEYFORM_BINDING_BAND_BEGIN_INDICES_SLOT,
                to_usize(counts.keyform_bindings(), "keyform binding band count")?,
                endianness,
            )?,
            band_counts: read_i32_section(
                bytes,
                &offsets,
                KEYFORM_BINDING_BAND_COUNTS_SLOT,
                to_usize(counts.keyform_bindings(), "keyform binding band count")?,
                endianness,
            )?,
            keys_begin_indices: read_i32_section(
                bytes,
                &offsets,
                KEYFORM_BINDING_KEYS_BEGIN_INDICES_SLOT,
                to_usize(counts.parameter_bindings(), "keyform binding count")?,
                endianness,
            )?,
            keys_counts: read_i32_section(
                bytes,
                &offsets,
                KEYFORM_BINDING_KEYS_COUNTS_SLOT,
                to_usize(counts.parameter_bindings(), "keyform binding count")?,
                endianness,
            )?,
            key_values: read_f32_section(
                bytes,
                &offsets,
                KEY_VALUES_SLOT,
                to_usize(counts.keys(), "key count")?,
                endianness,
            )?,
        })
    }

    pub fn parameter_default_values(&self) -> &[f32] {
        &self.parameter_default_values
    }

    pub fn parameter_min_values(&self) -> &[f32] {
        &self.parameter_min_values
    }

    pub fn parameter_max_values(&self) -> &[f32] {
        &self.parameter_max_values
    }

    pub fn default_keyform_index(&self, band_index: i32, keyform_count: usize) -> Option<usize> {
        self.keyform_slots(band_index, keyform_count, &self.parameter_default_values)?
            .into_iter()
            .max_by(|left, right| left.weight.total_cmp(&right.weight))
            .map(|slot| slot.keyform_index)
    }

    pub(super) fn keyform_slots(
        &self,
        band_index: i32,
        keyform_count: usize,
        parameter_values: &[f32],
    ) -> Option<Vec<Moc3KeyformSlot>> {
        let mut slots = Vec::new();
        self.keyform_slots_into(band_index, keyform_count, parameter_values, &mut slots)?;
        Some(slots)
    }

    pub(super) fn keyform_slots_into(
        &self,
        band_index: i32,
        keyform_count: usize,
        parameter_values: &[f32],
        slots: &mut Vec<Moc3KeyformSlot>,
    ) -> Option<()> {
        if keyform_count == 0 {
            return None;
        }
        slots.clear();
        slots.push(Moc3KeyformSlot {
            keyform_index: 0,
            weight: 1.0,
            is_blend_shape: false,
        });
        if keyform_count == 1 || band_index < 0 {
            return Some(());
        }

        let mut stride = 1usize;
        for &binding in self.band_keyform_bindings(band_index)? {
            let binding = usize::try_from(binding).ok()?;
            let keys = self.binding_keys(binding)?;
            let parameter = *self.binding_parameter_indices.get(binding)?;
            let interval = moc3_keyform_axis_interval(
                keys,
                parameter_values.get(parameter).copied().unwrap_or(0.0),
            )?;
            let left = interval.left_index();
            let t = interval.t();
            let next_stride = stride.checked_mul(keys.len())?;
            let offset = left.checked_mul(stride)?;
            if left + usize::from(t != 0.0) >= keys.len() {
                return None;
            }
            if t == 0.0 {
                for slot in &mut *slots {
                    slot.keyform_index += offset;
                }
            } else {
                // Each new axis is the next mask bit. Keep every left branch
                // before every right branch, including zero-weight endpoints.
                let count = slots.len();
                if count.checked_mul(2)? > keyform_count {
                    return None;
                }
                slots.reserve(count);
                for index in 0..count {
                    let mut right = slots[index];
                    slots[index].keyform_index += offset;
                    slots[index].weight *= 1.0 - t;
                    right.keyform_index += offset + stride;
                    right.weight *= t;
                    slots.push(right);
                }
            }
            stride = next_stride;
        }
        (slots.last()?.keyform_index < keyform_count).then_some(())
    }

    fn band_keyform_bindings(&self, band_index: i32) -> Option<&[i32]> {
        let band_index = usize::try_from(band_index).ok()?;
        let begin = usize::try_from(*self.band_begin_indices.get(band_index)?).ok()?;
        let len = usize::try_from(*self.band_counts.get(band_index)?).ok()?;
        self.keyform_binding_indices
            .get(begin..begin.checked_add(len)?)
    }

    fn binding_keys(&self, binding_index: usize) -> Option<&[f32]> {
        let begin = usize::try_from(*self.keys_begin_indices.get(binding_index)?).ok()?;
        let len = usize::try_from(*self.keys_counts.get(binding_index)?).ok()?;
        self.key_values.get(begin..begin.checked_add(len)?)
    }
}

pub(super) fn keyform_value_is_in_range(keys: &[f32], value: f32) -> bool {
    value.is_finite()
        && keys
            .first()
            .zip(keys.last())
            .is_some_and(|(&first, &last)| value >= first - 0.001 && value <= last + 0.001)
}

pub(super) fn moc3_keyform_axis_interval(
    keys: &[f32],
    value: f32,
) -> Option<crate::core::KeyformAxisInterval> {
    let value = keys
        .iter()
        .copied()
        .find(|key| (value - key).abs() <= 0.001)
        .unwrap_or(value);
    compute_keyform_axis_interval(keys, value)
}

/// Maps each parameter binding to the parameter that drives it.
///
/// `begin_indices` holds, per parameter, the index of its first parameter
/// binding. Parameters without a binding repeat the previous begin index (a
/// sentinel), so a parameter owns the bindings from its begin index up to the
/// next strictly greater begin index, and the first parameter to claim a
/// binding keeps it.
fn expand_binding_parameter_indices(
    begin_indices: &[i32],
    binding_count: usize,
) -> Option<Vec<usize>> {
    let mut sources = vec![None; binding_count];
    for (parameter_index, &begin) in begin_indices.iter().enumerate() {
        let Ok(begin) = usize::try_from(begin) else {
            continue;
        };
        let end = begin_indices[parameter_index + 1..]
            .iter()
            .filter_map(|&next| usize::try_from(next).ok())
            .find(|&next| next > begin)
            .unwrap_or(binding_count);
        for slot in sources.get_mut(begin..end)? {
            slot.get_or_insert(parameter_index);
        }
    }
    sources.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reusing_slots_preserves_axis_order_weights_and_zero_weight_endpoints() {
        use crate::core::{KeyformAxis, expand_keyform_runtime_slots};
        let bytes = std::fs::read("assets/models/Hiyori/Hiyori.moc3").unwrap();
        let bindings = Moc3KeyformBindings::parse(&bytes).unwrap();
        let mut slots = Vec::new();
        for amount in [0.0, 0.37, 0.5, 0.91, 1.0] {
            let values: Vec<_> = bindings
                .parameter_min_values()
                .iter()
                .zip(bindings.parameter_max_values())
                .map(|(min, max)| min + (max - min) * amount)
                .collect();
            for band in 0..bindings.band_counts.len() {
                let mut axes = Vec::new();
                let mut stride = 1;
                for &index in bindings.band_keyform_bindings(band as i32).unwrap() {
                    let index = index as usize;
                    let keys = bindings.binding_keys(index).unwrap();
                    let interval = moc3_keyform_axis_interval(
                        keys,
                        values[bindings.binding_parameter_indices[index]],
                    )
                    .unwrap();
                    axes.push(KeyformAxis::new(
                        interval.left_index(),
                        interval.t(),
                        stride,
                    ));
                    stride *= keys.len();
                }
                bindings
                    .keyform_slots_into(band as i32, stride, &values, &mut slots)
                    .unwrap();
                let expected = expand_keyform_runtime_slots(&axes);
                assert_eq!(slots.len(), expected.len());
                for (actual, expected) in slots.iter().zip(expected) {
                    assert_eq!(actual.keyform_index, expected.flat_index());
                    assert_eq!(actual.weight.to_bits(), expected.weight().to_bits());
                }
            }
        }
    }

    #[test]
    fn moc3_keys_snap_near_pivots_and_distinguish_outside_ranges() {
        let keys = [-1.0, 0.0, 1.0];
        let interval = moc3_keyform_axis_interval(&keys, 0.0005).unwrap();
        assert_eq!(interval.t(), 1.0);
        assert!(keyform_value_is_in_range(&keys, 1.0005));
        assert!(!keyform_value_is_in_range(&keys, 1.002));
        assert!(!keyform_value_is_in_range(&keys, f32::NAN));
    }

    #[test]
    fn expands_each_parameter_binding_range_to_its_parameter() {
        // Parameter 0 owns bindings [0,1); parameter 1 owns [1,3); parameter 2
        // owns [3,4). Bindings 1 and 2 both belong to parameter 1.
        let begin = [0, 1, 3];
        let sources = expand_binding_parameter_indices(&begin, 4).unwrap();
        assert_eq!(sources, vec![0, 1, 1, 2]);
    }

    #[test]
    fn parameters_without_a_binding_repeat_the_previous_begin() {
        // Parameters 2 and 3 have no binding: their begin repeats an earlier
        // value already claimed, so they own nothing and parameter 4 owns the
        // last binding.
        let begin = [0, 1, 0, 0, 2];
        let sources = expand_binding_parameter_indices(&begin, 3).unwrap();
        assert_eq!(sources, vec![0, 1, 4]);
    }

    #[test]
    fn hiyori_binding_parameter_map_matches_layout() {
        let bytes = std::fs::read("assets/models/Hiyori/Hiyori.moc3").unwrap();
        let bindings = Moc3KeyformBindings::parse(&bytes).unwrap();

        // 70 parameters, 72 bindings: parameters 30 and 31 each own two bindings,
        // so the map diverges from the identity after binding 30.
        assert_eq!(bindings.binding_parameter_indices.len(), 72);
        assert_eq!(
            &bindings.binding_parameter_indices[30..36],
            &[30, 30, 31, 31, 32, 33]
        );
        // Bindings past the parameter count resolve to real parameters.
        assert_eq!(bindings.binding_parameter_indices[70], 68);
        assert_eq!(bindings.binding_parameter_indices[71], 69);
    }
}
