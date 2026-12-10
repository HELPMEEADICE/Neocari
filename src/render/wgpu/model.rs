//! Ordered model composition, including nested Cubism 5.3 offscreen groups.
use super::draw::WgpuDrawState;
use super::{
    WgpuClippingLayout, WgpuClippingRect, WgpuClippingResources, WgpuLive2dRenderer,
    WgpuMaskChannel, WgpuMaskParams, WgpuMaskRenderTarget, WgpuMeshBuffers, WgpuRenderError,
    WgpuTexture, WgpuTransform,
};
use crate::moc3::{Moc3BlendConfig, Moc3RenderNode, Moc3RenderPlan};
use wgpu::util::DeviceExt;

#[derive(Debug, thiserror::Error)]
pub enum WgpuModelRenderError {
    #[error(transparent)]
    Draw(#[from] WgpuRenderError),
    #[error("invalid model target size {width}x{height}")]
    InvalidSize { width: u32, height: u32 },
    #[error("model composition resources belong to another output format")]
    FormatMismatch,
    #[error("invalid or cyclic model composition plan")]
    InvalidPlan,
    #[error("model composition uniforms exceed device buffer limits")]
    UniformLimit,
}

/// Prepared mesh, clipping, and material inputs for one model frame.
#[derive(Clone, Copy)]
pub struct WgpuModelFrame<'a> {
    pub plan: &'a Moc3RenderPlan,
    pub meshes: &'a WgpuMeshBuffers,
    pub textures: &'a [WgpuTexture],
    pub clipping: &'a WgpuClippingResources,
    pub mask_target: &'a WgpuMaskRenderTarget,
    pub transform: &'a WgpuTransform,
}

pub struct WgpuModelTarget<'a> {
    pub view: &'a wgpu::TextureView,
    pub width: u32,
    pub height: u32,
    pub load: wgpu::LoadOp<wgpu::Color>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct WgpuModelRenderStats {
    /// Number of drawables rendered across model passes, including batched drawables.
    pub drawable_draws: u32,
    pub composite_draws: u32,
    pub allocated_layers: usize,
    /// Number of offscreen group mask surfaces retained by the renderer (zero or one).
    pub allocated_mask_layers: usize,
}

#[derive(Debug)]
struct Surface {
    view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
}
#[derive(Debug, Clone)]
struct Uniforms {
    buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    stride: u32,
    identity: u32,
}

// Matches Params in composite.wgsl. Compare the encoded bytes to preserve
// exact floating-point bits when deciding whether a GPU upload is necessary.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CompositeParams {
    multiply: [f32; 4],
    screen: [f32; 4],
    modes: [u32; 4],
    opacity: [f32; 4],
}

/// Color surfaces are allocated by nesting depth. Offscreen groups share a mask.
/// Resizing drops the old surfaces. A frame uploads one aligned uniform batch.
#[derive(Debug)]
pub struct WgpuModelResources {
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    layers: Vec<Surface>,
    composite_output: Option<Surface>,
    group_mask: Option<Surface>,
    uniforms: Option<Uniforms>,
    uniform_bytes: Vec<u8>,
    advanced_blends: Vec<Moc3BlendConfig>,
}

#[derive(Debug)]
pub(super) struct ModelPipelines {
    uniform_layout: wgpu::BindGroupLayout,
    composite: wgpu::RenderPipeline,
    present: wgpu::RenderPipeline,
    mask_params: WgpuMaskParams,
    transparent: Surface,
}

struct CompositionFrame<'a> {
    device: &'a wgpu::Device,
    renderer: &'a WgpuLive2dRenderer,
    inputs: WgpuModelFrame<'a>,
    pipelines: &'a ModelPipelines,
    uniforms: &'a Uniforms,
}

impl WgpuLive2dRenderer {
    /// Intermediate surfaces and uniforms are allocated on the first frame
    /// that needs offscreen composition. Pipelines are shared across models.
    pub fn create_model_resources(&self, _device: &wgpu::Device) -> WgpuModelResources {
        WgpuModelResources {
            format: self.color_format,
            width: 0,
            height: 0,
            layers: Vec::new(),
            composite_output: None,
            group_mask: None,
            uniforms: None,
            uniform_bytes: Vec::new(),
            advanced_blends: Vec::new(),
        }
    }

    fn create_model_pipelines(&self, device: &wgpu::Device) -> ModelPipelines {
        let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("live2d.model.uniforms.layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(64),
                },
                count: None,
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("live2d.model.composite.layout"),
            bind_group_layouts: &[
                Some(&self.texture_bind_group_layout),
                Some(&self.texture_bind_group_layout),
                Some(&self.texture_bind_group_layout),
                Some(&uniform_layout),
            ],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("live2d.model.composite.shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/composite.wgsl").into()),
        });
        let pipeline = |entry, blend| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("live2d.model.composite.pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: self.color_format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        ModelPipelines {
            // The transparent backdrop must sample exactly like a cleared
            // layer, including implicit channels on formats without alpha.
            transparent: create_surface(device, self, 1, 1, self.color_format),
            uniform_layout,
            composite: pipeline("fs_composite", None),
            present: pipeline(
                "fs_present",
                Some(super::live2d_blend_state(
                    crate::moc3::Moc3DrawableBlendMode::Normal,
                )),
            ),
            mask_params: self.create_mask_params(
                device,
                WgpuClippingLayout::new(
                    WgpuMaskChannel::Red,
                    WgpuClippingRect::new(0.0, 0.0, 1.0, 1.0),
                ),
            ),
        }
    }

    /// Encodes masks, nested groups, advanced blending, and final presentation.
    /// Call after updating the runtime, mesh buffers, and clipping resources.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_model(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        resources: &mut WgpuModelResources,
        frame: WgpuModelFrame<'_>,
        target: WgpuModelTarget<'_>,
    ) -> Result<WgpuModelRenderStats, WgpuModelRenderError> {
        self.encode_model_inner(device, encoder, resources, frame, target, true)
    }

    /// Encodes a model using the clipping mask atlas already in `frame.mask_target`.
    ///
    /// First populate the atlas with `encode_model` or `draw_masks_with_textures`
    /// and execute that pass before this draw. Redraw it when its clipping
    /// layouts, mask transforms, source geometry, enabled flags, or texture
    /// alpha change. Offscreen group masks are still rendered by this method.
    pub fn encode_model_with_prepared_masks(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        resources: &mut WgpuModelResources,
        frame: WgpuModelFrame<'_>,
        target: WgpuModelTarget<'_>,
    ) -> Result<WgpuModelRenderStats, WgpuModelRenderError> {
        self.encode_model_inner(device, encoder, resources, frame, target, false)
    }

    fn encode_model_inner(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        resources: &mut WgpuModelResources,
        frame: WgpuModelFrame<'_>,
        target: WgpuModelTarget<'_>,
        redraw_masks: bool,
    ) -> Result<WgpuModelRenderStats, WgpuModelRenderError> {
        if self.color_format != resources.format {
            return Err(WgpuModelRenderError::FormatMismatch);
        }
        let limit = device.limits().max_texture_dimension_2d;
        if target.width == 0 || target.height == 0 || target.width > limit || target.height > limit
        {
            return Err(WgpuModelRenderError::InvalidSize {
                width: target.width,
                height: target.height,
            });
        }
        if resources.width != target.width || resources.height != target.height {
            resources.layers.clear();
            resources.composite_output = None;
            resources.group_mask = None;
            resources.width = target.width;
            resources.height = target.height;
        }
        if redraw_masks && !frame.clipping.contexts().is_empty() {
            let mut pass = begin_pass(
                encoder,
                frame.mask_target.view(),
                wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
            );
            self.draw_masks_with_textures(&mut pass, frame.meshes, frame.clipping, frame.textures)?;
        }
        if frame.plan.offscreens.is_empty()
            && frame
                .plan
                .drawable_blends
                .iter()
                .all(|blend| !blend.is_advanced())
        {
            let mut pass = begin_pass(encoder, target.view, target.load);
            let mut stats = WgpuModelRenderStats::default();
            let mut state = WgpuDrawState::default();
            for node in &frame.plan.nodes {
                let Moc3RenderNode::Drawable(index) = *node else {
                    return Err(WgpuModelRenderError::InvalidPlan);
                };
                let blend = *frame
                    .plan
                    .drawable_blends
                    .get(index)
                    .ok_or(WgpuModelRenderError::InvalidPlan)?;
                stats.drawable_draws += u32::from(self.draw_model_drawable(
                    &mut pass,
                    &mut state,
                    frame.meshes,
                    index,
                    frame.textures,
                    frame.clipping,
                    frame.mask_target,
                    frame.transform,
                    simple_blend_mode(blend),
                )?);
            }
            state.flush(&mut pass, frame.meshes);
            stats.allocated_layers = resources.layers.len();
            stats.allocated_mask_layers = usize::from(resources.group_mask.is_some());
            return Ok(stats);
        }
        resources.ensure_layer(device, self, 0);
        let pipelines = self
            .model_pipelines
            .get_or_init(|| self.create_model_pipelines(device));
        let uniforms =
            resources.uniforms(device, encoder, &pipelines.uniform_layout, frame.plan)?;
        let composition = CompositionFrame {
            device,
            renderer: self,
            inputs: frame,
            pipelines,
            uniforms: &uniforms,
        };
        let mut stats = WgpuModelRenderStats::default();
        resources.render_nodes(encoder, &composition, &frame.plan.nodes, 0, &mut stats)?;
        {
            let mut pass = begin_pass(encoder, target.view, target.load);
            pass.set_pipeline(&pipelines.present);
            let layer = &resources.layers[0];
            pass.set_bind_group(0, &layer.bind_group, &[]);
            pass.set_bind_group(1, &pipelines.transparent.bind_group, &[]);
            pass.set_bind_group(2, &pipelines.transparent.bind_group, &[]);
            pass.set_bind_group(3, &uniforms.bind_group, &[uniforms.identity]);
            pass.draw(0..3, 0..1);
        }
        stats.allocated_layers = resources.layers.len();
        stats.allocated_mask_layers = usize::from(resources.group_mask.is_some());
        Ok(stats)
    }
}

impl WgpuModelResources {
    fn ensure_layer(&mut self, device: &wgpu::Device, renderer: &WgpuLive2dRenderer, depth: usize) {
        while self.layers.len() <= depth {
            self.layers.push(create_surface(
                device,
                renderer,
                self.width,
                self.height,
                self.format,
            ));
        }
    }

    fn uniforms(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        layout: &wgpu::BindGroupLayout,
        plan: &Moc3RenderPlan,
    ) -> Result<Uniforms, WgpuModelRenderError> {
        let stride = 64u32.div_ceil(device.limits().min_uniform_buffer_offset_alignment)
            * device.limits().min_uniform_buffer_offset_alignment;
        // Simple drawables use the fixed-function pipeline. Advanced drawables
        // with the same blend modes use identical composite parameters.
        self.advanced_blends.clear();
        for &blend in &plan.drawable_blends {
            if blend.is_advanced() && !self.advanced_blends.contains(&blend) {
                self.advanced_blends.push(blend);
            }
        }
        let count = plan
            .offscreens
            .len()
            .checked_add(self.advanced_blends.len())
            .and_then(|n| n.checked_add(1))
            .ok_or(WgpuModelRenderError::UniformLimit)?;
        let len = (stride as usize)
            .checked_mul(count)
            .ok_or(WgpuModelRenderError::UniformLimit)?;
        if len as u64 > device.limits().max_buffer_size || len > u32::MAX as usize {
            return Err(WgpuModelRenderError::UniformLimit);
        }
        let mut changed = self.uniform_bytes.len() != len;
        self.uniform_bytes.resize(len, 0);
        let bytes = &mut self.uniform_bytes;
        let mut encode = |index: usize,
                          blend: Moc3BlendConfig,
                          opacity: f32,
                          multiply: [f32; 3],
                          screen: [f32; 3],
                          masked: bool,
                          inverted: bool| {
            let params = CompositeParams {
                multiply: [multiply[0], multiply[1], multiply[2], 0.0],
                screen: [screen[0], screen[1], screen[2], 0.0],
                modes: [
                    blend.color as u32,
                    blend.alpha as u32,
                    u32::from(masked),
                    u32::from(inverted),
                ],
                opacity: [opacity, 0.0, 0.0, 0.0],
            };
            let offset = index * stride as usize;
            let row = &mut bytes[offset..offset + size_of::<CompositeParams>()];
            let next = bytemuck::bytes_of(&params);
            if row != next {
                row.copy_from_slice(next);
                changed = true;
            }
        };
        for (i, s) in plan.offscreens.iter().enumerate() {
            encode(
                i,
                s.blend,
                s.opacity,
                s.multiply_color,
                s.screen_color,
                !s.masks.is_empty(),
                s.inverted_mask,
            );
        }
        for (i, &blend) in self.advanced_blends.iter().enumerate() {
            encode(
                plan.offscreens.len() + i,
                blend,
                1.0,
                [1.0; 3],
                [0.0; 3],
                false,
                false,
            );
        }
        encode(
            count - 1,
            Default::default(),
            1.0,
            [1.0; 3],
            [0.0; 3],
            false,
            false,
        );
        let identity = (count as u32 - 1) * stride;
        if let Some(uniforms) = self.uniforms.as_mut()
            && uniforms.buffer.size() >= len as u64
        {
            if changed {
                // Record the upload in this encoder so multiple model encodes
                // before queue submission retain their own uniform values.
                let staging = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("live2d.model.uniforms.staging"),
                    contents: bytes,
                    usage: wgpu::BufferUsages::COPY_SRC,
                });
                encoder.copy_buffer_to_buffer(&staging, 0, &uniforms.buffer, 0, len as u64);
            }
            uniforms.identity = identity;
            return Ok(uniforms.clone());
        }
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("live2d.model.uniforms"),
            contents: bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("live2d.model.uniforms.bind_group"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(64),
                }),
            }],
        });
        let uniforms = Uniforms {
            buffer,
            bind_group,
            stride,
            identity,
        };
        self.uniforms = Some(uniforms.clone());
        Ok(uniforms)
    }

    fn render_nodes(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        composition: &CompositionFrame<'_>,
        nodes: &[Moc3RenderNode],
        depth: usize,
        stats: &mut WgpuModelRenderStats,
    ) -> Result<(), WgpuModelRenderError> {
        let CompositionFrame {
            device,
            renderer,
            inputs: frame,
            uniforms,
            ..
        } = *composition;
        if depth > frame.plan.offscreens.len() + 1 {
            return Err(WgpuModelRenderError::InvalidPlan);
        }
        // Clear alongside the first draw, or supply a transparent backdrop
        // if the first operation on this layer is itself a composite.
        let mut has_backdrop = false;
        let mut index = 0;
        while index < nodes.len() {
            if let Moc3RenderNode::Drawable(i) = nodes[index] {
                let blend = *frame
                    .plan
                    .drawable_blends
                    .get(i)
                    .ok_or(WgpuModelRenderError::InvalidPlan)?;
                if !blend.is_advanced() {
                    let load = if has_backdrop {
                        wgpu::LoadOp::Load
                    } else {
                        wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                    };
                    let mut pass = begin_pass(encoder, &self.layers[depth].view, load);
                    has_backdrop = true;
                    let mut state = WgpuDrawState::default();
                    while let Some(Moc3RenderNode::Drawable(i)) = nodes.get(index) {
                        if frame
                            .plan
                            .drawable_blends
                            .get(*i)
                            .ok_or(WgpuModelRenderError::InvalidPlan)?
                            .is_advanced()
                        {
                            break;
                        }
                        let blend = simple_blend_mode(frame.plan.drawable_blends[*i]);
                        stats.drawable_draws += u32::from(renderer.draw_model_drawable(
                            &mut pass,
                            &mut state,
                            frame.meshes,
                            *i,
                            frame.textures,
                            frame.clipping,
                            frame.mask_target,
                            frame.transform,
                            blend,
                        )?);
                        index += 1;
                    }
                    state.flush(&mut pass, frame.meshes);
                    continue;
                }
                self.ensure_layer(device, renderer, depth + 1);
                {
                    let mut pass = begin_pass(
                        encoder,
                        &self.layers[depth + 1].view,
                        wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    );
                    let mut state = WgpuDrawState::default();
                    stats.drawable_draws += u32::from(renderer.draw_model_drawable(
                        &mut pass,
                        &mut state,
                        frame.meshes,
                        i,
                        frame.textures,
                        frame.clipping,
                        frame.mask_target,
                        frame.transform,
                        crate::moc3::Moc3DrawableBlendMode::Normal,
                    )?);
                    state.flush(&mut pass, frame.meshes);
                }
                let slot = self
                    .advanced_blends
                    .iter()
                    .position(|&config| config == blend)
                    .ok_or(WgpuModelRenderError::InvalidPlan)?;
                self.composite(
                    encoder,
                    composition,
                    depth,
                    has_backdrop,
                    (frame.plan.offscreens.len() + slot) as u32 * uniforms.stride,
                    false,
                );
                has_backdrop = true;
                stats.composite_draws += 1;
            } else if let Moc3RenderNode::Offscreen(i) = nodes[index] {
                let group = frame
                    .plan
                    .offscreens
                    .get(i)
                    .ok_or(WgpuModelRenderError::InvalidPlan)?;
                if group.enabled && group.opacity > 0.0 {
                    self.ensure_layer(device, renderer, depth + 1);
                    self.render_nodes(encoder, composition, &group.nodes, depth + 1, stats)?;
                    // The descendants have consumed their masks. Render this
                    // group's mask into the same surface just before sampling it.
                    let masked = !group.masks.is_empty();
                    if masked {
                        self.render_group_mask(encoder, composition, &group.masks)?;
                    }
                    self.composite(
                        encoder,
                        composition,
                        depth,
                        has_backdrop,
                        i as u32 * uniforms.stride,
                        masked,
                    );
                    has_backdrop = true;
                    stats.composite_draws += 1;
                }
            }
            index += 1;
        }
        if !has_backdrop {
            // Empty or disabled groups still composite a transparent source.
            let _ = begin_pass(
                encoder,
                &self.layers[depth].view,
                wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
            );
        }
        Ok(())
    }

    fn render_group_mask(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        composition: &CompositionFrame<'_>,
        masks: &[i32],
    ) -> Result<(), WgpuModelRenderError> {
        let CompositionFrame {
            device,
            renderer,
            inputs: frame,
            pipelines,
            ..
        } = *composition;
        // The composite shader samples red at full target resolution.
        let mask = self.group_mask.get_or_insert_with(|| {
            create_surface(
                device,
                renderer,
                self.width,
                self.height,
                wgpu::TextureFormat::R8Unorm,
            )
        });
        let mut pass = begin_pass(
            encoder,
            &mask.view,
            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
        );
        pass.set_pipeline(renderer.group_mask_pipeline(frame.meshes.material_buffer().is_some()));
        pass.set_bind_group(1, frame.transform.bind_group(), &[]);
        pass.set_bind_group(2, pipelines.mask_params.bind_group(), &[]);
        let mut state = WgpuDrawState::default();
        for &raw in masks {
            let index = usize::try_from(raw).map_err(|_| WgpuModelRenderError::InvalidPlan)?;
            let d = frame
                .meshes
                .drawables()
                .get(index)
                .ok_or(WgpuModelRenderError::InvalidPlan)?;
            if !d.info().is_enabled() || d.is_empty() {
                continue;
            }
            state.push_mask(&mut pass, frame.meshes, index, d, |texture_index| {
                usize::try_from(texture_index)
                    .ok()
                    .and_then(|i| frame.textures.get(i))
                    .map(WgpuTexture::bind_group)
                    .ok_or(WgpuRenderError::MissingTexture { texture_index })
            })?;
        }
        state.flush(&mut pass, frame.meshes);
        Ok(())
    }

    fn composite(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        composition: &CompositionFrame<'_>,
        depth: usize,
        has_backdrop: bool,
        offset: u32,
        masked: bool,
    ) {
        let CompositionFrame {
            device,
            renderer,
            pipelines,
            uniforms,
            ..
        } = *composition;
        let backdrop = if has_backdrop {
            let spare = self.composite_output.get_or_insert_with(|| {
                create_surface(device, renderer, self.width, self.height, self.format)
            });
            // Keep the current backdrop for sampling while the composite
            // writes every output pixel into the spare surface.
            std::mem::swap(&mut self.layers[depth], spare);
            &*spare
        } else {
            &pipelines.transparent
        };
        let mut pass = begin_pass(
            encoder,
            &self.layers[depth].view,
            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
        );
        pass.set_pipeline(&pipelines.composite);
        pass.set_bind_group(0, &self.layers[depth + 1].bind_group, &[]);
        pass.set_bind_group(1, &backdrop.bind_group, &[]);
        let mask = if masked {
            self.group_mask.as_ref().unwrap()
        } else {
            &pipelines.transparent
        };
        pass.set_bind_group(2, &mask.bind_group, &[]);
        pass.set_bind_group(3, &uniforms.bind_group, &[offset]);
        pass.draw(0..3, 0..1);
    }
}

fn create_surface(
    device: &wgpu::Device,
    renderer: &WgpuLive2dRenderer,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> Surface {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("live2d.model.layer"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    let bind_group = renderer.create_texture_bind_group(device, &view);
    Surface { view, bind_group }
}

fn begin_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
) -> wgpu::RenderPass<'a> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("live2d.model.pass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

fn simple_blend_mode(blend: Moc3BlendConfig) -> crate::moc3::Moc3DrawableBlendMode {
    use crate::moc3::{Moc3ColorBlendMode as Color, Moc3DrawableBlendMode as Mode};
    match blend.color {
        Color::PremultipliedAdd => Mode::Additive,
        Color::PremultipliedMultiply => Mode::Multiplicative,
        _ => Mode::Normal,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moc3::Moc3ColorBlendMode;

    #[test]
    fn uniform_buffer_is_reused_until_the_plan_outgrows_it() {
        let (device, _queue) = wgpu::Device::noop(&Default::default());
        let renderer = WgpuLive2dRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        let mut resources = renderer.create_model_resources(&device);
        let pipelines = renderer.create_model_pipelines(&device);
        let layout = &pipelines.uniform_layout;
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut plan = Moc3RenderPlan {
            nodes: vec![],
            offscreens: vec![],
            drawable_blends: vec![Default::default(); 128],
        };
        let first = resources
            .uniforms(&device, &mut encoder, layout, &plan)
            .unwrap();
        assert_eq!(first.buffer.size(), u64::from(first.stride));
        let unchanged = resources
            .uniforms(&device, &mut encoder, layout, &plan)
            .unwrap();
        assert_eq!(first.buffer, unchanged.buffer);
        assert_eq!(first.bind_group, unchanged.bind_group);
        for blend in &mut plan.drawable_blends {
            blend.color = Moc3ColorBlendMode::Lighten;
        }
        let grown = resources
            .uniforms(&device, &mut encoder, layout, &plan)
            .unwrap();
        assert_ne!(first.buffer, grown.buffer);
        assert_eq!(grown.buffer.size(), 2 * u64::from(first.stride));
        for blend in &mut plan.drawable_blends {
            blend.color = Moc3ColorBlendMode::Overlay;
        }
        let changed = resources
            .uniforms(&device, &mut encoder, layout, &plan)
            .unwrap();
        assert_eq!(grown.buffer, changed.buffer);
        assert_eq!(grown.bind_group, changed.bind_group);
        plan.drawable_blends.clear();
        let shrunk = resources
            .uniforms(&device, &mut encoder, layout, &plan)
            .unwrap();
        assert_eq!(grown.buffer, shrunk.buffer);
        assert_eq!(shrunk.identity, 0);
        let _ = encoder.finish();
    }
}
