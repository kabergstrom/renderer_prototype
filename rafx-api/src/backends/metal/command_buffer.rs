use crate::metal::{
    ArgumentBufferData, BarrierFlagsMetal, RafxBufferMetal, RafxCommandPoolMetal,
    RafxDescriptorSetArrayMetal, RafxDescriptorSetHandleMetal, RafxIndirectCountMetal,
    RafxIndirectCountRunMetal, RafxPipelineMetal,
    RafxQueryPoolMetal, RafxQueueMetal, RafxRootSignatureMetal, RafxTextureMetal,
};
use crate::{
    RafxBufferBarrier, RafxCmdCopyBufferToBufferParams, RafxCmdCopyBufferToTextureParams,
    RafxCmdCopyTextureToBufferParams, RafxCmdCopyTextureToTextureParams,
    RafxColorRenderTargetBinding, RafxCommandBufferDef, RafxDepthStencilRenderTargetBinding,
    RafxDescriptorIndex, RafxDrawIndexedIndirectCommand, RafxDrawIndirectCommand, RafxExtents3D,
    RafxIndexBufferBinding, RafxIndexType, RafxLoadOp, RafxPipelineType, RafxResourceState,
    RafxResult, RafxShaderStageFlags, RafxTextureBarrier, RafxVertexBufferBinding,
};
use fnv::FnvHashSet;
use metal_rs::foreign_types::{ForeignType, ForeignTypeRef};
use metal_rs::{
    BlitCommandEncoder, MTLBlitOption, MTLIndexType, MTLOrigin, MTLPrimitiveType, MTLRenderStages,
    MTLResourceUsage, MTLScissorRect, MTLSize, MTLViewport,
};
use rafx_base::trust_cell::TrustCell;

// Mutable state stored in a lock. (Hopefully we can optimize away the lock later)
#[derive(Debug)]
pub struct RafxCommandBufferMetalInner {
    render_targets_to_make_readable: FnvHashSet<RafxTextureMetal>,
    command_buffer: Option<metal_rs::CommandBuffer>,
    render_encoder: Option<metal_rs::RenderCommandEncoder>,
    compute_encoder: Option<metal_rs::ComputeCommandEncoder>,
    blit_encoder: Option<metal_rs::BlitCommandEncoder>,
    current_index_buffer: Option<metal_rs::Buffer>,
    current_index_buffer_byte_offset: u64,
    current_index_buffer_type: MTLIndexType,
    current_index_buffer_stride: u32,
    last_pipeline_type: Option<RafxPipelineType>,
    primitive_type: MTLPrimitiveType,
    current_render_targets_width: u32,
    current_render_targets_height: u32,

    // Thread group size for compute
    threads_per_compute_threadgroup: MTLSize,

    // Tracks thread group size for mesh-shader based render pipelines
    threads_per_object_threadgroup: MTLSize,
    threads_per_mesh_threadgroup: MTLSize,

    group_debug_name_stack: Vec<String>,
    debug_names_enabled: bool,

    // The dynamic offsets buffer (crate::msl_dynamic_offset_index): the offset of every buffer
    // slot, as the last bind of its set left it. Set with set_*_bytes before a draw or dispatch
    // when dirty (a set bind, a pipeline bind or a new encoder since the last one).
    dynamic_offsets: [u32; DYNAMIC_OFFSET_SLOTS],
    // Slots the bound pipeline's shaders read.
    dynamic_offsets_len: u32,
    dynamic_offsets_dirty: bool,

    // Between cmd_begin_render_pass and cmd_end_render_pass (the render encoder outlives it
    // until the next encoder).
    in_render_pass: bool,
    // Timestamps written in the current render pass, sampled when it ends: a render encoder
    // can't be sampled in the middle.
    pending_timestamps: Vec<(RafxQueryPoolMetal, u32)>,
}

const DYNAMIC_OFFSET_SLOTS: usize =
    crate::MAX_DESCRIPTOR_SET_LAYOUTS * crate::MSL_DYNAMIC_OFFSET_BINDINGS_PER_SET as usize;

unsafe impl Send for RafxCommandBufferMetalInner {}
unsafe impl Sync for RafxCommandBufferMetalInner {}

#[derive(Debug)]
pub struct RafxCommandBufferMetal {
    queue: RafxQueueMetal,
    // Boxed: metal-rs makes its object types with a proc macro (foreign-types),
    // and behind a pointer they leave this type's layout readable to tools that
    // lay out types from source without expanding proc macros (rust-analyzer
    // without a proc-macro server).
    inner: Box<TrustCell<RafxCommandBufferMetalInner>>,
}

impl RafxCommandBufferMetal {
    pub fn metal_command_buffer(&self) -> Option<&metal_rs::CommandBufferRef> {
        let ptr = self
            .inner
            .borrow()
            .command_buffer
            .as_ref()
            .map(|x| x.as_ptr());
        ptr.map(|x| unsafe { metal_rs::CommandBufferRef::from_ptr(x) })
    }

    pub fn metal_render_encoder(&self) -> Option<&metal_rs::RenderCommandEncoderRef> {
        let ptr = self
            .inner
            .borrow()
            .render_encoder
            .as_ref()
            .map(|x| x.as_ptr());
        ptr.map(|x| unsafe { metal_rs::RenderCommandEncoderRef::from_ptr(x) })
    }

    pub fn metal_compute_encoder(&self) -> Option<&metal_rs::ComputeCommandEncoderRef> {
        let ptr = self
            .inner
            .borrow()
            .compute_encoder
            .as_ref()
            .map(|x| x.as_ptr());
        ptr.map(|x| unsafe { metal_rs::ComputeCommandEncoderRef::from_ptr(x) })
    }

    pub fn metal_blit_encoder(&self) -> Option<&metal_rs::BlitCommandEncoderRef> {
        let ptr = self
            .inner
            .borrow()
            .blit_encoder
            .as_ref()
            .map(|x| x.as_ptr());
        ptr.map(|x| unsafe { metal_rs::BlitCommandEncoderRef::from_ptr(x) })
    }

    pub(crate) fn clear_command_buffer(&self) {
        self.inner.borrow_mut().command_buffer = None;
    }

    pub fn new(
        command_pool: &RafxCommandPoolMetal,
        _command_buffer_def: &RafxCommandBufferDef,
    ) -> RafxResult<RafxCommandBufferMetal> {
        let inner = RafxCommandBufferMetalInner {
            render_targets_to_make_readable: Default::default(),
            command_buffer: None,
            render_encoder: None,
            compute_encoder: None,
            blit_encoder: None,
            last_pipeline_type: None,
            primitive_type: MTLPrimitiveType::Triangle,
            current_render_targets_width: 0,
            current_render_targets_height: 0,
            threads_per_compute_threadgroup: MTLSize::default(),
            threads_per_object_threadgroup: MTLSize::default(),
            threads_per_mesh_threadgroup: MTLSize::default(),
            current_index_buffer: None,
            current_index_buffer_byte_offset: 0,
            current_index_buffer_type: MTLIndexType::UInt16,
            current_index_buffer_stride: 0,
            group_debug_name_stack: Default::default(),
            debug_names_enabled: command_pool
                .device_context()
                .device_info()
                .debug_names_enabled,
            dynamic_offsets: [0; DYNAMIC_OFFSET_SLOTS],
            dynamic_offsets_len: 0,
            dynamic_offsets_dirty: false,
            in_render_pass: false,
            pending_timestamps: Vec::new(),
        };

        Ok(RafxCommandBufferMetal {
            queue: command_pool.queue().clone(),
            inner: Box::new(TrustCell::new(inner)),
        })
    }

    pub fn begin(&self) -> RafxResult<()> {
        objc::rc::autoreleasepool(|| {
            let mut inner = self.inner.borrow_mut();
            let command_buffer = if inner.debug_names_enabled {
                // With debug names, a failed command buffer reports each encoder's execution
                // status (its label and debug groups), naming the one that faulted.
                new_command_buffer_reporting_encoder_status(self.queue.metal_queue())
            } else {
                self.queue.metal_queue().new_command_buffer().to_owned()
            };
            inner.command_buffer = Some(command_buffer);
            inner.last_pipeline_type = None;
            inner.dynamic_offsets = [0; DYNAMIC_OFFSET_SLOTS];
            inner.dynamic_offsets_len = 0;
            inner.dynamic_offsets_dirty = false;
            inner.in_render_pass = false;
            inner.pending_timestamps.clear();
            Ok(())
        })
    }

    pub fn end(&self) -> RafxResult<()> {
        objc::rc::autoreleasepool(|| self.end_current_encoders(true))
    }

    pub fn return_to_pool(&self) -> RafxResult<()> {
        // Returning to pool means the command buffer no longer needs to stay valid, so drop the
        // current one
        self.inner.borrow_mut().command_buffer = None;
        Ok(())
    }

    pub fn cmd_begin_render_pass(
        &self,
        color_targets: &[RafxColorRenderTargetBinding],
        depth_target: Option<RafxDepthStencilRenderTargetBinding>,
    ) -> RafxResult<()> {
        // if self.has_active_renderpass.load(Ordering::Relaxed) {
        //     self.cmd_end_render_pass()?;
        // }

        if color_targets.is_empty() && depth_target.is_none() {
            Err("No color or depth target supplied to cmd_begin_render_pass")?;
        }

        let mut extents = RafxExtents3D::default();

        let result: RafxResult<()> = objc::rc::autoreleasepool(|| {
            let descriptor = metal_rs::RenderPassDescriptor::new();

            let mut inner = self.inner.borrow_mut();
            for (i, color_target) in color_targets.iter().enumerate() {
                let color_descriptor = descriptor.color_attachments().object_at(i as _).unwrap();
                let texture = color_target.texture.metal_texture().unwrap();

                // Ensure current_render_targets_width/current_render_targets_depth are set
                extents = texture.texture_def().extents;
                inner.current_render_targets_width = extents.width;
                inner.current_render_targets_height = extents.height;

                color_descriptor.set_texture(Some(texture.metal_texture()));
                color_descriptor.set_level(color_target.mip_slice.unwrap_or(0) as _);
                if color_target.array_slice.is_some() {
                    if texture.texture_def().extents.depth > 1 {
                        color_descriptor.set_depth_plane(color_target.array_slice.unwrap() as _);
                    } else {
                        color_descriptor.set_slice(color_target.array_slice.unwrap() as _);
                    }
                }

                color_descriptor.set_load_action(color_target.load_op.into());
                let store_action =
                    super::util::color_render_target_binding_mtl_store_op(color_target);
                color_descriptor.set_store_action(store_action);

                if color_target.load_op == RafxLoadOp::Clear {
                    color_descriptor.set_clear_color(color_target.clear_value.into());
                }

                if let Some(resolve_target) = color_target.resolve_target {
                    color_descriptor.set_resolve_texture(Some(
                        resolve_target.metal_texture().unwrap().metal_texture(),
                    ));
                    color_descriptor
                        .set_resolve_level(color_target.resolve_mip_slice.unwrap_or(0) as _);
                    color_descriptor.set_resolve_slice(color_target.array_slice.unwrap_or(0) as _);
                }
            }

            if let Some(depth_target) = depth_target {
                let depth_descriptor = descriptor.depth_attachment().unwrap();
                let texture = depth_target.texture.metal_texture().unwrap();

                // Ensure current_render_targets_width/current_render_targets_depth are set
                extents = depth_target.texture.texture_def().extents;
                inner.current_render_targets_width = extents.width;
                inner.current_render_targets_height = extents.height;

                depth_descriptor.set_texture(Some(texture.metal_texture()));
                depth_descriptor.set_level(depth_target.mip_slice.unwrap_or(0) as _);
                depth_descriptor.set_slice(depth_target.array_slice.unwrap_or(0) as _);
                depth_descriptor.set_load_action(depth_target.depth_load_op.into());
                depth_descriptor.set_store_action(depth_target.depth_store_op.into());

                if depth_target.depth_load_op == RafxLoadOp::Clear {
                    depth_descriptor.set_clear_depth(depth_target.clear_value.depth as f64);
                }

                let has_stencil = texture.texture_def().format.has_stencil();
                if has_stencil {
                    let stencil_descriptor = descriptor.stencil_attachment().unwrap();
                    stencil_descriptor.set_texture(Some(texture.metal_texture()));
                    stencil_descriptor.set_level(depth_target.mip_slice.unwrap_or(0) as _);
                    stencil_descriptor.set_slice(depth_target.array_slice.unwrap_or(0) as _);
                    stencil_descriptor.set_load_action(depth_target.stencil_load_op.into());
                    stencil_descriptor.set_store_action(depth_target.stencil_store_op.into());
                } else {
                    //let stencil_descriptor = descriptor.stencil_attachment().unwrap();
                    //stencil_descriptor.set_load_action(RafxStoreOp::DontCare.into());
                    //stencil_descriptor.set_store_action(RafxStoreOp::DontCare.into());
                }
            } else {
                // let depth_descriptor = descriptor.depth_attachment().unwrap();
                // depth_descriptor.set_load_action(RafxStoreOp::DontCare.into());
                // depth_descriptor.set_store_action(RafxStoreOp::DontCare.into());
                // let stencil_descriptor = descriptor.stencil_attachment().unwrap();
                // stencil_descriptor.set_load_action(RafxStoreOp::DontCare.into());
                // stencil_descriptor.set_store_action(RafxStoreOp::DontCare.into());
            }

            // end encoders
            Self::do_end_current_encoders(&self.queue, &mut *inner, false)?;
            let render_encoder = inner
                .command_buffer
                .as_ref()
                .unwrap()
                .new_render_command_encoder(descriptor);

            if inner.debug_names_enabled {
                for group_debug_name in &inner.group_debug_name_stack {
                    render_encoder.push_debug_group(group_debug_name);
                }

                if let Some(label) = inner.group_debug_name_stack.last() {
                    render_encoder.set_label(label);
                }
            }

            inner.render_encoder = Some(render_encoder.to_owned());
            inner.in_render_pass = true;
            inner.dynamic_offsets_dirty = true;
            self.wait_for_barriers(&*inner)?;
            // set heaps?

            Ok(())
        });
        result?;

        self.cmd_set_viewport(
            0.0,
            0.0,
            extents.width as f32,
            extents.height as f32,
            0.0,
            1.0,
        )?;

        self.cmd_set_scissor(0, 0, extents.width, extents.height)
    }

    pub fn end_current_encoders(
        &self,
        force_barrier: bool,
    ) -> RafxResult<()> {
        Self::do_end_current_encoders(&self.queue, &mut *self.inner.borrow_mut(), force_barrier)
    }

    pub fn do_end_current_encoders(
        queue: &RafxQueueMetal,
        inner: &mut RafxCommandBufferMetalInner,
        force_barrier: bool,
    ) -> RafxResult<()> {
        let barrier_flags = queue.barrier_flags();

        if let Some(render_encoder) = inner.render_encoder.take() {
            if !barrier_flags.is_empty() || force_barrier {
                render_encoder.update_fence(queue.metal_fence(), MTLRenderStages::Fragment);
                queue.add_barrier_flags(BarrierFlagsMetal::FENCE);
            }

            render_encoder.end_encoding();
        } else if let Some(compute_encoder) = inner.compute_encoder.take() {
            if !barrier_flags.is_empty() || force_barrier {
                compute_encoder.update_fence(queue.metal_fence());
                queue.add_barrier_flags(BarrierFlagsMetal::FENCE);
            }

            compute_encoder.end_encoding();
        } else if let Some(blit_encoder) = inner.blit_encoder.take() {
            if !barrier_flags.is_empty() || force_barrier {
                blit_encoder.update_fence(queue.metal_fence());
                queue.add_barrier_flags(BarrierFlagsMetal::FENCE);
            }

            blit_encoder.end_encoding();
        }

        Ok(())
    }

    fn wait_for_barriers(
        &self,
        inner: &RafxCommandBufferMetalInner,
    ) -> RafxResult<()> {
        let barrier_flags = self.queue.barrier_flags();
        if barrier_flags.is_empty() {
            return Ok(());
        }

        //TODO: Add support for memory barriers to metal_rs so this can be more fine-grained
        // (use memoryBarrierWithScope)

        if let Some(render_encoder) = &inner.render_encoder {
            render_encoder.wait_for_fence(self.queue.metal_fence(), MTLRenderStages::Vertex);
        } else if let Some(compute_encoder) = &inner.compute_encoder {
            compute_encoder.wait_for_fence(self.queue.metal_fence());
        } else if let Some(blit_encoder) = &inner.blit_encoder {
            blit_encoder.wait_for_fence(self.queue.metal_fence());
        }

        self.queue.clear_barrier_flags();
        Ok(())
    }

    pub fn cmd_end_render_pass(&self) -> RafxResult<()> {
        // The encoder itself ends with the next one
        let mut inner = self.inner.borrow_mut();
        inner.in_render_pass = false;
        let pending = std::mem::take(&mut inner.pending_timestamps);
        drop(inner);
        let mut sampled: Vec<(RafxQueryPoolMetal, u32)> = Vec::new();
        for (pool, query) in pending {
            let source = sampled
                .iter()
                .find(|(p, _)| {
                    p.metal_counter_sample_buffer() as *const _
                        == pool.metal_counter_sample_buffer() as *const _
                })
                .map(|&(_, source)| source);
            match source {
                Some(source) => pool.set_source(query, source),
                None => {
                    objc::rc::autoreleasepool(|| self.sample_timestamp(&pool, query))?;
                    sampled.push((pool, query));
                }
            }
        }
        Ok(())
    }

    pub fn cmd_reset_query_pool(
        &self,
        query_pool: &RafxQueryPoolMetal,
    ) -> RafxResult<()> {
        // Nothing on the GPU timeline: a sample overwrites its slot.
        query_pool.reset();
        Ok(())
    }

    /// Apple GPUs sample counters only at encoder boundaries: outside a render pass this ends
    /// the current encoder and samples the end of a little blit encoder of its own, which waits
    /// for everything before it; inside one, the sample waits for the pass's end.
    pub fn cmd_write_timestamp(
        &self,
        query_pool: &RafxQueryPoolMetal,
        query_index: u32,
    ) -> RafxResult<()> {
        let mut inner = self.inner.borrow_mut();
        if inner.in_render_pass {
            inner
                .pending_timestamps
                .push((query_pool.clone(), query_index));
            return Ok(());
        }
        drop(inner);
        objc::rc::autoreleasepool(|| self.sample_timestamp(query_pool, query_index))
    }

    fn sample_timestamp(
        &self,
        query_pool: &RafxQueryPoolMetal,
        query_index: u32,
    ) -> RafxResult<()> {
        let mut inner = self.inner.borrow_mut();
        // The previous encoder signals the fence as it ends, the stamp's waits on it.
        let barrier_flags = self.queue.barrier_flags();
        Self::do_end_current_encoders(&self.queue, &mut *inner, true)?;

        let descriptor = metal_rs::BlitPassDescriptor::new();
        let attachment = descriptor
            .sample_buffer_attachments()
            .object_at(0)
            .ok_or("no metal blit pass sample buffer attachment")?;
        attachment.set_sample_buffer(query_pool.metal_counter_sample_buffer());
        attachment.set_start_of_encoder_sample_index(metal_rs::COUNTER_DONT_SAMPLE);
        attachment.set_end_of_encoder_sample_index(query_index as u64);
        let encoder = inner
            .command_buffer
            .as_ref()
            .unwrap()
            .blit_command_encoder_with_descriptor(descriptor)
            .to_owned();
        if inner.debug_names_enabled {
            encoder.set_label("timestamp");
        }
        encoder.wait_for_fence(self.queue.metal_fence());
        self.queue.clear_barrier_flags();
        // Work, so the encoder (and its sample) isn't dropped.
        encoder.fill_buffer(query_pool.scratch(), metal_rs::NSRange::new(0, 4), 0);
        inner.blit_encoder = Some(encoder);
        // The barriers recorded before the stamp still hold for the work after it: carry them
        // over (the stamp signals the fence as it ends).
        self.queue.add_barrier_flags(barrier_flags);
        Self::do_end_current_encoders(&self.queue, &mut *inner, false)?;
        query_pool.set_source(query_index, query_index);
        Ok(())
    }

    pub fn cmd_set_viewport(
        &self,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        depth_min: f32,
        depth_max: f32,
    ) -> RafxResult<()> {
        self.inner
            .borrow()
            .render_encoder
            .as_ref()
            .unwrap()
            .set_viewport(MTLViewport {
                originX: x as _,
                originY: y as _,
                width: width as _,
                height: height as _,
                znear: depth_min as _,
                zfar: depth_max as _,
            });

        Ok(())
    }

    pub fn cmd_set_scissor(
        &self,
        mut x: u32,
        mut y: u32,
        mut width: u32,
        mut height: u32,
    ) -> RafxResult<()> {
        let inner = self.inner.borrow();
        let max_x = inner.current_render_targets_width;
        let max_y = inner.current_render_targets_height;

        x = x.min(max_x);
        y = y.min(max_y);
        width = width.min(max_x - x);
        height = height.min(max_y - y);

        inner
            .render_encoder
            .as_ref()
            .unwrap()
            .set_scissor_rect(MTLScissorRect {
                x: x as _,
                y: y as _,
                width: width as _,
                height: height as _,
            });

        Ok(())
    }

    pub fn cmd_set_stencil_reference_value(
        &self,
        value: u32,
    ) -> RafxResult<()> {
        self.inner
            .borrow()
            .render_encoder
            .as_ref()
            .unwrap()
            .set_stencil_reference_value(value);
        Ok(())
    }

    pub fn cmd_bind_pipeline(
        &self,
        pipeline: &RafxPipelineMetal,
    ) -> RafxResult<()> {
        objc::rc::autoreleasepool(|| {
            let mut inner = self.inner.borrow_mut();
            let last_pipeline_type = inner.last_pipeline_type;
            inner.last_pipeline_type = Some(pipeline.pipeline_type());

            let barrier_required = last_pipeline_type != Some(pipeline.pipeline_type());

            inner.dynamic_offsets_len = pipeline
                .root_signature()
                .metal_root_signature()
                .unwrap()
                .inner
                .dynamic_offsets_len;
            inner.dynamic_offsets_dirty = true;

            match pipeline.pipeline_type() {
                RafxPipelineType::Graphics => {
                    let render_encoder = inner.render_encoder.as_ref().unwrap();
                    let render_encoder_info = pipeline.render_encoder_info.as_ref().unwrap();
                    render_encoder
                        .set_render_pipeline_state(pipeline.metal_render_pipeline().unwrap());
                    render_encoder.set_cull_mode(render_encoder_info.mtl_cull_mode);
                    render_encoder
                        .set_front_facing_winding(render_encoder_info.mtl_front_facing_winding);
                    render_encoder
                        .set_triangle_fill_mode(render_encoder_info.mtl_triangle_fill_mode);
                    render_encoder.set_depth_bias(
                        render_encoder_info.mtl_depth_bias as f32,
                        render_encoder_info.mtl_depth_bias_slope_scaled,
                        0.0,
                    );
                    render_encoder.set_depth_clip_mode(render_encoder_info.mtl_depth_clip_mode);
                    if let Some(mtl_depth_stencil_state) =
                        &render_encoder_info.mtl_depth_stencil_state
                    {
                        render_encoder.set_depth_stencil_state(mtl_depth_stencil_state);
                    }

                    inner.primitive_type = render_encoder_info.mtl_primitive_type;

                    inner.threads_per_object_threadgroup =
                        render_encoder_info.threads_per_object_threadgroup;
                    inner.threads_per_mesh_threadgroup =
                        render_encoder_info.threads_per_mesh_threadgroup;

                    self.flush_render_targets_to_make_readable(&mut *inner);
                }
                RafxPipelineType::Compute => {
                    if !inner.compute_encoder.is_some() {
                        Self::do_end_current_encoders(&self.queue, &mut *inner, barrier_required)?;

                        let compute_encoder = inner
                            .command_buffer
                            .as_ref()
                            .unwrap()
                            .new_compute_command_encoder();

                        if inner.debug_names_enabled {
                            for group_debug_name in &inner.group_debug_name_stack {
                                compute_encoder.push_debug_group(group_debug_name);
                            }

                            if let Some(label) = inner.group_debug_name_stack.last() {
                                compute_encoder.set_label(label);
                            }
                        }

                        inner.compute_encoder = Some(compute_encoder.to_owned());
                    }

                    let compute_encoder_info = pipeline.compute_encoder_info.as_ref().unwrap();
                    inner.threads_per_compute_threadgroup =
                        compute_encoder_info.threads_per_threadgroup;

                    inner
                        .compute_encoder
                        .as_ref()
                        .unwrap()
                        .set_compute_pipeline_state(pipeline.metal_compute_pipeline().unwrap());
                    self.flush_render_targets_to_make_readable(&mut *inner);
                }
            }

            Ok(())
        })
    }

    fn flush_render_targets_to_make_readable(
        &self,
        inner: &mut RafxCommandBufferMetalInner,
    ) {
        if let Some(render_encoder) = &inner.render_encoder {
            for attachment in &inner.render_targets_to_make_readable {
                render_encoder.use_resource_at(
                    attachment.metal_texture(),
                    MTLResourceUsage::Read,
                    MTLRenderStages::all(),
                );
            }

            inner.render_targets_to_make_readable.clear();
        } else if let Some(compute_encoder) = &inner.compute_encoder {
            for attachment in &inner.render_targets_to_make_readable {
                compute_encoder.use_resource(attachment.metal_texture(), MTLResourceUsage::Read);
            }

            inner.render_targets_to_make_readable.clear();
        }
    }

    pub fn cmd_bind_vertex_buffers(
        &self,
        first_binding: u32,
        bindings: &[RafxVertexBufferBinding],
    ) -> RafxResult<()> {
        let inner = self.inner.borrow();
        let render_encoder = inner.render_encoder.as_ref().unwrap();

        let mut binding_index = first_binding;
        for binding in bindings {
            render_encoder.set_vertex_buffer(
                super::util::vertex_buffer_adjusted_buffer_index(binding_index),
                Some(binding.buffer.metal_buffer().unwrap().metal_buffer()),
                binding.byte_offset as _,
            );

            binding_index += 1;
        }

        Ok(())
    }

    pub fn cmd_bind_index_buffer(
        &self,
        binding: &RafxIndexBufferBinding,
    ) -> RafxResult<()> {
        let mut inner = self.inner.borrow_mut();
        inner.current_index_buffer = Some(
            binding
                .buffer
                .metal_buffer()
                .unwrap()
                .metal_buffer()
                .to_owned(),
        );
        inner.current_index_buffer_byte_offset = binding.byte_offset;
        inner.current_index_buffer_type = binding.index_type.into();
        inner.current_index_buffer_stride = match binding.index_type {
            RafxIndexType::Uint32 => std::mem::size_of::<u32>() as _,
            RafxIndexType::Uint16 => std::mem::size_of::<u16>() as _,
        };
        Ok(())
    }

    pub fn cmd_bind_descriptor_set(
        &self,
        descriptor_set_array: &RafxDescriptorSetArrayMetal,
        index: u32,
    ) -> RafxResult<()> {
        let (buffer, offset) = descriptor_set_array
            .metal_argument_buffer_and_offset(index)
            .unwrap();
        self.do_bind_descriptor_set(
            &mut *self.inner.borrow_mut(),
            descriptor_set_array
                .root_signature()
                .metal_root_signature()
                .unwrap(),
            descriptor_set_array.set_index(),
            buffer,
            offset,
            index,
            descriptor_set_array.argument_buffer_data().unwrap(),
            &[],
        )
    }

    pub fn cmd_bind_descriptor_set_handle(
        &self,
        root_signature: &RafxRootSignatureMetal,
        set_index: u32,
        descriptor_set_handle: &RafxDescriptorSetHandleMetal,
    ) -> RafxResult<()> {
        self.cmd_bind_descriptor_set_handle_dynamic(
            root_signature,
            set_index,
            descriptor_set_handle,
            &[],
        )
    }

    /// Dynamic offsets apply to the set's `RafxRootSignatureDef::dynamic_buffer_bindings` in
    /// binding order, through the dynamic offsets buffer the shader processor's Metal output
    /// reads (crate::msl_dynamic_offset_index).
    pub fn cmd_bind_descriptor_set_handle_dynamic(
        &self,
        root_signature: &RafxRootSignatureMetal,
        set_index: u32,
        descriptor_set_handle: &RafxDescriptorSetHandleMetal,
        dynamic_offsets: &[u32],
    ) -> RafxResult<()> {
        let buffer = descriptor_set_handle.metal_buffer();
        let offset = descriptor_set_handle.offset();
        let array_index = descriptor_set_handle.array_index();
        self.do_bind_descriptor_set(
            &mut *self.inner.borrow_mut(),
            root_signature,
            set_index,
            buffer,
            offset,
            array_index,
            descriptor_set_handle.argument_buffer_data(),
            dynamic_offsets,
        )
    }

    fn do_bind_descriptor_set(
        &self,
        inner: &mut RafxCommandBufferMetalInner,
        root_signature: &RafxRootSignatureMetal,
        set_index: u32,
        argument_buffer: &metal_rs::BufferRef,
        argument_buffer_offset: u32,
        array_index: u32,
        argument_buffer_data: &ArgumentBufferData,
        dynamic_offsets: &[u32],
    ) -> RafxResult<()> {
        if let Some(slots) = root_signature
            .inner
            .buffer_dynamic_offset_slots
            .get(set_index as usize)
        {
            for &slot in slots {
                inner.dynamic_offsets[slot as usize] = 0;
            }
            let dynamic_slots = &root_signature.inner.dynamic_binding_slots[set_index as usize];
            for (&slot, &offset) in dynamic_slots.iter().zip(dynamic_offsets) {
                inner.dynamic_offsets[slot as usize] = offset;
            }
            inner.dynamic_offsets_dirty = true;
        }

        match root_signature.pipeline_type() {
            RafxPipelineType::Graphics => {
                //NOTE: Another reason for hitting this might be doing something that flushes the
                // render encoder (like binding a compute pipeline)
                let render_encoder = inner
                    .render_encoder
                    .as_ref()
                    .ok_or("Must begin render pass before binding graphics descriptor sets")?;
                // Each stage reads its own region of the set (StageRegion).
                for (stages, offset) in argument_buffer_data.regions() {
                    if stages.intersects(RafxShaderStageFlags::VERTEX) {
                        render_encoder.set_vertex_buffer(
                            set_index as _,
                            Some(argument_buffer),
                            (argument_buffer_offset + offset) as _,
                        );
                    }
                    if stages.intersects(RafxShaderStageFlags::FRAGMENT) {
                        render_encoder.set_fragment_buffer(
                            set_index as _,
                            Some(argument_buffer),
                            (argument_buffer_offset + offset) as _,
                        );
                    }
                }
                argument_buffer_data
                    .make_resources_resident_render_encoder(array_index, render_encoder);
            }
            RafxPipelineType::Compute => {
                let compute_encoder = inner
                    .compute_encoder
                    .as_ref()
                    .ok_or("Must bind compute pipeline before binding compute descriptor sets")?;
                for (stages, offset) in argument_buffer_data.regions() {
                    if stages.intersects(RafxShaderStageFlags::COMPUTE) {
                        compute_encoder.set_buffer(
                            set_index as _,
                            Some(argument_buffer),
                            (argument_buffer_offset + offset) as _,
                        );
                    }
                }
                argument_buffer_data
                    .make_resources_resident_compute_encoder(array_index, compute_encoder);
            }
        }

        Ok(())
    }

    pub fn cmd_bind_push_constant<T: Copy>(
        &self,
        root_signature: &RafxRootSignatureMetal,
        descriptor_index: RafxDescriptorIndex,
        data: &T,
    ) -> RafxResult<()> {
        let descriptor = root_signature.descriptor(descriptor_index).unwrap();
        assert_eq!(
            std::mem::size_of::<T>(),
            descriptor.push_constant_size as usize
        );
        let inner = self.inner.borrow();

        match root_signature.pipeline_type() {
            RafxPipelineType::Graphics => {
                //NOTE: Another reason for hitting this might be doing something that flushes the
                // render encoder (like binding a compute pipeline)
                let render_encoder = inner
                    .render_encoder
                    .as_ref()
                    .ok_or("Must begin render pass before binding graphics descriptor sets")?;

                if descriptor
                    .used_in_shader_stages
                    .intersects(RafxShaderStageFlags::VERTEX)
                {
                    render_encoder.set_vertex_bytes(
                        descriptor.argument_buffer_id,
                        std::mem::size_of::<T>() as _,
                        rafx_base::memory::any_as_bytes(data).as_ptr() as _,
                    );
                }

                if descriptor
                    .used_in_shader_stages
                    .intersects(RafxShaderStageFlags::FRAGMENT)
                {
                    render_encoder.set_fragment_bytes(
                        descriptor.argument_buffer_id,
                        std::mem::size_of::<T>() as _,
                        rafx_base::memory::any_as_bytes(data).as_ptr() as _,
                    );
                }

                Ok(())
            }
            RafxPipelineType::Compute => {
                let compute_encoder = inner
                    .compute_encoder
                    .as_ref()
                    .ok_or("Must bind compute pipeline before binding compute descriptor sets")?;

                assert!(descriptor
                    .used_in_shader_stages
                    .intersects(RafxShaderStageFlags::COMPUTE));
                compute_encoder.set_bytes(
                    descriptor.argument_buffer_id,
                    std::mem::size_of::<T>() as _,
                    rafx_base::memory::any_as_bytes(data).as_ptr() as _,
                );
                Ok(())
            }
        }
    }

    // The dynamic offsets buffer for the next draw or dispatch, when a bind changed it.
    fn flush_dynamic_offsets(&self) {
        let mut inner = self.inner.borrow_mut();
        if !inner.dynamic_offsets_dirty || inner.dynamic_offsets_len == 0 {
            return;
        }
        inner.dynamic_offsets_dirty = false;
        let length = (inner.dynamic_offsets_len as usize * std::mem::size_of::<u32>()) as u64;
        let bytes = inner.dynamic_offsets.as_ptr() as *const std::ffi::c_void;
        let index = crate::MSL_DYNAMIC_OFFSETS_BUFFER_INDEX as u64;
        if let Some(render_encoder) = &inner.render_encoder {
            render_encoder.set_vertex_bytes(index, length, bytes);
            render_encoder.set_fragment_bytes(index, length, bytes);
        } else if let Some(compute_encoder) = &inner.compute_encoder {
            compute_encoder.set_bytes(index, length, bytes);
        }
    }

    pub fn cmd_draw(
        &self,
        vertex_count: u32,
        first_vertex: u32,
    ) -> RafxResult<()> {
        self.flush_dynamic_offsets();
        let inner = self.inner.borrow();
        inner.render_encoder.as_ref().unwrap().draw_primitives(
            inner.primitive_type,
            first_vertex as _,
            vertex_count as _,
        );

        Ok(())
    }

    pub fn cmd_draw_instanced(
        &self,
        vertex_count: u32,
        first_vertex: u32,
        instance_count: u32,
        first_instance: u32,
    ) -> RafxResult<()> {
        let features = self.queue.device_context().metal_features();
        if !features.supports_base_vertex_instance_drawing {
            assert_eq!(first_instance, 0);
        }

        self.flush_dynamic_offsets();
        let inner = self.inner.borrow();

        if first_instance == 0 {
            inner
                .render_encoder
                .as_ref()
                .unwrap()
                .draw_primitives_instanced(
                    inner.primitive_type,
                    first_vertex as _,
                    vertex_count as _,
                    instance_count as _,
                );
        } else {
            inner
                .render_encoder
                .as_ref()
                .unwrap()
                .draw_primitives_instanced_base_instance(
                    inner.primitive_type,
                    first_vertex as _,
                    vertex_count as _,
                    instance_count as _,
                    first_instance as _,
                );
        }

        Ok(())
    }

    pub fn cmd_draw_indexed(
        &self,
        index_count: u32,
        first_index: u32,
        vertex_offset: i32,
    ) -> RafxResult<()> {
        let features = self.queue.device_context().metal_features();
        if !features.supports_base_vertex_instance_drawing {
            assert_eq!(vertex_offset, 0);
        }

        self.flush_dynamic_offsets();
        let inner = self.inner.borrow();
        let stride = inner.current_index_buffer_stride;
        if vertex_offset == 0 {
            inner
                .render_encoder
                .as_ref()
                .unwrap()
                .draw_indexed_primitives(
                    inner.primitive_type,
                    index_count as _,
                    inner.current_index_buffer_type,
                    inner.current_index_buffer.as_ref().unwrap(),
                    ((stride * first_index) as u64 + inner.current_index_buffer_byte_offset) as _,
                );
        } else {
            inner
                .render_encoder
                .as_ref()
                .unwrap()
                .draw_indexed_primitives_instanced_base_instance(
                    inner.primitive_type,
                    index_count as _,
                    inner.current_index_buffer_type,
                    inner.current_index_buffer.as_ref().unwrap(),
                    ((stride * first_index) as u64 + inner.current_index_buffer_byte_offset) as _,
                    1,
                    vertex_offset as _,
                    0,
                );
        }

        Ok(())
    }

    pub fn cmd_draw_indexed_instanced(
        &self,
        index_count: u32,
        first_index: u32,
        instance_count: u32,
        first_instance: u32,
        vertex_offset: i32,
    ) -> RafxResult<()> {
        let features = self.queue.device_context().metal_features();
        if !features.supports_base_vertex_instance_drawing {
            assert_eq!(vertex_offset, 0);
            assert_eq!(first_instance, 0);
        }

        self.flush_dynamic_offsets();
        let inner = self.inner.borrow();
        let stride = inner.current_index_buffer_stride;
        if vertex_offset == 0 && first_instance == 0 {
            inner
                .render_encoder
                .as_ref()
                .unwrap()
                .draw_indexed_primitives_instanced(
                    inner.primitive_type,
                    index_count as _,
                    inner.current_index_buffer_type,
                    inner.current_index_buffer.as_ref().unwrap(),
                    ((stride * first_index) as u64 + inner.current_index_buffer_byte_offset) as _,
                    instance_count as _,
                );
        } else {
            inner
                .render_encoder
                .as_ref()
                .unwrap()
                .draw_indexed_primitives_instanced_base_instance(
                    inner.primitive_type,
                    index_count as _,
                    inner.current_index_buffer_type,
                    inner.current_index_buffer.as_ref().unwrap(),
                    ((stride * first_index) as u64 + inner.current_index_buffer_byte_offset) as _,
                    instance_count as _,
                    vertex_offset as _,
                    first_instance as _,
                );
        }

        Ok(())
    }

    pub fn cmd_draw_indirect(
        &self,
        indirect_buffer: &RafxBufferMetal,
        indirect_buffer_offset_in_bytes: u32,
        draw_count: u32,
    ) -> RafxResult<()> {
        let features = self.queue.device_context().metal_features();
        assert!(features.supports_indirect_buffers);

        self.flush_dynamic_offsets();
        let inner = self.inner.borrow();
        for i in 0..draw_count {
            let byte_offset = std::mem::size_of::<RafxDrawIndirectCommand>() as u32 * i;
            inner
                .render_encoder
                .as_ref()
                .unwrap()
                .draw_primitives_indirect(
                    inner.primitive_type,
                    indirect_buffer.metal_buffer(),
                    (indirect_buffer_offset_in_bytes + byte_offset) as _,
                );
        }

        Ok(())
    }

    pub fn cmd_draw_indexed_indirect(
        &self,
        indirect_buffer: &RafxBufferMetal,
        indirect_buffer_offset_in_bytes: u32,
        draw_count: u32,
    ) -> RafxResult<()> {
        let features = self.queue.device_context().metal_features();
        assert!(features.supports_indirect_buffers);

        self.flush_dynamic_offsets();
        let inner = self.inner.borrow();
        for i in 0..draw_count {
            let byte_offset = std::mem::size_of::<RafxDrawIndexedIndirectCommand>() as u32 * i;
            inner
                .render_encoder
                .as_ref()
                .unwrap()
                .draw_indexed_primitives_indirect(
                    inner.primitive_type,
                    inner.current_index_buffer_type,
                    inner.current_index_buffer.as_ref().unwrap(),
                    0,
                    indirect_buffer.metal_buffer(),
                    (indirect_buffer_offset_in_bytes + byte_offset) as _,
                );
        }
        Ok(())
    }

    /// Encodes counted draws for the next render pass, which starts with
    /// `cmd_use_encoded_indirect_counts`. Outside a render pass, once the arguments are written
    /// and a barrier recorded.
    pub fn cmd_encode_indirect_counts(
        &self,
        counts: &mut RafxIndirectCountMetal,
        runs: &[RafxIndirectCountRunMetal<'_>],
    ) -> RafxResult<()> {
        objc::rc::autoreleasepool(|| {
            let mut inner = self.inner.borrow_mut();
            Self::do_end_current_encoders(&self.queue, &mut *inner, true)?;
            let encoder = inner
                .command_buffer
                .as_ref()
                .unwrap()
                .new_compute_command_encoder()
                .to_owned();
            if inner.debug_names_enabled {
                encoder.set_label("encode indirect counts");
            }
            inner.compute_encoder = Some(encoder.clone());
            // The next compute pipeline binds as the first of its encoder.
            inner.last_pipeline_type = None;
            self.wait_for_barriers(&*inner)?;
            counts.encode(self.queue.device_context().device(), &encoder, runs)?;
            Self::do_end_current_encoders(&self.queue, &mut *inner, true)
        })
    }

    pub fn cmd_use_encoded_indirect_counts(
        &self,
        counts: &RafxIndirectCountMetal,
    ) {
        counts.make_resident(self.inner.borrow().render_encoder.as_ref().unwrap());
    }

    pub fn cmd_draw_encoded_indirect_count(
        &self,
        counts: &RafxIndirectCountMetal,
        run: u32,
    ) {
        self.flush_dynamic_offsets();
        counts.execute(self.inner.borrow().render_encoder.as_ref().unwrap(), run);
    }

    pub fn cmd_draw_mesh(
        &self,
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
    ) -> RafxResult<()> {
        self.flush_dynamic_offsets();
        let inner = self.inner.borrow();

        let group_count = MTLSize {
            width: (group_count_x as metal_rs::NSUInteger)
                * inner.threads_per_mesh_threadgroup.width,
            height: (group_count_y as metal_rs::NSUInteger)
                * inner.threads_per_mesh_threadgroup.height,
            depth: (group_count_z as metal_rs::NSUInteger)
                * inner.threads_per_mesh_threadgroup.depth,
        };

        inner.render_encoder.as_ref().unwrap().draw_mesh_threads(
            group_count,
            inner.threads_per_object_threadgroup,
            inner.threads_per_mesh_threadgroup,
        );
        Ok(())
    }

    pub fn cmd_dispatch(
        &self,
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
    ) -> RafxResult<()> {
        self.flush_dynamic_offsets();
        let inner = self.inner.borrow();
        self.wait_for_barriers(&*inner)?;

        let group_count = MTLSize {
            width: group_count_x as _,
            height: group_count_y as _,
            depth: group_count_z as _,
        };

        inner
            .compute_encoder
            .as_ref()
            .unwrap()
            .dispatch_thread_groups(group_count, inner.threads_per_compute_threadgroup);
        Ok(())
    }

    pub fn cmd_resource_barrier(
        &self,
        buffer_barriers: &[RafxBufferBarrier],
        texture_barriers: &[RafxTextureBarrier],
    ) -> RafxResult<()> {
        if !buffer_barriers.is_empty() {
            self.queue.add_barrier_flags(BarrierFlagsMetal::BUFFERS);
        }

        if !texture_barriers.is_empty() {
            self.queue.add_barrier_flags(BarrierFlagsMetal::TEXTURES);

            let mut inner = self.inner.borrow_mut();
            for texture_barrier in texture_barriers {
                if texture_barrier
                    .src_state
                    .intersects(RafxResourceState::RENDER_TARGET)
                    && texture_barrier.dst_state.intersects(
                        RafxResourceState::UNORDERED_ACCESS | RafxResourceState::SHADER_RESOURCE,
                    )
                {
                    inner
                        .render_targets_to_make_readable
                        .insert(texture_barrier.texture.metal_texture().unwrap().clone());
                }
            }
        }

        Ok(())
    }

    pub fn cmd_copy_buffer_to_buffer(
        &self,
        src_buffer: &RafxBufferMetal,
        dst_buffer: &RafxBufferMetal,
        params: &RafxCmdCopyBufferToBufferParams,
    ) -> RafxResult<()> {
        let mut inner = self.inner.borrow_mut();
        let blit_encoder = inner.blit_encoder.as_ref();
        let blit_encoder = match blit_encoder {
            Some(x) => x,
            None => {
                let result: RafxResult<&metal_rs::BlitCommandEncoderRef> =
                    objc::rc::autoreleasepool(|| {
                        Self::do_end_current_encoders(&self.queue, &mut *inner, false)?;
                        let encoder = Self::create_blit_command_encoder(&mut *inner);

                        inner.blit_encoder = Some(encoder);
                        Ok(inner.blit_encoder.as_ref().unwrap().as_ref())
                    });
                result?
            }
        };

        blit_encoder.copy_from_buffer(
            src_buffer.metal_buffer(),
            params.src_byte_offset as _,
            dst_buffer.metal_buffer(),
            params.dst_byte_offset as _,
            params.size as _,
        );
        Ok(())
    }

    pub fn cmd_copy_buffer_to_texture(
        &self,
        src_buffer: &RafxBufferMetal,
        dst_texture: &RafxTextureMetal,
        params: &RafxCmdCopyBufferToTextureParams,
    ) -> RafxResult<()> {
        let mut inner = self.inner.borrow_mut();
        let blit_encoder = inner.blit_encoder.as_ref();
        let blit_encoder = match blit_encoder {
            Some(x) => x,
            None => {
                let result: RafxResult<&metal_rs::BlitCommandEncoderRef> =
                    objc::rc::autoreleasepool(|| {
                        Self::do_end_current_encoders(&self.queue, &mut *inner, false)?;
                        let encoder = Self::create_blit_command_encoder(&mut *inner);
                        inner.blit_encoder = Some(encoder);
                        Ok(inner.blit_encoder.as_ref().unwrap().as_ref())
                    });
                result?
            }
        };

        let (source_size, source_bytes_per_row, source_bytes_per_image) = self.copy_region(
            dst_texture.texture_def(),
            params.mip_level,
            &params.buffer_extents,
        );

        blit_encoder.copy_from_buffer_to_texture(
            src_buffer.metal_buffer(),
            params.buffer_offset as _,
            source_bytes_per_row,
            source_bytes_per_image,
            source_size,
            dst_texture.metal_texture(),
            params.array_layer as _,
            params.mip_level as _,
            MTLOrigin {
                x: params.copy_offset.width as _,
                y: params.copy_offset.height as _,
                z: params.copy_offset.depth as _,
            },
            MTLBlitOption::empty(),
        );
        Ok(())
    }

    pub fn cmd_copy_texture_to_buffer(
        &self,
        src_texture: &RafxTextureMetal,
        dst_buffer: &RafxBufferMetal,
        params: &RafxCmdCopyTextureToBufferParams,
    ) -> RafxResult<()> {
        let mut inner = self.inner.borrow_mut();
        let blit_encoder = inner.blit_encoder.as_ref();
        let blit_encoder = match blit_encoder {
            Some(x) => x,
            None => {
                let result: RafxResult<&metal_rs::BlitCommandEncoderRef> =
                    objc::rc::autoreleasepool(|| {
                        Self::do_end_current_encoders(&self.queue, &mut *inner, false)?;
                        let encoder = Self::create_blit_command_encoder(&mut *inner);
                        inner.blit_encoder = Some(encoder);
                        Ok(inner.blit_encoder.as_ref().unwrap().as_ref())
                    });
                result?
            }
        };

        let (source_size, dest_bytes_per_row, dest_bytes_per_image) = self.copy_region(
            src_texture.texture_def(),
            params.mip_level,
            &params.buffer_extents,
        );

        blit_encoder.copy_from_texture_to_buffer(
            src_texture.metal_texture(),
            params.array_layer as _,
            params.mip_level as _,
            MTLOrigin {
                x: params.copy_offset.width as _,
                y: params.copy_offset.height as _,
                z: params.copy_offset.depth as _,
            },
            source_size,
            dst_buffer.metal_buffer(),
            params.buffer_offset as _,
            dest_bytes_per_row,
            dest_bytes_per_image,
            MTLBlitOption::empty(),
        );
        Ok(())
    }

    /// A buffer/texture copy's texel size and the buffer's row and image strides in bytes.
    /// Explicit extents are the copied region of this mip, as on Vulkan and DX12; only the
    /// whole-texture fallback is scaled down to the mip. The buffer holds the region tightly
    /// packed, in rows of whole blocks.
    fn copy_region(
        &self,
        texture_def: &crate::RafxTextureDef,
        mip_level: u8,
        buffer_extents: &crate::RafxExtents3D,
    ) -> (MTLSize, u64, u64) {
        let mip_extent = |explicit: u32, full: u32| {
            if explicit != 0 {
                explicit
            } else {
                1.max(full >> mip_level)
            }
        };
        let width = mip_extent(buffer_extents.width, texture_def.extents.width);
        let height = mip_extent(buffer_extents.height, texture_def.extents.height);
        let depth = mip_extent(buffer_extents.depth, texture_def.extents.depth);

        // For a compressed format, bytes per row is the distance between rows of blocks.
        let format = texture_def.format;
        let block_width = format.block_width_in_pixels();
        let block_height = format.block_height_in_pixels();
        let width_in_blocks = (width + block_width - 1) / block_width;
        let height_in_blocks = (height + block_height - 1) / block_height;
        let row_alignment = self
            .queue
            .device_context()
            .device_info()
            .upload_texture_row_alignment;
        let bytes_per_row = rafx_base::memory::round_size_up_to_alignment_u32(
            width_in_blocks * format.block_or_pixel_size_in_bytes(),
            row_alignment,
        ) as u64;
        let bytes_per_image = bytes_per_row * height_in_blocks as u64;

        let size = MTLSize {
            width: width as _,
            height: height as _,
            depth: depth as _,
        };
        (size, bytes_per_row, bytes_per_image)
    }

    fn create_blit_command_encoder(inner: &mut RafxCommandBufferMetalInner) -> BlitCommandEncoder {
        let encoder = inner
            .command_buffer
            .as_ref()
            .unwrap()
            .new_blit_command_encoder();

        if inner.debug_names_enabled {
            for group_debug_name in &inner.group_debug_name_stack {
                encoder.push_debug_group(group_debug_name);
            }

            if let Some(label) = inner.group_debug_name_stack.last() {
                encoder.set_label(label);
            }
        }

        encoder.to_owned()
    }

    pub fn cmd_copy_texture_to_texture(
        &self,
        src_texture: &RafxTextureMetal,
        dst_texture: &RafxTextureMetal,
        params: &RafxCmdCopyTextureToTextureParams,
    ) -> RafxResult<()> {
        let mut inner = self.inner.borrow_mut();
        let blit_encoder = inner.blit_encoder.as_ref();
        let blit_encoder = match blit_encoder {
            Some(x) => x,
            None => {
                let result: RafxResult<&metal_rs::BlitCommandEncoderRef> =
                    objc::rc::autoreleasepool(|| {
                        Self::do_end_current_encoders(&self.queue, &mut *inner, false)?;
                        let encoder = Self::create_blit_command_encoder(&mut *inner);

                        inner.blit_encoder = Some(encoder.to_owned());
                        Ok(inner.blit_encoder.as_ref().unwrap().as_ref())
                    });
                result?
            }
        };

        let src_origin = MTLOrigin {
            x: params.src_offset.width as _,
            y: params.src_offset.height as _,
            z: params.src_offset.depth as _,
        };

        let dst_origin = MTLOrigin {
            x: params.dst_offset.width as _,
            y: params.dst_offset.height as _,
            z: params.dst_offset.depth as _,
        };

        let size = MTLSize {
            width: params.extents.width as _,
            height: params.extents.height as _,
            depth: params.extents.depth as _,
        };

        if let Some(array_slices) = params.array_slices {
            let src_slice = array_slices[0];
            let dst_slice = array_slices[1];
            blit_encoder.copy_from_texture(
                src_texture.metal_texture(),
                src_slice as _,
                params.src_mip_level as _,
                src_origin,
                size,
                dst_texture.metal_texture(),
                dst_slice as _,
                params.dst_mip_level as _,
                dst_origin,
            );
        } else {
            let array_length = src_texture.texture_def().array_length;
            assert_eq!(dst_texture.texture_def().array_length, array_length);
            for slice_index in 0..array_length {
                blit_encoder.copy_from_texture(
                    src_texture.metal_texture(),
                    slice_index as _,
                    params.src_mip_level as _,
                    src_origin,
                    size,
                    dst_texture.metal_texture(),
                    slice_index as _,
                    params.dst_mip_level as _,
                    dst_origin,
                );
            }
        }

        Ok(())
    }

    pub fn cmd_push_group_debug_name(
        &self,
        name: impl AsRef<str>,
    ) {
        let mut inner = self.inner.borrow_mut();
        if inner.debug_names_enabled {
            inner.group_debug_name_stack.push(name.as_ref().to_owned());

            if let Some(encoder) = &inner.render_encoder {
                encoder.push_debug_group(name.as_ref());
            } else if let Some(encoder) = &inner.compute_encoder {
                encoder.push_debug_group(name.as_ref());
            } else if let Some(encoder) = &inner.blit_encoder {
                encoder.push_debug_group(name.as_ref());
            }
        }
    }

    pub fn cmd_pop_group_debug_name(&self) {
        let mut inner = self.inner.borrow_mut();
        if inner.debug_names_enabled {
            inner.group_debug_name_stack.pop();

            if let Some(encoder) = &inner.render_encoder {
                encoder.pop_debug_group();
            } else if let Some(encoder) = &inner.compute_encoder {
                encoder.pop_debug_group();
            } else if let Some(encoder) = &inner.blit_encoder {
                encoder.pop_debug_group();
            }
        }
    }
}

/// A command buffer whose error, if it fails, lists each encoder's execution status
/// (`MTLCommandBufferErrorOptionEncoderExecutionStatus`).
fn new_command_buffer_reporting_encoder_status(
    queue: &metal_rs::CommandQueueRef
) -> metal_rs::CommandBuffer {
    use objc::runtime::Object;
    use objc::{class, msg_send, sel, sel_impl};
    unsafe {
        let descriptor: *mut Object = msg_send![class!(MTLCommandBufferDescriptor), new];
        // MTLCommandBufferErrorOptionEncoderExecutionStatus
        let () = msg_send![descriptor, setErrorOptions: 1u64];
        let command_buffer: *mut metal_rs::MTLCommandBuffer =
            msg_send![queue, commandBufferWithDescriptor: descriptor];
        let () = msg_send![descriptor, release];
        metal_rs::CommandBufferRef::from_ptr(command_buffer).to_owned()
    }
}
