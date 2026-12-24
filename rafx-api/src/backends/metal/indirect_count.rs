use crate::metal::{RafxBufferMetal, RafxDeviceContextMetal};
use crate::RafxResult;
use metal_rs::foreign_types::ForeignType;
use objc::{msg_send, sel, sel_impl};
use metal_rs::{MTLIndirectCommandBuffer, MTLIndirectCommandType, MTLResourceOptions, MTLResourceUsage, MTLSize};

/// One counted draw: a count word at `args_offset`, then up to `max_draws` tightly packed
/// `RafxDrawIndexedIndirectCommand`s. Indices are 16 bit.
pub struct RafxIndirectCountRunMetal<'a> {
    pub args: &'a RafxBufferMetal,
    pub args_offset: u64,
    pub max_draws: u32,
    pub index_buffer: &'a RafxBufferMetal,
    pub index_buffer_offset: u64,
}

/// Counted indexed indirect draws. Metal has no draw taking its count from a buffer, but it
/// executes a range of an indirect command buffer read from one: a compute kernel encodes the
/// runs' commands into an indirect command buffer and writes each run's range.
///
/// Every `RafxCommandBufferMetal::cmd_encode_indirect_counts` of a frame has a batch of its own,
/// used again the next frame: only the GPU writes one after it is made.
#[derive(Debug)]
pub struct RafxIndirectCountMetal {
    // Boxed as in RafxCommandBufferMetal: this type's layout stays readable without expanding
    // metal-rs's proc macros.
    inner: Box<Inner>,
}

#[derive(Debug)]
struct Inner {
    pipeline: metal_rs::ComputePipelineState,
    icb_encoder: metal_rs::ArgumentEncoder,
    batches: Vec<Batch>,
    encoded: usize,
}

#[derive(Debug)]
struct Batch {
    icb: metal_rs::IndirectCommandBuffer,
    icb_argument: metal_rs::Buffer,
    draw_capacity: u64,
    ranges: metal_rs::Buffer,
    run_capacity: u64,
    run_count: u32,
    index_buffers: Vec<metal_rs::Buffer>,
}

// for the metal_rs types
unsafe impl Send for RafxIndirectCountMetal {}
unsafe impl Sync for RafxIndirectCountMetal {}

#[repr(C)]
#[derive(Clone, Copy)]
struct Run {
    args: u64,
    indices: u64,
    first: u32,
    max_draws: u32,
}

const RANGE_SIZE: u64 = 8;

const ENCODE_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Command { uint index_count, instance_count, first_index; int vertex_offset; uint first_instance; };
struct Run { device const uint* args; device const ushort* indices; uint first, max_draws; };
struct Range { uint location, length; };
struct Icb { command_buffer commands [[id(0)]]; };

kernel void encode_indirect_count(
    uint slot [[thread_position_in_grid]],
    device Icb& icb [[buffer(0)]],
    device const Run* runs [[buffer(1)]],
    constant uint& run_count [[buffer(2)]],
    device Range* ranges [[buffer(3)]]
) {
    uint at = 0, end = run_count;
    while (end - at > 1) {
        uint mid = (at + end) / 2;
        if (runs[mid].first <= slot) at = mid; else end = mid;
    }
    Run run = runs[at];
    uint draw = slot - run.first;
    uint count = min(run.args[0], run.max_draws);
    if (draw == 0) ranges[at] = Range { run.first, count };
    if (draw >= count) return;
    Command c = ((device const Command*)(run.args + 1))[draw];
    render_command(icb.commands, slot).draw_indexed_primitives(
        primitive_type::triangle, c.index_count, run.indices + c.first_index,
        c.instance_count, c.vertex_offset, c.first_instance);
}
"#;

impl RafxIndirectCountMetal {
    /// `None` where the device cannot encode the commands on the GPU.
    pub fn new(device_context: &RafxDeviceContextMetal) -> RafxResult<Option<Self>> {
        if !device_context.metal_features().supports_indirect_count {
            return Ok(None);
        }
        objc::rc::autoreleasepool(|| {
            let device = device_context.device();
            let library =
                device.new_library_with_source(ENCODE_SOURCE, &metal_rs::CompileOptions::new())?;
            let function = library.get_function("encode_indirect_count", None)?;
            Ok(Some(RafxIndirectCountMetal {
                inner: Box::new(Inner {
                    pipeline: device.new_compute_pipeline_state_with_function(&function)?,
                    icb_encoder: function.new_argument_encoder(0),
                    batches: Vec::new(),
                    encoded: 0,
                }),
            }))
        })
    }

    /// Before the first encode of a frame.
    pub fn begin_frame(&mut self) {
        self.inner.encoded = 0;
    }

    fn new_batch(
        &self,
        device: &metal_rs::DeviceRef,
        draw_capacity: u64,
        run_capacity: u64,
    ) -> RafxResult<Batch> {
        let descriptor = metal_rs::IndirectCommandBufferDescriptor::new();
        descriptor.set_command_types(MTLIndirectCommandType::DrawIndexed);
        descriptor.set_inherit_buffers(true);
        descriptor.set_inherit_pipeline_state(true);
        // Below 31, inherited buffers fault on some GPUs (A12 and A13 under iOS 18).
        descriptor.set_max_vertex_buffer_bind_count(31);
        descriptor.set_max_fragment_buffer_bind_count(31);
        // Not through metal-rs, which takes the nil of a failed allocation for an object.
        let icb: *mut MTLIndirectCommandBuffer = unsafe {
            msg_send![device,
                newIndirectCommandBufferWithDescriptor: &*descriptor
                maxCommandCount: draw_capacity
                options: MTLResourceOptions::StorageModePrivate
            ]
        };
        if icb.is_null() {
            return Err("Metal could not allocate an indirect command buffer")?;
        }
        let icb = unsafe { metal_rs::IndirectCommandBuffer::from_ptr(icb) };
        let icb_argument = device.new_buffer(
            self.inner.icb_encoder.encoded_length(),
            MTLResourceOptions::StorageModeShared,
        );
        self.inner.icb_encoder.set_argument_buffer(&icb_argument, 0);
        self.inner.icb_encoder.set_indirect_command_buffer(0, &icb);
        Ok(Batch {
            icb,
            icb_argument,
            draw_capacity,
            ranges: device.new_buffer(
                run_capacity * RANGE_SIZE,
                MTLResourceOptions::StorageModePrivate,
            ),
            run_capacity,
            run_count: 0,
            index_buffers: Vec::new(),
        })
    }

    pub(super) fn encode(
        &mut self,
        device: &metal_rs::DeviceRef,
        encoder: &metal_rs::ComputeCommandEncoderRef,
        runs: &[RafxIndirectCountRunMetal<'_>],
    ) -> RafxResult<()> {
        let mut draws = 0u32;
        let table: Vec<Run> = runs
            .iter()
            .map(|run| {
                let first = draws;
                draws += run.max_draws;
                Run {
                    args: run.args.metal_buffer().gpu_address() + run.args_offset,
                    indices: run.index_buffer.metal_buffer().gpu_address()
                        + run.index_buffer_offset,
                    first,
                    max_draws: run.max_draws,
                }
            })
            .collect();
        let (had_draws, had_runs) = self
            .inner
            .batches
            .get(self.inner.encoded)
            .map_or((0, 0), |b| (b.draw_capacity, b.run_capacity));
        if draws as u64 > had_draws || runs.len() as u64 > had_runs {
            let batch = self.new_batch(
                device,
                (draws as u64).next_power_of_two().max(had_draws),
                (runs.len() as u64).next_power_of_two().max(had_runs),
            )?;
            self.inner.batches.truncate(self.inner.encoded);
            self.inner.batches.push(batch);
        }
        let batch = &mut self.inner.batches[self.inner.encoded];
        self.inner.encoded += 1;
        batch.run_count = runs.len() as u32;
        batch.index_buffers.clear();
        // The command buffer keeps the table until it completes.
        let table = device.new_buffer_with_data(
            table.as_ptr() as *const _,
            std::mem::size_of_val(&table[..]) as u64,
            MTLResourceOptions::StorageModeShared,
        );

        encoder.set_compute_pipeline_state(&self.inner.pipeline);
        encoder.set_buffer(0, Some(&batch.icb_argument), 0);
        encoder.set_buffer(1, Some(&table), 0);
        encoder.set_bytes(2, 4, &batch.run_count as *const u32 as *const _);
        encoder.set_buffer(3, Some(&batch.ranges), 0);
        encoder.use_resource(&batch.icb, MTLResourceUsage::Write);
        let mut last_args = std::ptr::null();
        for run in runs {
            let args = run.args.metal_buffer();
            if args as *const _ != last_args {
                last_args = args as *const _;
                encoder.use_resource(args, MTLResourceUsage::Read);
            }
            let indices = run.index_buffer.metal_buffer();
            if !batch.index_buffers.iter().any(|b| std::ptr::eq(&**b, indices)) {
                batch.index_buffers.push(indices.to_owned());
            }
        }
        for indices in &batch.index_buffers {
            encoder.use_resource(indices, MTLResourceUsage::Read);
        }
        encoder.dispatch_threads(
            MTLSize::new(draws as u64, 1, 1),
            MTLSize::new(self.inner.pipeline.thread_execution_width(), 1, 1),
        );
        Ok(())
    }

    pub(super) fn make_resident(
        &self,
        encoder: &metal_rs::RenderCommandEncoderRef,
    ) {
        let batch = &self.inner.batches[self.inner.encoded - 1];
        let stages = metal_rs::MTLRenderStages::Vertex;
        encoder.use_resource_at(&batch.icb, MTLResourceUsage::Read, stages);
        for indices in &batch.index_buffers {
            encoder.use_resource_at(indices, MTLResourceUsage::Read, stages);
        }
    }

    /// Runs index the last encoded batch.
    pub(super) fn execute(
        &self,
        encoder: &metal_rs::RenderCommandEncoderRef,
        run: u32,
    ) {
        let batch = &self.inner.batches[self.inner.encoded - 1];
        assert!(run < batch.run_count);
        let icb: &metal_rs::IndirectCommandBufferRef = &batch.icb;
        let ranges: &metal_rs::BufferRef = &batch.ranges;
        // Not in metal-rs.
        unsafe {
            let _: () = msg_send![encoder,
                executeCommandsInBuffer: icb
                indirectBuffer: ranges
                indirectBufferOffset: run as u64 * RANGE_SIZE
            ];
        }
    }
}
