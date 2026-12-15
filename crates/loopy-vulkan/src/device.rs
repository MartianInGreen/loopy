use anyhow::{ensure, Context, Result};
use ash::{vk, Device, Entry, Instance};
use std::{collections::HashMap, io::Cursor, mem, ptr};

const STORAGE: vk::DescriptorType = vk::DescriptorType::STORAGE_BUFFER;
const COMPUTE: vk::ShaderStageFlags = vk::ShaderStageFlags::COMPUTE;
const IO_BYTES: usize = 262144 * 4;
#[cfg(not(no_vulkan_shader))]
const SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec.spv"));
#[cfg(no_vulkan_shader)]
const SHADER: &[u8] = &[];

#[derive(Default)]
struct Buffer {
    handle: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: usize,
    bytes: usize,
}

// All resources are owned by one device. The owner serializes use with a mutex;
// every dispatch completes before host readback or descriptor reuse.
pub struct Gpu {
    _entry: Entry,
    instance: Instance,
    dev: Device,
    queue: vk::Queue,
    memory: vk::PhysicalDeviceMemoryProperties,
    max_range: usize,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    descriptors: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    shader: vk::ShaderModule,
    pipelines: HashMap<u32, vk::Pipeline>,
    buffers: Vec<Buffer>,
    weights: HashMap<(usize, usize), usize>,
    calls: usize,
}

impl Gpu {
    pub fn new(index: usize, tables: &[f32]) -> Result<Self> {
        unsafe {
            ensure!(
                !SHADER.is_empty(),
                "Vulkan runner unavailable for this target; use Metal on macOS"
            );
            let entry = Entry::load()?;
            let app = vk::ApplicationInfo::default()
                .application_name(c"loopy")
                .api_version(vk::API_VERSION_1_1);
            let instance = entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )?;
            let setup = (|| -> Result<_> {
                let physical = *instance
                    .enumerate_physical_devices()?
                    .get(index)
                    .context("Vulkan device index not found")?;
                let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
                let mut info = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
                instance.get_physical_device_properties2(physical, &mut info);
                let props = info.properties;
                eprintln!(
                    "Loopy Vulkan {index}: {}",
                    props.device_name_as_c_str()?.to_string_lossy()
                );
                ensure!(
                    props.api_version >= vk::API_VERSION_1_1
                        && subgroup.supported_stages.contains(COMPUTE)
                        && subgroup
                            .supported_operations
                            .contains(vk::SubgroupFeatureFlags::ARITHMETIC),
                    "Vulkan 1.1 with compute subgroup arithmetic required"
                );
                let family = instance
                    .get_physical_device_queue_family_properties(physical)
                    .iter()
                    .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                    .context("no compute queue")? as u32;
                let queues = [vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(family)
                    .queue_priorities(&[1.0])];
                let dev = instance.create_device(
                    physical,
                    &vk::DeviceCreateInfo::default().queue_create_infos(&queues),
                    None,
                )?;
                Ok((
                    dev,
                    family,
                    instance.get_physical_device_memory_properties(physical),
                    props.limits.max_storage_buffer_range as usize,
                ))
            })();
            let (dev, family, memory, max_range) =
                setup.inspect_err(|_| instance.destroy_instance(None))?;
            let mut gpu = Self {
                _entry: entry,
                instance,
                queue: dev.get_device_queue(family, 0),
                dev,
                memory,
                max_range,
                pool: vk::CommandPool::null(),
                cmd: vk::CommandBuffer::null(),
                fence: vk::Fence::null(),
                descriptors: vk::DescriptorPool::null(),
                set_layout: vk::DescriptorSetLayout::null(),
                set: vk::DescriptorSet::null(),
                layout: vk::PipelineLayout::null(),
                shader: vk::ShaderModule::null(),
                pipelines: HashMap::new(),
                buffers: Vec::new(),
                weights: HashMap::new(),
                calls: 0,
            };
            let d = &gpu.dev;
            gpu.pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            gpu.cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(gpu.pool)
                    .command_buffer_count(1),
            )?[0];
            gpu.fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let sizes = [vk::DescriptorPoolSize {
                ty: STORAGE,
                descriptor_count: 4,
            }];
            gpu.descriptors = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )?;
            let bindings = [0, 1, 2, 3].map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(STORAGE)
                    .descriptor_count(1)
                    .stage_flags(COMPUTE)
            });
            gpu.set_layout = d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let layouts = [gpu.set_layout];
            gpu.set = d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(gpu.descriptors)
                    .set_layouts(&layouts),
            )?[0];
            let ranges = [vk::PushConstantRange {
                stage_flags: COMPUTE,
                offset: 0,
                size: 80,
            }];
            gpu.layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&ranges),
                None,
            )?;
            let code = ash::util::read_spv(&mut Cursor::new(SHADER))?;
            gpu.shader =
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
            gpu.allocate(IO_BYTES, None)?;
            gpu.allocate(IO_BYTES, None)?;
            gpu.allocate(mem::size_of_val(tables), Some(bytemuck::cast_slice(tables)))?;
            Ok(gpu)
        }
    }

    // Coherent UMA storage: upload each packed weight tensor once. Track partially
    // initialized resources too, so Drop can unwind failed allocations.
    fn allocate(&mut self, bytes: usize, upload: Option<&[u8]>) -> Result<usize> {
        let size = bytes.next_multiple_of(4);
        ensure!(
            size <= self.max_range,
            "{bytes}-byte tensor exceeds maxStorageBufferRange"
        );
        let idx = self.buffers.len();
        self.buffers.push(Buffer::default());
        let buf = &mut self.buffers[idx];
        buf.bytes = bytes;
        unsafe {
            buf.handle = self.dev.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size as u64)
                    .usage(vk::BufferUsageFlags::STORAGE_BUFFER),
                None,
            )?;
            let req = self.dev.get_buffer_memory_requirements(buf.handle);
            let flags =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let ty = (0..self.memory.memory_type_count)
                .filter(|&i| {
                    req.memory_type_bits & (1 << i) != 0
                        && self.memory.memory_types[i as usize]
                            .property_flags
                            .contains(flags)
                })
                .max_by_key(|&i| {
                    self.memory.memory_types[i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                })
                .context("no coherent host-visible Vulkan memory")?;
            buf.memory = self.dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ty),
                None,
            )?;
            self.dev.bind_buffer_memory(buf.handle, buf.memory, 0)?;
            let p = self
                .dev
                .map_memory(buf.memory, 0, req.size, vk::MemoryMapFlags::empty())?;
            if let Some(data) = upload {
                assert_eq!(data.len(), bytes);
                ptr::copy_nonoverlapping(data.as_ptr(), p.cast(), bytes);
                self.dev.unmap_memory(buf.memory);
            } else {
                buf.mapped = p as usize;
            }
        }
        Ok(idx)
    }

    fn pipeline(&mut self, fmt: u32) -> Result<vk::Pipeline> {
        if let Some(&p) = self.pipelines.get(&fmt) {
            return Ok(p);
        }
        let entries = [vk::SpecializationMapEntry {
            constant_id: 0,
            offset: 0,
            size: 4,
        }];
        let spec = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(bytemuck::bytes_of(&fmt));
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(COMPUTE)
            .module(self.shader)
            .name(c"main")
            .specialization_info(&spec);
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(self.layout);
        let p = unsafe {
            self.dev
                .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
        }
        .map_err(|(_, err)| err)?[0];
        self.pipelines.insert(fmt, p);
        Ok(p)
    }

    pub fn stats(&self) -> (usize, usize) {
        (
            self.calls,
            self.buffers.iter().skip(3).map(|b| b.bytes).sum(),
        )
    }
    pub fn run(
        &mut self,
        fmt: u32,
        data: &[u8],
        params: &[u32; 20],
        batch: u32,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        let pipeline = self.pipeline(fmt)?;
        let key = (data.as_ptr() as usize, data.len());
        let idx = if let Some(&i) = self.weights.get(&key) {
            i
        } else {
            let i = self.allocate(data.len(), Some(data))?;
            self.weights.insert(key, i);
            i
        };
        let infos = [idx, 0, 1, 2].map(|i| {
            vk::DescriptorBufferInfo::default()
                .buffer(self.buffers[i].handle)
                .range(vk::WHOLE_SIZE)
        });
        let writes = [0, 1, 2, 3].map(|i| {
            vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(i)
                .descriptor_type(STORAGE)
                .buffer_info(std::slice::from_ref(&infos[i as usize]))
        });
        let rows = params[1];
        let width = rows.min(65535);
        let d = &self.dev;
        let c = self.cmd;
        ensure!(
            mem::size_of_val(x) <= IO_BYTES && mem::size_of_val(out) <= IO_BYTES,
            "oversized I/O"
        );
        unsafe {
            ptr::copy_nonoverlapping(x.as_ptr(), self.buffers[0].mapped as *mut f32, x.len());
            d.update_descriptor_sets(&writes, &[]);
            d.begin_command_buffer(
                c,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            d.cmd_bind_pipeline(c, vk::PipelineBindPoint::COMPUTE, pipeline);
            d.cmd_bind_descriptor_sets(
                c,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[self.set],
                &[],
            );
            d.cmd_push_constants(c, self.layout, COMPUTE, 0, bytemuck::cast_slice(params));
            d.cmd_dispatch(c, width, batch, rows.div_ceil(width));
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            d.cmd_pipeline_barrier(
                c,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
            d.end_command_buffer(c)?;
            d.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&[c])],
                self.fence,
            )?;
            d.wait_for_fences(&[self.fence], true, u64::MAX)?;
            d.reset_fences(&[self.fence])?;
            ptr::copy_nonoverlapping(
                self.buffers[1].mapped as *const f32,
                out.as_mut_ptr(),
                out.len(),
            );
        }
        self.calls += 1;
        Ok(())
    }
}
impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let d = &self.dev;
            let _ = d.device_wait_idle();
            d.destroy_command_pool(self.pool, None);
            d.destroy_fence(self.fence, None);
            d.destroy_descriptor_pool(self.descriptors, None);
            for &p in self.pipelines.values() {
                d.destroy_pipeline(p, None);
            }
            d.destroy_shader_module(self.shader, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            for b in &self.buffers {
                if b.mapped != 0 {
                    d.unmap_memory(b.memory);
                }
                d.destroy_buffer(b.handle, None);
                d.free_memory(b.memory, None);
            }
            d.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
