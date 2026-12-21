// Thin Vulkan compute layer: buffer-device-address everywhere, no descriptor sets.
// Every kernel takes raw GPU pointers + scalars through push constants.
use std::ffi::{CStr, CString};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ash::vk;

use crate::die;
use crate::util::as_bytes;

pub fn vk_check<T>(r: ash::prelude::VkResult<T>, what: &str) -> T {
    match r {
        Ok(v) => v,
        Err(e) => die!("vulkan: {what} failed ({:?})", e),
    }
}

pub struct VkBuffer {
    ctx: Arc<VkContext>,
    pub buf: vk::Buffer,
    pub mem: vk::DeviceMemory,
    pub host: *mut u8,
    pub size: usize,
    pub addr: u64,
    pub imported: bool,
}

// SAFETY: GPU buffer memory is host-coherent and access is synchronized by the owning engine/model/server.
unsafe impl Send for VkBuffer {}
unsafe impl Sync for VkBuffer {}

impl VkBuffer {
    #[inline]
    pub fn host_ptr(&self) -> *mut u8 {
        self.host
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.host as *const u8, self.size) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.host, self.size) }
    }

    #[inline]
    pub fn as_f32_slice(&self, count: usize) -> &[f32] {
        debug_assert!(count * 4 <= self.size);
        unsafe { std::slice::from_raw_parts(self.host as *const f32, count) }
    }

    #[inline]
    pub fn as_u32_slice(&self, count: usize) -> &[u32] {
        debug_assert!(count * 4 <= self.size);
        unsafe { std::slice::from_raw_parts(self.host as *const u32, count) }
    }
}

impl Drop for VkBuffer {
    fn drop(&mut self) {
        if self.buf == vk::Buffer::null() {
            return;
        }
        unsafe {
            self.ctx.dev.destroy_buffer(self.buf, None);
            self.ctx.dev.free_memory(self.mem, None);
            if self.imported && !self.host.is_null() {
                libc::munmap(self.host as *mut libc::c_void, self.size);
            }
        }
        self.ctx.allocated.fetch_sub(self.size, Ordering::Relaxed);
        self.buf = vk::Buffer::null();
        self.mem = vk::DeviceMemory::null();
        self.host = std::ptr::null_mut();
    }
}

pub struct VkPipeline {
    ctx: Arc<VkContext>,
    pub pipe: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub push_size: u32,
    pub name: String,
}

unsafe impl Send for VkPipeline {}
unsafe impl Sync for VkPipeline {}

impl Drop for VkPipeline {
    fn drop(&mut self) {
        unsafe {
            if self.pipe != vk::Pipeline::null() {
                self.ctx.dev.destroy_pipeline(self.pipe, None);
            }
            if self.layout != vk::PipelineLayout::null() {
                self.ctx.dev.destroy_pipeline_layout(self.layout, None);
            }
        }
    }
}

pub struct VkContext {
    _entry: ash::Entry,
    instance: ash::Instance,
    pub phys: vk::PhysicalDevice,
    dev: ash::Device,
    ext_host_mem: ash::ext::external_memory_host::Device,
    pub queue: vk::Queue,
    pub queue_family: u32,
    pub pool: vk::CommandPool,
    pub fence: vk::Fence,
    pub qpool: vk::QueryPool,
    pub mem_type: u32,
    pub ts_period: f32,
    pub max_push: u32,
    allocated: AtomicUsize,
    pub heap_bytes: usize,
    pub has_coopmat: bool,
    pub has_int_dot: bool,
    pub device_name: String,
}

unsafe impl Send for VkContext {}
unsafe impl Sync for VkContext {}

impl VkContext {
    pub fn init(verbose: bool) -> Arc<Self> {
        let entry = unsafe { ash::Entry::load() }
            .unwrap_or_else(|e| die!("vulkan: failed to load libvulkan: {e}"));

        let app_name = c"inkling";
        let app = vk::ApplicationInfo::default()
            .application_name(app_name)
            .api_version(vk::API_VERSION_1_3);
        let ici = vk::InstanceCreateInfo::default().application_info(&app);
        let instance = vk_check(unsafe { entry.create_instance(&ici, None) }, "vkCreateInstance");

        let devs = vk_check(
            unsafe { instance.enumerate_physical_devices() },
            "vkEnumeratePhysicalDevices",
        );
        if devs.is_empty() {
            die!("no Vulkan device");
        }
        let mut phys = vk::PhysicalDevice::null();
        for &d in &devs {
            let p = unsafe { instance.get_physical_device_properties(d) };
            if p.vendor_id == 0x8086 && p.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU {
                phys = d;
                break;
            }
        }
        if phys == vk::PhysicalDevice::null() {
            phys = devs[0];
        }

        let props = unsafe { instance.get_physical_device_properties(phys) };
        let device_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let ts_period = props.limits.timestamp_period;
        let max_push = props.limits.max_push_constants_size;

        let qf = unsafe { instance.get_physical_device_queue_family_properties(phys) };
        let queue_family = qf
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .unwrap_or_else(|| die!("no compute queue")) as u32;

        let exts = vk_check(
            unsafe { instance.enumerate_device_extension_properties(phys) },
            "vkEnumerateDeviceExtensionProperties",
        );
        let has_ext = |name: &CStr| -> bool {
            exts.iter().any(|x| unsafe { CStr::from_ptr(x.extension_name.as_ptr()) } == name)
        };
        let coopmat_name = ash::khr::cooperative_matrix::NAME;
        let host_mem_name = ash::ext::external_memory_host::NAME;
        let mut has_coopmat = has_ext(coopmat_name);
        let has_int_dot = true;

        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut fcm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let f2_features = {
            let mut f2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut f11)
                .push_next(&mut f12)
                .push_next(&mut f13);
            if has_coopmat {
                f2 = f2.push_next(&mut fcm);
            }
            unsafe { instance.get_physical_device_features2(phys, &mut f2) };
            f2.features
        };
        if f12.buffer_device_address == 0
            || f12.shader_int8 == 0
            || f12.shader_float16 == 0
            || f12.storage_buffer8_bit_access == 0
            || f11.storage_buffer16_bit_access == 0
            || f13.subgroup_size_control == 0
            || f13.synchronization2 == 0
            || f2_features.shader_int64 == 0
        {
            die!("device lacks required features (bda/int8/fp16/8-16bit storage/subgroup size control/synchronization2/int64)");
        }
        has_coopmat = has_coopmat && fcm.cooperative_matrix != 0;

        {
            if !has_ext(host_mem_name) {
                die!("VK_EXT_external_memory_host required");
            }
            let mut dev_exts: Vec<*const i8> = Vec::with_capacity(2);
            if has_coopmat {
                dev_exts.push(coopmat_name.as_ptr());
            }
            dev_exts.push(host_mem_name.as_ptr());

            let mut e11 = vk::PhysicalDeviceVulkan11Features::default()
                .storage_buffer16_bit_access(true);
            let mut e12 = vk::PhysicalDeviceVulkan12Features::default()
                .buffer_device_address(true)
                .shader_int8(true)
                .shader_float16(true)
                .storage_buffer8_bit_access(true)
                .scalar_block_layout(f12.scalar_block_layout != 0);
            let mut e13 = vk::PhysicalDeviceVulkan13Features::default()
                .synchronization2(true)
                .subgroup_size_control(true)
                .compute_full_subgroups(f13.compute_full_subgroups != 0)
                .shader_integer_dot_product(f13.shader_integer_dot_product != 0)
                .maintenance4(f13.maintenance4 != 0);
            let mut ecm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default()
                .cooperative_matrix(true);
            let core_feats = vk::PhysicalDeviceFeatures::default()
                .shader_int64(true)
                .shader_int16(f2_features.shader_int16 != 0);
            let mut e2 = vk::PhysicalDeviceFeatures2::default()
                .features(core_feats)
                .push_next(&mut e11)
                .push_next(&mut e12)
                .push_next(&mut e13);
            if has_coopmat {
                e2 = e2.push_next(&mut ecm);
            }

            let prios = [1.0f32];
            let qci = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family)
                .queue_priorities(&prios)];
            let dci = vk::DeviceCreateInfo::default()
                .push_next(&mut e2)
                .queue_create_infos(&qci)
                .enabled_extension_names(&dev_exts);

            let dev = vk_check(
                unsafe { instance.create_device(phys, &dci, None) },
                "vkCreateDevice",
            );
            let queue = unsafe { dev.get_device_queue(queue_family, 0) };
            let ext_host_mem = ash::ext::external_memory_host::Device::new(&instance, &dev);

            // Probe memory types allowed for storage + BDA buffers
            let buf_bits = {
                let bci = vk::BufferCreateInfo::default()
                    .size(4096)
                    .usage(
                        vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    );
                let probe = vk_check(unsafe { dev.create_buffer(&bci, None) }, "probe buffer");
                let req = unsafe { dev.get_buffer_memory_requirements(probe) };
                unsafe { dev.destroy_buffer(probe, None) };
                req.memory_type_bits
            };
            let mp = unsafe { instance.get_physical_device_memory_properties(phys) };
            let base = vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT;
            let mut mem_type = u32::MAX;
            for i in 0..mp.memory_type_count {
                let f = mp.memory_types[i as usize].property_flags;
                if (buf_bits & (1u32 << i)) != 0
                    && f.contains(base)
                    && !f.contains(vk::MemoryPropertyFlags::HOST_CACHED)
                {
                    mem_type = i;
                    break;
                }
            }
            if mem_type == u32::MAX {
                for i in 0..mp.memory_type_count {
                    let f = mp.memory_types[i as usize].property_flags;
                    if (buf_bits & (1u32 << i)) != 0 && f.contains(base) {
                        mem_type = i;
                        break;
                    }
                }
            }
            if mem_type == u32::MAX {
                die!("no device-local host-visible memory type for buffers");
            }
            let heap_bytes = mp.memory_heaps[mp.memory_types[mem_type as usize].heap_index as usize]
                .size as usize;

            let pci = vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                .queue_family_index(queue_family);
            let pool = vk_check(unsafe { dev.create_command_pool(&pci, None) }, "vkCreateCommandPool");

            let fci = vk::FenceCreateInfo::default();
            let fence = vk_check(unsafe { dev.create_fence(&fci, None) }, "vkCreateFence");

            let qpi = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(4096);
            let qpool = vk_check(unsafe { dev.create_query_pool(&qpi, None) }, "vkCreateQueryPool");

            if verbose {
                eprintln!(
                    "vulkan: {}, push {} B, coopmat {}, mem type {} (flags 0x{:x}, heap {:.2} GiB)",
                    device_name,
                    max_push,
                    has_coopmat as i32,
                    mem_type,
                    mp.memory_types[mem_type as usize].property_flags.as_raw(),
                    heap_bytes as f64 / 1073741824.0
                );
            }

            Arc::new(Self {
                _entry: entry,
                instance,
                phys,
                dev,
                ext_host_mem,
                queue,
                queue_family,
                pool,
                fence,
                qpool,
                mem_type,
                ts_period,
                max_push,
                allocated: AtomicUsize::new(0),
                heap_bytes,
                has_coopmat,
                has_int_dot,
                device_name,
            })
        }
    }

    #[inline]
    pub fn device(&self) -> &ash::Device {
        &self.dev
    }

    #[inline]
    pub fn allocated(&self) -> usize {
        self.allocated.load(Ordering::Relaxed)
    }

    pub fn alloc(self: &Arc<Self>, bytes: usize, what: &str, host_read: bool) -> VkBuffer {
        let bytes = (bytes + 4095) & !4095usize;
        if bytes > (4usize << 30) {
            die!("vulkan: {what}: {bytes} bytes exceeds maxBufferSize");
        }
        let mut ebi = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let mut bci = vk::BufferCreateInfo::default()
            .size(bytes as u64)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::INDIRECT_BUFFER,
            );
        if host_read {
            bci = bci.push_next(&mut ebi);
        }
        let buf = vk_check(unsafe { self.dev.create_buffer(&bci, None) }, what);
        let req = unsafe { self.dev.get_buffer_memory_requirements(buf) };

        let mut fi = vk::MemoryAllocateFlagsInfo::default()
            .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut alloc_size = req.size;
        let mut mem_type_idx = self.mem_type;
        let mut host_ptr: *mut u8 = std::ptr::null_mut();
        let mut imp = vk::ImportMemoryHostPointerInfoEXT::default();

        if host_read {
            let p = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    bytes,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if p == libc::MAP_FAILED {
                die!("vulkan: mmap {bytes} bytes for {what} failed");
            }
            let mut hpp = vk::MemoryHostPointerPropertiesEXT::default();
            let hpp_res = unsafe {
                (self.ext_host_mem.fp().get_memory_host_pointer_properties_ext)(
                    self.dev.handle(),
                    vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                    p,
                    &mut hpp,
                )
            };
            if hpp_res != vk::Result::SUCCESS {
                die!("vulkan: vkGetMemoryHostPointerPropertiesEXT failed ({:?})", hpp_res);
            }
            let types = req.memory_type_bits & hpp.memory_type_bits;
            if types == 0 {
                die!("vulkan: no memory type for imported host memory ({what})");
            }
            imp = imp
                .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
                .host_pointer(p);
            alloc_size = bytes as u64;
            mem_type_idx = types.trailing_zeros();
            host_ptr = p as *mut u8;
        }

        let mut mai = vk::MemoryAllocateInfo::default()
            .allocation_size(alloc_size)
            .memory_type_index(mem_type_idx)
            .push_next(&mut fi);
        if host_read {
            mai = mai.push_next(&mut imp);
        }

        let mem = match unsafe { self.dev.allocate_memory(&mai, None) } {
            Ok(m) => m,
            Err(r) => die!(
                "vulkan: allocating {:.1} MiB for {what} failed ({:?})",
                bytes as f64 / 1048576.0,
                r
            ),
        };
        vk_check(
            unsafe { self.dev.bind_buffer_memory(buf, mem, 0) },
            "vkBindBufferMemory",
        );
        if !host_read {
            let mapped = vk_check(
                unsafe {
                    self.dev
                        .map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                },
                "vkMapMemory",
            );
            host_ptr = mapped as *mut u8;
        }
        let ai = vk::BufferDeviceAddressInfo::default().buffer(buf);
        let addr = unsafe { self.dev.get_buffer_device_address(&ai) };
        self.allocated.fetch_add(alloc_size as usize, Ordering::Relaxed);

        VkBuffer {
            ctx: Arc::clone(self),
            buf,
            mem,
            host: host_ptr,
            size: alloc_size as usize,
            addr,
            imported: host_read,
        }
    }

    pub fn pipeline(
        self: &Arc<Self>,
        name: &str,
        spv: &[u32],
        push_size: u32,
        spec: &[u32],
        subgroup_size: u32,
    ) -> VkPipeline {
        if push_size > self.max_push {
            die!("{name}: push constants {push_size} > {}", self.max_push);
        }
        let smi = vk::ShaderModuleCreateInfo::default().code(spv);
        let shader_mod = vk_check(unsafe { self.dev.create_shader_module(&smi, None) }, name);

        let pcr = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: push_size,
        }];
        let mut pli = vk::PipelineLayoutCreateInfo::default();
        if push_size > 0 {
            pli = pli.push_constant_ranges(&pcr);
        }
        let layout = vk_check(unsafe { self.dev.create_pipeline_layout(&pli, None) }, name);

        let entries: Vec<vk::SpecializationMapEntry> = (0..spec.len())
            .map(|i| vk::SpecializationMapEntry {
                constant_id: i as u32,
                offset: (i * 4) as u32,
                size: 4,
            })
            .collect();
        let spec_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(spec.as_ptr() as *const u8, spec.len() * 4)
        };
        let si = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(spec_bytes);

        let mut rss = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(subgroup_size);

        let entry_name = CString::new("main").unwrap();
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_mod)
            .name(&entry_name);
        if !entries.is_empty() {
            stage = stage.specialization_info(&si);
        }
        if subgroup_size > 0 {
            stage = stage
                .push_next(&mut rss)
                .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
        }

        let cpi = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout)];
        let pipes = match unsafe {
            self.dev
                .create_compute_pipelines(vk::PipelineCache::null(), &cpi, None)
        } {
            Ok(v) => v,
            Err((_, e)) => die!("vulkan: {name} failed ({:?})", e),
        };
        unsafe { self.dev.destroy_shader_module(shader_mod, None) };

        VkPipeline {
            ctx: Arc::clone(self),
            pipe: pipes[0],
            layout,
            push_size,
            name: name.to_string(),
        }
    }

    pub fn begin(&self, one_time: bool) -> vk::CommandBuffer {
        let ai = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cbs = vk_check(
            unsafe { self.dev.allocate_command_buffers(&ai) },
            "vkAllocateCommandBuffers",
        );
        let cb = cbs[0];
        let bi = vk::CommandBufferBeginInfo::default().flags(if one_time {
            vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
        } else {
            vk::CommandBufferUsageFlags::empty()
        });
        vk_check(
            unsafe { self.dev.begin_command_buffer(cb, &bi) },
            "vkBeginCommandBuffer",
        );
        cb
    }

    #[inline]
    pub fn dispatch_bytes(
        &self,
        cb: vk::CommandBuffer,
        p: &VkPipeline,
        push: &[u8],
        gx: u32,
        gy: u32,
        gz: u32,
    ) {
        unsafe {
            self.dev
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipe);
            if p.push_size > 0 {
                let len = (p.push_size as usize).min(push.len());
                self.dev.cmd_push_constants(
                    cb,
                    p.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &push[..len],
                );
            }
            self.dev.cmd_dispatch(cb, gx, gy, gz);
        }
    }

    #[inline]
    pub fn dispatch_bytes_cached(
        &self,
        cb: vk::CommandBuffer,
        bound: &mut vk::Pipeline,
        p: &VkPipeline,
        push: &[u8],
        gx: u32,
        gy: u32,
        gz: u32,
    ) {
        unsafe {
            if *bound != p.pipe {
                self.dev
                    .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipe);
                *bound = p.pipe;
            }
            if p.push_size > 0 {
                let len = (p.push_size as usize).min(push.len());
                self.dev.cmd_push_constants(
                    cb,
                    p.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &push[..len],
                );
            }
            self.dev.cmd_dispatch(cb, gx, gy, gz);
        }
    }

    #[inline]
    pub fn dispatch_cached<T: Copy>(
        &self,
        cb: vk::CommandBuffer,
        bound: &mut vk::Pipeline,
        p: &VkPipeline,
        push: &T,
        gx: u32,
        gy: u32,
        gz: u32,
    ) {
        self.dispatch_bytes_cached(cb, bound, p, as_bytes(push), gx, gy, gz);
    }

    #[inline]
    pub fn dispatch<T: Copy>(
        &self,
        cb: vk::CommandBuffer,
        p: &VkPipeline,
        push: &T,
        gx: u32,
        gy: u32,
        gz: u32,
    ) {
        self.dispatch_bytes(cb, p, as_bytes(push), gx, gy, gz);
    }

    #[inline]
    pub fn dispatch_indirect_bytes_cached(
        &self,
        cb: vk::CommandBuffer,
        bound: &mut vk::Pipeline,
        p: &VkPipeline,
        push: &[u8],
        buf: vk::Buffer,
        offset: u64,
    ) {
        unsafe {
            if *bound != p.pipe {
                self.dev
                    .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipe);
                *bound = p.pipe;
            }
            if p.push_size > 0 {
                let len = (p.push_size as usize).min(push.len());
                self.dev.cmd_push_constants(
                    cb,
                    p.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &push[..len],
                );
            }
            self.dev.cmd_dispatch_indirect(cb, buf, offset);
        }
    }

    #[inline]
    pub fn dispatch_indirect_bytes(
        &self,
        cb: vk::CommandBuffer,
        p: &VkPipeline,
        push: &[u8],
        buf: vk::Buffer,
        offset: u64,
    ) {
        unsafe {
            self.dev
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipe);
            if p.push_size > 0 {
                let len = (p.push_size as usize).min(push.len());
                self.dev.cmd_push_constants(
                    cb,
                    p.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &push[..len],
                );
            }
            self.dev.cmd_dispatch_indirect(cb, buf, offset);
        }
    }

    #[inline]
    pub fn dispatch_indirect<T: Copy>(
        &self,
        cb: vk::CommandBuffer,
        p: &VkPipeline,
        push: &T,
        buf: vk::Buffer,
        offset: u64,
    ) {
        self.dispatch_indirect_bytes(cb, p, as_bytes(push), buf, offset);
    }

    /// compute -> compute barrier
    #[inline]
    pub fn barrier(&self, cb: vk::CommandBuffer) {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
        let di = vk::DependencyInfo::default().memory_barriers(&mb);
        unsafe { self.dev.cmd_pipeline_barrier2(cb, &di) };
    }

    /// compute/transfer -> compute/transfer/indirect barrier
    #[inline]
    pub fn barrier_full(&self, cb: vk::CommandBuffer) {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER,
            )
            .src_access_mask(
                vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE,
            )
            .dst_stage_mask(
                vk::PipelineStageFlags2::COMPUTE_SHADER
                    | vk::PipelineStageFlags2::TRANSFER
                    | vk::PipelineStageFlags2::DRAW_INDIRECT,
            )
            .dst_access_mask(
                vk::AccessFlags2::SHADER_READ
                    | vk::AccessFlags2::SHADER_WRITE
                    | vk::AccessFlags2::TRANSFER_READ
                    | vk::AccessFlags2::TRANSFER_WRITE
                    | vk::AccessFlags2::INDIRECT_COMMAND_READ,
            )];
        let di = vk::DependencyInfo::default().memory_barriers(&mb);
        unsafe { self.dev.cmd_pipeline_barrier2(cb, &di) };
    }

    #[inline]
    pub fn end(&self, cb: vk::CommandBuffer) {
        vk_check(unsafe { self.dev.end_command_buffer(cb) }, "vkEndCommandBuffer");
    }

    pub fn submit(&self, cb: vk::CommandBuffer) {
        let cbs = [cb];
        let si = [vk::SubmitInfo::default().command_buffers(&cbs)];
        vk_check(
            unsafe { self.dev.queue_submit(self.queue, &si, self.fence) },
            "vkQueueSubmit",
        );
    }

    pub fn submit_nofence(&self, cb: vk::CommandBuffer) {
        let cbs = [cb];
        let si = [vk::SubmitInfo::default().command_buffers(&cbs)];
        vk_check(
            unsafe { self.dev.queue_submit(self.queue, &si, vk::Fence::null()) },
            "vkQueueSubmit",
        );
    }

    pub fn wait(&self) {
        let fences = [self.fence];
        vk_check(
            unsafe { self.dev.wait_for_fences(&fences, true, u64::MAX) },
            "vkWaitForFences",
        );
        vk_check(unsafe { self.dev.reset_fences(&fences) }, "vkResetFences");
    }

    pub fn wait_timeout(&self, timeout_ns: u64) -> bool {
        let fences = [self.fence];
        match unsafe { self.dev.wait_for_fences(&fences, true, timeout_ns) } {
            Ok(()) => {
                vk_check(unsafe { self.dev.reset_fences(&fences) }, "vkResetFences");
                true
            }
            Err(vk::Result::TIMEOUT) => false,
            Err(e) => die!("vulkan: vkWaitForFences failed ({:?})", e),
        }
    }

    pub fn submit_wait(&self, cb: vk::CommandBuffer) {
        self.submit(cb);
        self.wait();
    }

    pub fn free_cmd(&self, cb: vk::CommandBuffer) {
        unsafe { self.dev.free_command_buffers(self.pool, &[cb]) };
    }

    pub fn timestamp(&self, cb: vk::CommandBuffer, idx: u32, reset_count: u32) {
        unsafe {
            if idx == 0 {
                self.dev.cmd_reset_query_pool(cb, self.qpool, 0, reset_count);
            }
            self.dev.cmd_write_timestamp2(
                cb,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                self.qpool,
                idx,
            );
        }
    }

    pub fn read_timestamps(&self, n: u32) -> Vec<f64> {
        let mut raw = vec![0u64; n as usize];
        vk_check(
            unsafe {
                self.dev.get_query_pool_results(
                    self.qpool,
                    0,
                    &mut raw,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            },
            "vkGetQueryPoolResults",
        );
        let t0 = raw.first().copied().unwrap_or(0);
        raw.into_iter()
            .map(|r| (r.wrapping_sub(t0)) as f64 * self.ts_period as f64 * 1e-6)
            .collect()
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.dev.device_wait_idle();
            self.dev.destroy_query_pool(self.qpool, None);
            self.dev.destroy_fence(self.fence, None);
            self.dev.destroy_command_pool(self.pool, None);
            self.dev.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
