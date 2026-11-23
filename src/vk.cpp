#include <sys/mman.h>
#include "vk.h"
#include "util.h"

#include <cstring>

void vk_check(VkResult r, const char * what) {
    if (r != VK_SUCCESS) die("vulkan: %s failed (%d)", what, (int) r);
}

void vk_context::init(bool verbose) {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "inkling";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    vk_check(vkCreateInstance(&ici, nullptr, &instance), "vkCreateInstance");

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance, &n, nullptr);
    std::vector<VkPhysicalDevice> devs(n);
    vkEnumeratePhysicalDevices(instance, &n, devs.data());
    for (auto d : devs) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(d, &p);
        if (p.vendorID == 0x8086 && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) { phys = d; break; }
    }
    if (!phys) {
        if (devs.empty()) die("no Vulkan device");
        phys = devs[0];
    }
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys, &props);
    device_name = props.deviceName;
    ts_period = props.limits.timestampPeriod;
    max_push = props.limits.maxPushConstantsSize;

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qf.data());
    queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < nq; ++i) {
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { queue_family = i; break; }
    }
    if (queue_family == UINT32_MAX) die("no compute queue");

    uint32_t next = 0;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &next, nullptr);
    std::vector<VkExtensionProperties> exts(next);
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &next, exts.data());
    auto has_ext = [&](const char * e) {
        for (auto & x : exts) if (!strcmp(x.extensionName, e)) return true;
        return false;
    };
    has_coopmat = has_ext(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    has_int_dot = true; // core in 1.3

    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f11; f11.pNext = &f12; f12.pNext = &f13;
    if (has_coopmat) f13.pNext = &fcm;
    vkGetPhysicalDeviceFeatures2(phys, &f2);
    if (!f12.bufferDeviceAddress || !f12.shaderInt8 || !f12.shaderFloat16 || !f12.storageBuffer8BitAccess ||
        !f11.storageBuffer16BitAccess || !f13.subgroupSizeControl || !f2.features.shaderInt64) {
        die("device lacks required features (bda/int8/fp16/8-16bit storage/subgroup size control/int64)");
    }
    has_coopmat = has_coopmat && fcm.cooperativeMatrix;

    // enable exactly what we use
    VkPhysicalDeviceVulkan11Features e11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    e11.storageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceVulkan12Features e12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    e12.bufferDeviceAddress = VK_TRUE;
    e12.shaderInt8 = VK_TRUE;
    e12.shaderFloat16 = VK_TRUE;
    e12.storageBuffer8BitAccess = VK_TRUE;
    e12.scalarBlockLayout = f12.scalarBlockLayout;
    VkPhysicalDeviceVulkan13Features e13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    e13.subgroupSizeControl = VK_TRUE;
    e13.computeFullSubgroups = f13.computeFullSubgroups;
    e13.shaderIntegerDotProduct = f13.shaderIntegerDotProduct;
    e13.maintenance4 = f13.maintenance4;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR ecm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    ecm.cooperativeMatrix = VK_TRUE;
    VkPhysicalDeviceFeatures2 e2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    e2.features.shaderInt64 = VK_TRUE;
    e2.features.shaderInt16 = f2.features.shaderInt16;
    e2.pNext = &e11; e11.pNext = &e12; e12.pNext = &e13;
    if (has_coopmat) e13.pNext = &ecm;

    std::vector<const char *> dev_exts;
    if (has_coopmat) dev_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    if (!has_ext(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME)) die("VK_EXT_external_memory_host required");
    dev_exts.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &e2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t) dev_exts.size();
    dci.ppEnabledExtensionNames = dev_exts.data();
    vk_check(vkCreateDevice(phys, &dci, nullptr, &dev), "vkCreateDevice");
    vkGetDeviceQueue(dev, queue_family, 0, &queue);

    // memory types allowed for our storage buffers; on ANV types 2/3 belong to a 2 GiB descriptor-buffer VA
    // pool and are excluded by the buffer's memoryTypeBits
    uint32_t buf_bits;
    {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = 4096;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        VkBuffer probe;
        vk_check(vkCreateBuffer(dev, &bci, nullptr, &probe), "probe buffer");
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev, probe, &req);
        vkDestroyBuffer(dev, probe, nullptr);
        buf_bits = req.memoryTypeBits;
    }
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    const VkMemoryPropertyFlags base = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    mem_type = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount && mem_type == UINT32_MAX; ++i) {
        const VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
        if ((buf_bits & (1u << i)) && (f & base) == base && !(f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) mem_type = i;
    }
    for (uint32_t i = 0; i < mp.memoryTypeCount && mem_type == UINT32_MAX; ++i)
        if ((buf_bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & base) == base) mem_type = i;
    if (mem_type == UINT32_MAX) die("no device-local host-visible memory type for buffers");
    heap_bytes = mp.memoryHeaps[mp.memoryTypes[mem_type].heapIndex].size;

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = queue_family;
    vk_check(vkCreateCommandPool(dev, &pci, nullptr, &pool), "vkCreateCommandPool");
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vk_check(vkCreateFence(dev, &fci, nullptr, &fence), "vkCreateFence");
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = 4096;
    vk_check(vkCreateQueryPool(dev, &qpi, nullptr, &qpool), "vkCreateQueryPool");

    if (verbose) {
        fprintf(stderr, "vulkan: %s, push %u B, coopmat %d, mem type %u (flags 0x%x, heap %.2f GiB)\n", device_name.c_str(), max_push,
                (int) has_coopmat, mem_type, mp.memoryTypes[mem_type].propertyFlags, heap_bytes / 1073741824.0);
    }
}

void vk_context::destroy() {
    if (!dev) return;
    vkDeviceWaitIdle(dev);
    vkDestroyQueryPool(dev, qpool, nullptr);
    vkDestroyFence(dev, fence, nullptr);
    vkDestroyCommandPool(dev, pool, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(instance, nullptr);
    dev = VK_NULL_HANDLE;
}

// GPU data: native device memory (system RAM on this iGPU, ~88 GB/s GPU streaming).
// host_read: plain anonymous memory imported with VK_EXT_external_memory_host. CPU reads of the "host cached"
// device memory type run uncached here (~16 MB/s); imported pages are ordinary write-back memory for the CPU
// (the GPU side is slower, 37-67 GB/s, which is irrelevant for small result buffers).
vk_buffer vk_context::alloc(size_t bytes, const char * what, bool host_read) {
    vk_buffer b;
    bytes = (bytes + 4095) & ~size_t(4095);
    if (bytes > (size_t(4) << 30)) die("vulkan: %s: %zu bytes exceeds maxBufferSize", what, bytes);
    b.size = bytes;
    VkExternalMemoryBufferCreateInfo ebi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    ebi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.pNext = host_read ? &ebi : nullptr;
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    vk_check(vkCreateBuffer(dev, &bci, nullptr, &b.buf), what);
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, b.buf, &req);
    VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.pNext = &fi;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mem_type;
    VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    if (host_read) {
        void * p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) die("vulkan: mmap %zu bytes for %s failed", bytes, what);
        static auto get_props = (PFN_vkGetMemoryHostPointerPropertiesEXT) vkGetDeviceProcAddr(dev, "vkGetMemoryHostPointerPropertiesEXT");
        VkMemoryHostPointerPropertiesEXT hpp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        vk_check(get_props(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, p, &hpp), "vkGetMemoryHostPointerPropertiesEXT");
        const uint32_t types = req.memoryTypeBits & hpp.memoryTypeBits;
        if (!types) die("vulkan: no memory type for imported host memory (%s)", what);
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        imp.pHostPointer = p;
        fi.pNext = &imp;
        mai.allocationSize = bytes;
        mai.memoryTypeIndex = (uint32_t) __builtin_ctz(types);
        b.host = (uint8_t *) p;
        b.imported = true;
    }
    VkResult r = vkAllocateMemory(dev, &mai, nullptr, &b.mem);
    if (r != VK_SUCCESS) die("vulkan: allocating %.1f MiB for %s failed (%d)", bytes / 1048576.0, what, (int) r);
    vk_check(vkBindBufferMemory(dev, b.buf, b.mem, 0), "vkBindBufferMemory");
    if (!host_read) vk_check(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, (void **) &b.host), "vkMapMemory");
    VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    ai.buffer = b.buf;
    b.addr = vkGetBufferDeviceAddress(dev, &ai);
    allocated += mai.allocationSize;
    return b;
}

void vk_context::free(vk_buffer & b) {
    if (!b.buf) return;
    vkDestroyBuffer(dev, b.buf, nullptr);
    vkFreeMemory(dev, b.mem, nullptr);
    if (b.imported) munmap(b.host, b.size);
    allocated -= b.size;
    b = {};
}


vk_pipeline vk_context::pipeline(const char * name, const uint32_t * spv, size_t spv_bytes, uint32_t push_size,
                                 const vk_spec & spec, uint32_t subgroup_size) {
    vk_pipeline p;
    p.name = name;
    p.push_size = push_size;
    if (push_size > max_push) die("%s: push constants %u > %u", name, push_size, max_push);

    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = spv_bytes;
    smi.pCode = spv;
    VkShaderModule mod;
    vk_check(vkCreateShaderModule(dev, &smi, nullptr, &mod), name);

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.pushConstantRangeCount = push_size ? 1 : 0;
    pli.pPushConstantRanges = &pcr;
    vk_check(vkCreatePipelineLayout(dev, &pli, nullptr, &p.layout), name);

    std::vector<VkSpecializationMapEntry> entries(spec.values.size());
    for (uint32_t i = 0; i < entries.size(); ++i) entries[i] = {i, i * 4, 4};
    VkSpecializationInfo si{(uint32_t) entries.size(), entries.data(), spec.values.size() * 4, spec.values.data()};

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    rss.requiredSubgroupSize = subgroup_size;

    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = mod;
    cpi.stage.pName = "main";
    cpi.stage.pSpecializationInfo = entries.empty() ? nullptr : &si;
    if (subgroup_size) {
        cpi.stage.pNext = &rss;
        cpi.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    cpi.layout = p.layout;
    vk_check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &p.pipe), name);
    vkDestroyShaderModule(dev, mod, nullptr);
    return p;
}

VkCommandBuffer vk_context::begin(bool one_time) {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cb;
    vk_check(vkAllocateCommandBuffers(dev, &ai, &cb), "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = one_time ? VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT : 0;
    vk_check(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer");
    return cb;
}

void vk_context::dispatch(VkCommandBuffer cb, const vk_pipeline & p, const void * push, uint32_t gx, uint32_t gy, uint32_t gz) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
    if (p.push_size) vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p.push_size, push);
    vkCmdDispatch(cb, gx, gy, gz);
}

void vk_context::dispatch_indirect(VkCommandBuffer cb, const vk_pipeline & p, const void * push, VkBuffer buf, VkDeviceSize offset) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
    if (p.push_size) vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p.push_size, push);
    vkCmdDispatchIndirect(cb, buf, offset);
}

// compute -> compute: everything the engine records between dispatches
void vk_context::barrier(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cb, &di);
}

// compute/transfer -> compute/transfer/indirect arguments: before indirect dispatches and around buffer copies
// (measured ~4% slower per decode step than barrier() when used after every dispatch)
void vk_context::barrier_full(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
                       VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cb, &di);
}

void vk_context::end(VkCommandBuffer cb) { vk_check(vkEndCommandBuffer(cb), "vkEndCommandBuffer"); }

void vk_context::submit(VkCommandBuffer cb) {
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    vk_check(vkQueueSubmit(queue, 1, &si, fence), "vkQueueSubmit");
}

void vk_context::wait() {
    vk_check(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    vkResetFences(dev, 1, &fence);
}

bool vk_context::wait_timeout(uint64_t timeout_ns) {
    VkResult r = vkWaitForFences(dev, 1, &fence, VK_TRUE, timeout_ns);
    if (r == VK_TIMEOUT) return false;
    vk_check(r, "vkWaitForFences");
    vkResetFences(dev, 1, &fence);
    return true;
}

void vk_context::submit_wait(VkCommandBuffer cb) {
    submit(cb);
    wait();
}

void vk_context::free_cmd(VkCommandBuffer cb) { vkFreeCommandBuffers(dev, pool, 1, &cb); }

void vk_context::timestamp(VkCommandBuffer cb, uint32_t idx, uint32_t reset_count) {
    if (idx == 0) vkCmdResetQueryPool(cb, qpool, 0, reset_count);
    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qpool, idx);
}

std::vector<double> vk_context::read_timestamps(uint32_t n) {
    std::vector<uint64_t> raw(n);
    vk_check(vkGetQueryPoolResults(dev, qpool, 0, n, n * 8, raw.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
             "vkGetQueryPoolResults");
    std::vector<double> ms(n);
    for (uint32_t i = 0; i < n; ++i) ms[i] = (raw[i] - raw[0]) * ts_period * 1e-6;
    return ms;
}
