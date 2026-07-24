use ash::{vk, Instance};

pub use crate::scene::texture_data::TextureData;
use crate::scene::texture_data::{GpuImage, TexFormat};

pub struct Texture {
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub view: vk::ImageView,
    pub mip_levels: u32,
}

/// Logical format → Vulkan format.
pub fn vk_format(fmt: TexFormat) -> vk::Format {
    use TexFormat::*;
    match fmt {
        Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
        Rgba8UnormSrgb => vk::Format::R8G8B8A8_SRGB,
        Bgra8Unorm => vk::Format::B8G8R8A8_UNORM,
        Bgra8UnormSrgb => vk::Format::B8G8R8A8_SRGB,
        R8Unorm => vk::Format::R8_UNORM,
        Rg8Unorm => vk::Format::R8G8_UNORM,
        R16Float => vk::Format::R16_SFLOAT,
        Rg16Float => vk::Format::R16G16_SFLOAT,
        Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
        R32Float => vk::Format::R32_SFLOAT,
        Rgba32Float => vk::Format::R32G32B32A32_SFLOAT,
        Rgb9e5Ufloat => vk::Format::E5B9G9R9_UFLOAT_PACK32,
        Bc1RgbaUnorm => vk::Format::BC1_RGBA_UNORM_BLOCK,
        Bc1RgbaUnormSrgb => vk::Format::BC1_RGBA_SRGB_BLOCK,
        Bc2RgbaUnorm => vk::Format::BC2_UNORM_BLOCK,
        Bc2RgbaUnormSrgb => vk::Format::BC2_SRGB_BLOCK,
        Bc3RgbaUnorm => vk::Format::BC3_UNORM_BLOCK,
        Bc3RgbaUnormSrgb => vk::Format::BC3_SRGB_BLOCK,
        Bc4RUnorm => vk::Format::BC4_UNORM_BLOCK,
        Bc5RgUnorm => vk::Format::BC5_UNORM_BLOCK,
        Bc6hRgbUfloat => vk::Format::BC6H_UFLOAT_BLOCK,
        Bc7RgbaUnorm => vk::Format::BC7_UNORM_BLOCK,
        Bc7RgbaUnormSrgb => vk::Format::BC7_SRGB_BLOCK,
    }
}

/// Whether the device can sample this format with optimal tiling.
pub fn format_supported(
    instance: &Instance,
    physical_device: vk::PhysicalDevice,
    fmt: vk::Format,
) -> bool {
    let props =
        unsafe { instance.get_physical_device_format_properties(physical_device, fmt) };
    props
        .optimal_tiling_features
        .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
}

impl Texture {
    pub fn from_file(
        instance: &Instance,
        device: &ash::Device,
        physical_device: vk::PhysicalDevice,
        command_pool: vk::CommandPool,
        queue: vk::Queue,
        path: &str,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        // Load image from file using image crate
        let img = image::open(path)?;
        let rgba = img.to_rgba8();
        let (width, height) = rgba.dimensions();
        let pixels = rgba.into_raw();
        
        let texture_data = TextureData::new(pixels, width, height);
        Self::create(instance, device, physical_device, command_pool, queue, &texture_data)
    }

    /// Legacy single-level RGBA8 path (default textures, examples).
    pub fn create(
        instance: &Instance,
        device: &ash::Device,
        physical_device: vk::PhysicalDevice,
        command_pool: vk::CommandPool,
        queue: vk::Queue,
        texture_data: &TextureData,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let img = GpuImage::rgba8(
            texture_data.pixels.clone(),
            texture_data.width,
            texture_data.height,
            texture_data.srgb,
        );
        Self::from_gpu_image(instance, device, physical_device, command_pool, queue, &img)
    }

    /// Upload any supported format with its full mip chain.
    pub fn from_gpu_image(
        instance: &Instance,
        device: &ash::Device,
        physical_device: vk::PhysicalDevice,
        command_pool: vk::CommandPool,
        queue: vk::Queue,
        img: &GpuImage,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if img.mips.is_empty() {
            return Err("GpuImage has no mip levels".into());
        }
        let format = vk_format(img.format);
        let mip_levels = img.mips.len() as u32;

        // All mips packed into one staging buffer (per-level offsets tracked).
        let total: usize = img.mips.iter().map(|m| m.bytes.len()).sum();
        let (staging_buffer, staging_memory) = create_buffer(
            instance,
            device,
            physical_device,
            total.max(1) as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let mut offsets = Vec::with_capacity(img.mips.len());
        unsafe {
            let data = device.map_memory(
                staging_memory,
                0,
                total.max(1) as vk::DeviceSize,
                vk::MemoryMapFlags::empty(),
            )? as *mut u8;
            let mut off = 0usize;
            for m in &img.mips {
                offsets.push(off);
                std::ptr::copy_nonoverlapping(m.bytes.as_ptr(), data.add(off), m.bytes.len());
                off += m.bytes.len();
            }
            device.unmap_memory(staging_memory);
        }

        let (image, memory) = create_image_mip(
            instance,
            device,
            physical_device,
            img.width(),
            img.height(),
            mip_levels,
            format,
        )?;

        transition_image_layout(
            device,
            command_pool,
            queue,
            image,
            mip_levels,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        )?;

        // One copy region per mip level.
        let regions: Vec<vk::BufferImageCopy> = img
            .mips
            .iter()
            .enumerate()
            .map(|(i, m)| {
                vk::BufferImageCopy::default()
                    .buffer_offset(offsets[i] as vk::DeviceSize)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: i as u32,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: m.width,
                        height: m.height,
                        depth: 1,
                    })
            })
            .collect();
        let cb = begin_single_time_commands(device, command_pool)?;
        unsafe {
            device.cmd_copy_buffer_to_image(
                cb,
                staging_buffer,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &regions,
            );
        }
        end_single_time_commands(device, command_pool, queue, cb)?;

        transition_image_layout(
            device,
            command_pool,
            queue,
            image,
            mip_levels,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )?;

        unsafe {
            device.destroy_buffer(staging_buffer, None);
            device.free_memory(staging_memory, None);
        }

        let view = create_image_view_mip(device, image, format, mip_levels)?;
        Ok(Self {
            image,
            memory,
            view,
            mip_levels,
        })
    }

    /// Single-mip 3D texture (tonemapping LUTs). `bytes` is x-fastest, then y,
    /// then z (matches wgpu's 3D upload order).
    pub fn create_3d(
        instance: &Instance,
        device: &ash::Device,
        physical_device: vk::PhysicalDevice,
        command_pool: vk::CommandPool,
        queue: vk::Queue,
        bytes: &[u8],
        dims: (u32, u32, u32),
        fmt: TexFormat,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let format = vk_format(fmt);
        let (staging_buffer, staging_memory) = create_buffer(
            instance,
            device,
            physical_device,
            bytes.len().max(1) as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        unsafe {
            let ptr = device.map_memory(
                staging_memory,
                0,
                bytes.len().max(1) as vk::DeviceSize,
                vk::MemoryMapFlags::empty(),
            )?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr as *mut u8, bytes.len());
            device.unmap_memory(staging_memory);
        }

        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_3D)
            .extent(vk::Extent3D {
                width: dims.0,
                height: dims.1,
                depth: dims.2,
            })
            .mip_levels(1)
            .array_layers(1)
            .format(format)
            .tiling(vk::ImageTiling::OPTIMAL)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .samples(vk::SampleCountFlags::TYPE_1);
        let image = unsafe { device.create_image(&image_info, None)? };
        let req = unsafe { device.get_image_memory_requirements(image) };
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(find_memory_type(
                instance,
                physical_device,
                req.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?);
        let memory = unsafe { device.allocate_memory(&alloc, None)? };
        unsafe { device.bind_image_memory(image, memory, 0)? };

        transition_image_layout(
            device,
            command_pool,
            queue,
            image,
            1,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        )?;
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: dims.0,
                height: dims.1,
                depth: dims.2,
            });
        let cb = begin_single_time_commands(device, command_pool)?;
        unsafe {
            device.cmd_copy_buffer_to_image(
                cb,
                staging_buffer,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
        }
        end_single_time_commands(device, command_pool, queue, cb)?;
        transition_image_layout(
            device,
            command_pool,
            queue,
            image,
            1,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )?;
        unsafe {
            device.destroy_buffer(staging_buffer, None);
            device.free_memory(staging_memory, None);
        }

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_3D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = unsafe { device.create_image_view(&view_info, None)? };
        Ok(Self {
            image,
            memory,
            view,
            mip_levels: 1,
        })
    }

    pub fn destroy(&self, device: &ash::Device) {
        unsafe {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// Sampler matching a Bevy image's filter/wrap settings.
pub fn create_sampler_from_desc(
    device: &ash::Device,
    desc: &crate::scene::texture_data::SamplerDesc,
) -> Result<vk::Sampler, Box<dyn std::error::Error>> {
    use crate::scene::texture_data::{WRAP_MIRROR, WRAP_REPEAT};
    let filter = |linear: bool| {
        if linear {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        }
    };
    let wrap = |w: u8| match w {
        WRAP_REPEAT => vk::SamplerAddressMode::REPEAT,
        WRAP_MIRROR => vk::SamplerAddressMode::MIRRORED_REPEAT,
        _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
    };
    let sampler_info = vk::SamplerCreateInfo::default()
        .mag_filter(filter(desc.mag_linear))
        .min_filter(filter(desc.min_linear))
        .address_mode_u(wrap(desc.wrap_u))
        .address_mode_v(wrap(desc.wrap_v))
        .address_mode_w(wrap(desc.wrap_u))
        .anisotropy_enable(false)
        .border_color(vk::BorderColor::INT_OPAQUE_BLACK)
        .unnormalized_coordinates(false)
        .compare_enable(false)
        .compare_op(vk::CompareOp::ALWAYS)
        .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
        .mip_lod_bias(0.0)
        .min_lod(0.0)
        // Sample all mips; single-mip images clamp to level 0 automatically.
        .max_lod(vk::LOD_CLAMP_NONE);
    Ok(unsafe { device.create_sampler(&sampler_info, None)? })
}

pub fn create_texture_sampler(device: &ash::Device) -> Result<vk::Sampler, Box<dyn std::error::Error>> {
    let sampler_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .address_mode_u(vk::SamplerAddressMode::REPEAT)
        .address_mode_v(vk::SamplerAddressMode::REPEAT)
        .address_mode_w(vk::SamplerAddressMode::REPEAT)
        .anisotropy_enable(true)
        .max_anisotropy(16.0)
        .border_color(vk::BorderColor::INT_OPAQUE_BLACK)
        .unnormalized_coordinates(false)
        .compare_enable(false)
        .compare_op(vk::CompareOp::ALWAYS)
        .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
        .mip_lod_bias(0.0)
        .min_lod(0.0)
        .max_lod(0.0);
    
    let sampler = unsafe { device.create_sampler(&sampler_info, None)? };
    Ok(sampler)
}

fn create_buffer(
    instance: &Instance,
    device: &ash::Device,
    physical_device: vk::PhysicalDevice,
    size: vk::DeviceSize,
    usage: vk::BufferUsageFlags,
    properties: vk::MemoryPropertyFlags,
) -> Result<(vk::Buffer, vk::DeviceMemory), Box<dyn std::error::Error>> {
    let buffer_info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    
    let buffer = unsafe { device.create_buffer(&buffer_info, None)? };
    
    let mem_requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
    
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(mem_requirements.size)
        .memory_type_index(find_memory_type(
            instance,
            physical_device,
            mem_requirements.memory_type_bits,
            properties,
        )?);
    
    let buffer_memory = unsafe { device.allocate_memory(&alloc_info, None)? };
    
    unsafe { device.bind_buffer_memory(buffer, buffer_memory, 0)? };
    
    Ok((buffer, buffer_memory))
}

fn create_image_mip(
    instance: &Instance,
    device: &ash::Device,
    physical_device: vk::PhysicalDevice,
    width: u32,
    height: u32,
    mip_levels: u32,
    format: vk::Format,
) -> Result<(vk::Image, vk::DeviceMemory), Box<dyn std::error::Error>> {
    let image_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })
        .mip_levels(mip_levels.max(1))
        .array_layers(1)
        .format(format)
        .tiling(vk::ImageTiling::OPTIMAL)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .samples(vk::SampleCountFlags::TYPE_1);

    let image = unsafe { device.create_image(&image_info, None)? };
    
    let mem_requirements = unsafe { device.get_image_memory_requirements(image) };
    
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(mem_requirements.size)
        .memory_type_index(find_memory_type(
            instance,
            physical_device,
            mem_requirements.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?);

    let image_memory = unsafe { device.allocate_memory(&alloc_info, None)? };

    unsafe { device.bind_image_memory(image, image_memory, 0)? };

    Ok((image, image_memory))
}

fn transition_image_layout(
    device: &ash::Device,
    command_pool: vk::CommandPool,
    queue: vk::Queue,
    image: vk::Image,
    mip_levels: u32,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
) -> Result<(), Box<dyn std::error::Error>> {
    let command_buffer = begin_single_time_commands(device, command_pool)?;

    let (src_access_mask, dst_access_mask, src_stage, dst_stage) = match (old_layout, new_layout) {
        (vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL) => (
            vk::AccessFlags::empty(),
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
        ),
        (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL) => (
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::SHADER_READ,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
        ),
        _ => return Err("Unsupported layout transition".into()),
    };

    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: mip_levels.max(1),
            base_array_layer: 0,
            layer_count: 1,
        })
        .src_access_mask(src_access_mask)
        .dst_access_mask(dst_access_mask);
    
    unsafe {
        device.cmd_pipeline_barrier(
            command_buffer,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );
    }
    
    end_single_time_commands(device, command_pool, queue, command_buffer)?;
    
    Ok(())
}

pub fn begin_single_time_commands(
    device: &ash::Device,
    command_pool: vk::CommandPool,
) -> Result<vk::CommandBuffer, Box<dyn std::error::Error>> {
    let alloc_info = vk::CommandBufferAllocateInfo::default()
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_pool(command_pool)
        .command_buffer_count(1);
    
    let command_buffer = unsafe { device.allocate_command_buffers(&alloc_info)?[0] };
    
    let begin_info = vk::CommandBufferBeginInfo::default()
        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    
    unsafe {
        device.begin_command_buffer(command_buffer, &begin_info)?;
    }
    
    Ok(command_buffer)
}

pub fn end_single_time_commands(
    device: &ash::Device,
    command_pool: vk::CommandPool,
    queue: vk::Queue,
    command_buffer: vk::CommandBuffer,
) -> Result<(), Box<dyn std::error::Error>> {
    unsafe {
        device.end_command_buffer(command_buffer)?;
        
        let command_buffers = [command_buffer];
        let submit_info = vk::SubmitInfo::default()
            .command_buffers(&command_buffers);
        
        device.queue_submit(queue, &[submit_info], vk::Fence::null())?;
        device.queue_wait_idle(queue)?;
        
        device.free_command_buffers(command_pool, &[command_buffer]);
    }
    
    Ok(())
}

pub fn create_image_view(
    device: &ash::Device,
    image: vk::Image,
    format: vk::Format,
) -> Result<vk::ImageView, Box<dyn std::error::Error>> {
    create_image_view_mip(device, image, format, 1)
}

pub fn create_image_view_mip(
    device: &ash::Device,
    image: vk::Image,
    format: vk::Format,
    mip_levels: u32,
) -> Result<vk::ImageView, Box<dyn std::error::Error>> {
    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: mip_levels.max(1),
            base_array_layer: 0,
            layer_count: 1,
        });

    let image_view = unsafe { device.create_image_view(&view_info, None)? };

    Ok(image_view)
}

fn find_memory_type(
    instance: &Instance,
    physical_device: vk::PhysicalDevice,
    type_filter: u32,
    properties: vk::MemoryPropertyFlags,
) -> Result<u32, Box<dyn std::error::Error>> {
    let mem_properties = unsafe { instance.get_physical_device_memory_properties(physical_device) };
    
    for i in 0..mem_properties.memory_type_count {
        if (type_filter & (1 << i)) != 0 &&
           mem_properties.memory_types[i as usize].property_flags.contains(properties) {
            return Ok(i);
        }
    }
    
    Err("Failed to find suitable memory type".into())
}