//! Extract Bevy Mesh3d/StandardMaterial/Camera/Light → Flo Vulkan/OpenGL draw.
//! MVP: static meshes, Lambert (or unlit) CPU shading, single combined draw.

use bevy::asset::AssetId;
use bevy::camera::{Camera3d, Projection};
use bevy::light::{DirectionalLight, GlobalAmbientLight};
use bevy::math::{Mat3, Mat4, Vec3};
use bevy::mesh::Mesh3d;
use bevy::pbr::{MeshMaterial3d, StandardMaterial};
use bevy::prelude::*;
use bevy::window::{PrimaryWindow, RawHandleWrapperHolder};
use std::collections::HashMap;

use crate::scene::mesh::{MeshData, Vertex};
use crate::util::constants::CLEAR_COLOR_DEFAULT;

use super::{resolve_backend, BackendKind, BackendPreference, RenderEngine};

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// Non-send GPU scene renderer (OpenGL main-thread bound).
pub struct FloSceneRenderer {
    backend: SceneGpu,
    /// Cached CPU mesh geometry keyed by asset id (before model transform).
    mesh_cache: HashMap<AssetId<Mesh>, MeshData>,
}

enum SceneGpu {
    #[cfg(feature = "vulkan")]
    Vulkan(VulkanScene),
    #[cfg(feature = "opengl")]
    OpenGl(OpenGlScene),
}

impl FloSceneRenderer {
    pub fn new(
        preference: BackendPreference,
        window_handle: &RawHandleWrapperHolder,
        width: u32,
        height: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let kind = resolve_backend(preference)?;
        println!("flo: engine=flo backend={kind}");
        let backend = match kind {
            BackendKind::Vulkan => {
                #[cfg(feature = "vulkan")]
                {
                    SceneGpu::Vulkan(VulkanScene::new(window_handle, width, height)?)
                }
                #[cfg(not(feature = "vulkan"))]
                {
                    let _ = (window_handle, width, height);
                    return Err("Vulkan feature disabled".into());
                }
            }
            BackendKind::OpenGl => {
                #[cfg(feature = "opengl")]
                {
                    SceneGpu::OpenGl(OpenGlScene::new(window_handle, width, height)?)
                }
                #[cfg(not(feature = "opengl"))]
                {
                    let _ = (window_handle, width, height);
                    return Err("OpenGL feature disabled".into());
                }
            }
        };
        Ok(Self {
            backend,
            mesh_cache: HashMap::new(),
        })
    }

    pub fn render_extracted(&mut self, frame: &ExtractedFrame) {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            SceneGpu::Vulkan(gpu) => gpu.draw(frame),
            #[cfg(feature = "opengl")]
            SceneGpu::OpenGl(gpu) => gpu.draw(frame),
        }
    }
}

pub struct ExtractedFrame {
    pub view_proj: Mat4,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

// ---------------------------------------------------------------------------
// Extract systems (plugin)
// ---------------------------------------------------------------------------

pub fn init_flo_scene_renderer(world: &mut World) {
    let config = world.resource::<crate::plugin::FloConfig>().clone();
    if config.engine != RenderEngine::Flo {
        return;
    }

    let (handle, width, height) = {
        let mut q =
            world.query_filtered::<(&RawHandleWrapperHolder, &Window), With<PrimaryWindow>>();
        let (h, w) = match q.single(world) {
            Ok(v) => v,
            Err(_) => {
                eprintln!("flo: no primary window for scene renderer");
                return;
            }
        };
        (
            h.clone(),
            w.physical_width().max(1),
            w.physical_height().max(1),
        )
    };

    match FloSceneRenderer::new(config.backend, &handle, width, height) {
        Ok(r) => {
            world.insert_non_send(r);
        }
        Err(e) => eprintln!("flo: failed to create scene renderer: {e}"),
    }
}

pub fn flo_render_scene(
    renderer: Option<NonSendMut<FloSceneRenderer>>,
    cameras: Query<(&GlobalTransform, Option<&Projection>), With<Camera3d>>,
    mesh_q: Query<(
        &Mesh3d,
        &MeshMaterial3d<StandardMaterial>,
        &GlobalTransform,
    )>,
    mesh_assets: Res<Assets<Mesh>>,
    materials: Res<Assets<StandardMaterial>>,
    lights: Query<(&DirectionalLight, &GlobalTransform)>,
    ambient: Option<Res<GlobalAmbientLight>>,
    windows: Query<&Window, With<PrimaryWindow>>,
) {
    let Some(mut renderer) = renderer else {
        return;
    };

    let Ok(window) = windows.single() else {
        return;
    };
    let aspect = {
        let w = window.physical_width().max(1) as f32;
        let h = window.physical_height().max(1) as f32;
        w / h
    };

    let Ok((cam_tf, projection)) = cameras.single() else {
        // No camera yet — clear empty frame
        renderer.render_extracted(&ExtractedFrame {
            view_proj: Mat4::IDENTITY,
            vertices: Vec::new(),
            indices: Vec::new(),
        });
        return;
    };

    let view = cam_tf.to_matrix().inverse();
    let proj = projection_matrix(projection, aspect, renderer_is_vulkan(&renderer));
    let view_proj = proj * view;

    let (light_dir, light_strength) = extract_light(&lights);
    let ambient_rgb = extract_ambient(ambient.as_deref());

    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for (mesh3d, mat3d, tf) in mesh_q.iter() {
        let Some(bevy_mesh) = mesh_assets.get(&mesh3d.0) else {
            continue;
        };
        let Some(material) = materials.get(&mat3d.0) else {
            continue;
        };

        let id = mesh3d.0.id();
        if !renderer.mesh_cache.contains_key(&id) {
            if let Some(data) = mesh_data_from_bevy(bevy_mesh) {
                renderer.mesh_cache.insert(id, data);
            } else {
                continue;
            }
        }
        let base = match renderer.mesh_cache.get(&id) {
            Some(m) => m,
            None => continue,
        };

        let model = tf.to_matrix();
        let normal_mat = Mat3::from_mat4(model);
        let base_color = color_rgba(material);
        let unlit = material.unlit;

        let base_index = vertices.len() as u32;
        for v in &base.vertices {
            let pos = model.transform_point3(Vec3::from_array(v.position));
            let n = normal_mat
                .mul_vec3(Vec3::from_array(v.normal))
                .normalize_or_zero();
            let shaded = if unlit {
                base_color
            } else {
                shade_lambert(base_color, n, light_dir, light_strength, ambient_rgb)
            };
            vertices.push(Vertex::with_color(
                pos.to_array(),
                n.to_array(),
                v.uv,
                shaded,
            ));
        }
        for i in &base.indices {
            indices.push(base_index + *i);
        }
    }

    renderer.render_extracted(&ExtractedFrame {
        view_proj,
        vertices,
        indices,
    });
}

fn renderer_is_vulkan(r: &FloSceneRenderer) -> bool {
    match &r.backend {
        #[cfg(feature = "vulkan")]
        SceneGpu::Vulkan(_) => true,
        #[cfg(feature = "opengl")]
        SceneGpu::OpenGl(_) => false,
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

fn projection_matrix(projection: Option<&Projection>, aspect: f32, vulkan_y_flip: bool) -> Mat4 {
    let (fov, near, far) = match projection {
        Some(Projection::Perspective(p)) => (p.fov, p.near, p.far),
        _ => (
            std::f32::consts::FRAC_PI_4,
            0.1,
            1000.0,
        ),
    };
    // Flo depth: standard 0..1, clear=1. Bevy uses reverse-Z; we approximate FOV only.
    let mut proj = Mat4::perspective_rh(fov, aspect.max(0.001), near, far);
    if vulkan_y_flip {
        proj.y_axis.y *= -1.0;
    }
    proj
}

fn extract_light(lights: &Query<(&DirectionalLight, &GlobalTransform)>) -> (Vec3, f32) {
    if let Some((light, tf)) = lights.iter().next() {
        let dir = (-tf.forward().as_vec3()).normalize_or_zero();
        let strength = (light.illuminance / 15_000.0).clamp(0.4, 2.0);
        (dir, strength)
    } else {
        (Vec3::new(0.5, 1.0, 0.5).normalize(), 1.0)
    }
}

fn extract_ambient(ambient: Option<&GlobalAmbientLight>) -> [f32; 3] {
    match ambient {
        Some(a) => {
            let c = a.color.to_linear();
            let k = (a.brightness / 1000.0).clamp(0.05, 0.6);
            [c.red * k, c.green * k, c.blue * k]
        }
        None => [0.15, 0.15, 0.15],
    }
}

fn color_rgba(material: &StandardMaterial) -> [f32; 4] {
    let c = material.base_color.to_linear();
    [c.red, c.green, c.blue, c.alpha]
}

fn shade_lambert(
    base: [f32; 4],
    normal: Vec3,
    light_dir: Vec3,
    strength: f32,
    ambient: [f32; 3],
) -> [f32; 4] {
    let ndl = normal.dot(light_dir).max(0.0) * strength;
    [
        (ambient[0] + ndl * (1.0 - ambient[0]).max(0.0)) * base[0],
        (ambient[1] + ndl * (1.0 - ambient[1]).max(0.0)) * base[1],
        (ambient[2] + ndl * (1.0 - ambient[2]).max(0.0)) * base[2],
        base[3],
    ]
}

fn mesh_data_from_bevy(mesh: &Mesh) -> Option<MeshData> {
    MeshData::from_bevy_mesh(mesh)
}

// ---------------------------------------------------------------------------
// Vulkan
// ---------------------------------------------------------------------------

#[cfg(feature = "vulkan")]
struct VulkanScene {
    core: super::vulkan::common::VulkanCore,
    pipeline: vk::Pipeline,
    pipeline_layout: vk::PipelineLayout,
    vertex_buffer: vk::Buffer,
    vertex_memory: vk::DeviceMemory,
    index_buffer: vk::Buffer,
    index_memory: vk::DeviceMemory,
    capacity_vertices: usize,
    capacity_indices: usize,
}

#[cfg(feature = "vulkan")]
use ash::vk;
#[cfg(feature = "vulkan")]
use super::vulkan::common::{
    create_buffer, record_command_buffer_unified, DrawMode, PipelineBuilder, RenderConfig,
    VulkanCore,
};
#[cfg(feature = "vulkan")]
use crate::scene::mesh::Vertex as MeshVertex;

#[cfg(feature = "vulkan")]
impl VulkanScene {
    fn new(
        window_handle: &RawHandleWrapperHolder,
        width: u32,
        height: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let core = VulkanCore::new_with_extent(
            window_handle,
            true,
            vk::Extent2D {
                width: width.max(1),
                height: height.max(1),
            },
        )?;

        let push = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX)
            .offset(0)
            .size(64); // mat4 view_proj

        let (pipeline, pipeline_layout) = PipelineBuilder::new(
            core.device.clone(),
            "shaders/scene.vert.spv",
            "shaders/scene.frag.spv",
            core.swapchain_extent,
            core.render_pass,
        )?
        .with_vertex_input(
            vec![MeshVertex::get_binding_description()],
            MeshVertex::get_attribute_descriptions(),
        )
        .with_push_constants(vec![push])
        .with_depth_test(true)
        .with_cull_mode(vk::CullModeFlags::NONE)
        .with_front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .build()?;

        // Start with small host-visible buffers; reallocate when needed.
        let (vertex_buffer, vertex_memory) = create_host_buffer(
            &core,
            (std::mem::size_of::<Vertex>() * 64) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;
        let (index_buffer, index_memory) = create_host_buffer(
            &core,
            (std::mem::size_of::<u32>() * 64) as u64,
            vk::BufferUsageFlags::INDEX_BUFFER,
        )?;

        Ok(Self {
            core,
            pipeline,
            pipeline_layout,
            vertex_buffer,
            vertex_memory,
            index_buffer,
            index_memory,
            capacity_vertices: 64,
            capacity_indices: 64,
        })
    }

    fn ensure_capacity(
        &mut self,
        n_verts: usize,
        n_idx: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if n_verts > self.capacity_vertices {
            unsafe {
                self.core.device.destroy_buffer(self.vertex_buffer, None);
                self.core.device.free_memory(self.vertex_memory, None);
            }
            let cap = n_verts.next_power_of_two().max(64);
            let (b, m) = create_host_buffer(
                &self.core,
                (std::mem::size_of::<Vertex>() * cap) as u64,
                vk::BufferUsageFlags::VERTEX_BUFFER,
            )?;
            self.vertex_buffer = b;
            self.vertex_memory = m;
            self.capacity_vertices = cap;
        }
        if n_idx > self.capacity_indices {
            unsafe {
                self.core.device.destroy_buffer(self.index_buffer, None);
                self.core.device.free_memory(self.index_memory, None);
            }
            let cap = n_idx.next_power_of_two().max(64);
            let (b, m) = create_host_buffer(
                &self.core,
                (std::mem::size_of::<u32>() * cap) as u64,
                vk::BufferUsageFlags::INDEX_BUFFER,
            )?;
            self.index_buffer = b;
            self.index_memory = m;
            self.capacity_indices = cap;
        }
        Ok(())
    }

    fn draw(&mut self, frame: &ExtractedFrame) {
        if let Err(e) = self.ensure_capacity(frame.vertices.len().max(1), frame.indices.len().max(1))
        {
            eprintln!("flo vulkan capacity: {e}");
            return;
        }

        // Upload
        unsafe {
            if !frame.vertices.is_empty() {
                let size = (std::mem::size_of::<Vertex>() * frame.vertices.len()) as u64;
                let ptr = self
                    .core
                    .device
                    .map_memory(self.vertex_memory, 0, size, vk::MemoryMapFlags::empty())
                    .expect("map vb");
                std::ptr::copy_nonoverlapping(
                    frame.vertices.as_ptr() as *const u8,
                    ptr as *mut u8,
                    size as usize,
                );
                self.core.device.unmap_memory(self.vertex_memory);
            }
            if !frame.indices.is_empty() {
                let size = (std::mem::size_of::<u32>() * frame.indices.len()) as u64;
                let ptr = self
                    .core
                    .device
                    .map_memory(self.index_memory, 0, size, vk::MemoryMapFlags::empty())
                    .expect("map ib");
                std::ptr::copy_nonoverlapping(
                    frame.indices.as_ptr() as *const u8,
                    ptr as *mut u8,
                    size as usize,
                );
                self.core.device.unmap_memory(self.index_memory);
            }
        }

        let image_index = match self.core.begin_frame() {
            Ok(i) => i,
            Err(e) => {
                eprintln!("flo vulkan begin_frame: {e}");
                return;
            }
        };

        let push = frame.view_proj.to_cols_array_2d();
        let push_bytes = bytemuck::cast_slice(&push);

        let mut config = RenderConfig::default();
        config.clear_color = CLEAR_COLOR_DEFAULT;
        config.push_constant_data = Some(push_bytes);
        config.push_constant_stages = vk::ShaderStageFlags::VERTEX;

        if !frame.indices.is_empty() {
            config.vertex_buffer = Some(self.vertex_buffer);
            config.index_buffer = Some(self.index_buffer);
            config.draw_mode = DrawMode::Indexed {
                index_count: frame.indices.len() as u32,
            };
        } else {
            config.draw_mode = DrawMode::Simple { vertex_count: 0 };
        }

        let cb = self.core.command_buffers[image_index as usize];
        let fb = self.core.framebuffers[image_index as usize];
        record_command_buffer_unified(
            &self.core.device,
            cb,
            self.core.render_pass,
            fb,
            self.core.swapchain_extent,
            self.pipeline,
            self.pipeline_layout,
            &config,
            true,
        );

        if let Err(e) = self.core.end_frame(image_index) {
            eprintln!("flo vulkan end_frame: {e}");
        }
    }
}

#[cfg(feature = "vulkan")]
fn create_host_buffer(
    core: &VulkanCore,
    size: u64,
    usage: vk::BufferUsageFlags,
) -> Result<(vk::Buffer, vk::DeviceMemory), Box<dyn std::error::Error>> {
    create_buffer(
        &core.instance,
        &core.device,
        core.physical_device,
        size.max(256),
        usage,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
}

// ---------------------------------------------------------------------------
// OpenGL
// ---------------------------------------------------------------------------

#[cfg(feature = "opengl")]
struct OpenGlScene {
    ctx: super::opengl::context::GlContext,
    program: glow::Program,
    vao: glow::VertexArray,
    vbo: glow::Buffer,
    ebo: glow::Buffer,
    width: u32,
    height: u32,
}

#[cfg(feature = "opengl")]
use glow::HasContext;
#[cfg(feature = "opengl")]
use super::opengl::advanced::{create_context, load_program};

#[cfg(feature = "opengl")]
impl OpenGlScene {
    fn new(
        window_handle: &RawHandleWrapperHolder,
        width: u32,
        height: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let ctx = create_context(window_handle, width, height)?;
        let program = load_program(
            &ctx.gl,
            "shaders/opengl/scene.vert",
            "shaders/opengl/scene.frag",
        )?;
        let (vao, vbo, ebo) = unsafe {
            let gl = &ctx.gl;
            let vao = gl.create_vertex_array().map_err(|e| e.to_string())?;
            let vbo = gl.create_buffer().map_err(|e| e.to_string())?;
            let ebo = gl.create_buffer().map_err(|e| e.to_string())?;
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
            let stride = std::mem::size_of::<Vertex>() as i32;
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, stride, 0);
            gl.enable_vertex_attrib_array(1);
            gl.vertex_attrib_pointer_f32(1, 3, glow::FLOAT, false, stride, 12);
            gl.enable_vertex_attrib_array(2);
            gl.vertex_attrib_pointer_f32(2, 2, glow::FLOAT, false, stride, 24);
            gl.enable_vertex_attrib_array(3);
            gl.vertex_attrib_pointer_f32(3, 4, glow::FLOAT, false, stride, 32);
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));
            gl.enable(glow::DEPTH_TEST);
            gl.disable(glow::CULL_FACE);
            (vao, vbo, ebo)
        };
        Ok(Self {
            ctx,
            program,
            vao,
            vbo,
            ebo,
            width: width.max(1),
            height: height.max(1),
        })
    }

    fn draw(&mut self, frame: &ExtractedFrame) {
        if let Err(e) = self.ctx.make_current() {
            eprintln!("flo opengl make_current: {e}");
            return;
        }
        let gl = &self.ctx.gl;
        unsafe {
            gl.viewport(0, 0, self.width as i32, self.height as i32);
            let c = CLEAR_COLOR_DEFAULT;
            gl.clear_color(c[0], c[1], c[2], c[3]);
            gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);
            gl.use_program(Some(self.program));
            let loc = gl.get_uniform_location(self.program, "u_view_proj");
            gl.uniform_matrix_4_f32_slice(loc.as_ref(), false, &frame.view_proj.to_cols_array());
            gl.bind_vertex_array(Some(self.vao));
            if !frame.vertices.is_empty() {
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.vbo));
                gl.buffer_data_u8_slice(
                    glow::ARRAY_BUFFER,
                    bytemuck::cast_slice(&frame.vertices),
                    glow::DYNAMIC_DRAW,
                );
            }
            if !frame.indices.is_empty() {
                gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.ebo));
                gl.buffer_data_u8_slice(
                    glow::ELEMENT_ARRAY_BUFFER,
                    bytemuck::cast_slice(&frame.indices),
                    glow::DYNAMIC_DRAW,
                );
                gl.draw_elements(
                    glow::TRIANGLES,
                    frame.indices.len() as i32,
                    glow::UNSIGNED_INT,
                    0,
                );
            }
        }
        if let Err(e) = self.ctx.swap_buffers() {
            eprintln!("flo opengl swap: {e}");
        }
    }
}
