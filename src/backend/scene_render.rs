//! Extract Bevy scene → Flo Vulkan/OpenGL.
//! Supports: triangles, lines, StandardMaterial (+ base_color_texture), FloSurface,
//! FloDynamicMesh, CPU skinning, multi-batch textured draw.

use bevy::asset::AssetId;
use bevy::camera::{Camera3d, Projection};
use bevy::light::{DirectionalLight, GlobalAmbientLight, PointLight};
use bevy::math::{Mat3, Mat4, Vec3, Vec4};
use bevy::mesh::skinning::{SkinnedMesh, SkinnedMeshInverseBindposes};
use bevy::mesh::{Mesh3d, PrimitiveTopology};
use bevy::pbr::{MeshMaterial3d, StandardMaterial};
use bevy::prelude::*;
use bevy::window::{PrimaryWindow, RawHandleWrapperHolder};
use std::collections::HashMap;

use crate::scene::mesh::{MeshData, Vertex};
use crate::scene::texture_data::TextureData;
use crate::util::constants::CLEAR_COLOR_DEFAULT;

use super::flo_components::{FloDynamicMesh, FloSurface};
use super::{resolve_backend, BackendKind, BackendPreference, RenderEngine};

// ---------------------------------------------------------------------------
// Frame data
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawTopology {
    Triangles,
    Lines,
}

/// One GPU draw (world-space verts; albedo in vertex color, lighting in fragment).
pub struct DrawBatch {
    pub topology: DrawTopology,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    /// Base color map (glTF baseColorTexture).
    pub texture: Option<TextureData>,
    /// Metallic-roughness map (glTF: G=roughness, B=metallic).
    pub mr_texture: Option<TextureData>,
    pub roughness: f32,
    pub metallic: f32,
    pub unlit: bool,
}

/// Shared frame lighting (push constants / uniforms).
#[derive(Clone, Copy)]
pub struct FrameLight {
    pub light_dir: [f32; 3],
    pub light_strength: f32,
    pub view_pos: [f32; 3],
    pub ambient: [f32; 3],
}

pub struct ExtractedFrame {
    pub view_proj: Mat4,
    pub light: FrameLight,
    pub batches: Vec<DrawBatch>,
}

/// 128-byte push constant block matching scene*.vert
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ScenePush {
    view_proj: [[f32; 4]; 4],
    light_dir_strength: [f32; 4],
    view_pos: [f32; 4],
    ambient: [f32; 4],
    mat_params: [f32; 4], // roughness, metallic, unlit, has_mr
}

impl ScenePush {
    fn new(view_proj: Mat4, light: &FrameLight, roughness: f32, metallic: f32, unlit: bool, has_mr: bool) -> Self {
        Self {
            view_proj: view_proj.to_cols_array_2d(),
            light_dir_strength: [
                light.light_dir[0],
                light.light_dir[1],
                light.light_dir[2],
                light.light_strength,
            ],
            view_pos: [light.view_pos[0], light.view_pos[1], light.view_pos[2], 0.0],
            ambient: [light.ambient[0], light.ambient[1], light.ambient[2], 0.0],
            mat_params: [
                roughness,
                metallic,
                if unlit { 1.0 } else { 0.0 },
                if has_mr { 1.0 } else { 0.0 },
            ],
        }
    }
}

// ---------------------------------------------------------------------------
// Renderer
// ---------------------------------------------------------------------------

pub struct FloSceneRenderer {
    backend: SceneGpu,
    /// Static mesh cache (skipped for FloDynamicMesh / skinned).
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

    fn render_extracted(&mut self, frame: &ExtractedFrame) {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            SceneGpu::Vulkan(gpu) => gpu.draw(frame),
            #[cfg(feature = "opengl")]
            SceneGpu::OpenGl(gpu) => gpu.draw(frame),
        }
    }

    fn is_vulkan(&self) -> bool {
        match &self.backend {
            #[cfg(feature = "vulkan")]
            SceneGpu::Vulkan(_) => true,
            #[cfg(feature = "opengl")]
            SceneGpu::OpenGl(_) => false,
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }
}

// ---------------------------------------------------------------------------
// Plugin systems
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
        Ok(r) => world.insert_non_send(r),
        Err(e) => eprintln!("flo: failed to create scene renderer: {e}"),
    }
}

pub fn flo_render_scene(
    renderer: Option<NonSendMut<FloSceneRenderer>>,
    cameras: Query<(&GlobalTransform, Option<&Projection>), With<Camera3d>>,
    mesh_q: Query<(
        Entity,
        &Mesh3d,
        &GlobalTransform,
        Option<&MeshMaterial3d<StandardMaterial>>,
        Option<&FloSurface>,
        Option<&FloDynamicMesh>,
        Option<&SkinnedMesh>,
    )>,
    mesh_assets: Res<Assets<Mesh>>,
    materials: Res<Assets<StandardMaterial>>,
    images: Res<Assets<Image>>,
    inverse_bindposes: Res<Assets<SkinnedMeshInverseBindposes>>,
    joint_tf: Query<&GlobalTransform>,
    lights: Query<(&DirectionalLight, &GlobalTransform)>,
    point_lights: Query<(&PointLight, &GlobalTransform)>,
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
        renderer.render_extracted(&ExtractedFrame {
            view_proj: Mat4::IDENTITY,
            light: FrameLight {
                light_dir: [0.5, 1.0, 0.5],
                light_strength: 1.0,
                view_pos: [0.0, 0.0, 0.0],
                ambient: [0.15, 0.15, 0.15],
            },
            batches: Vec::new(),
        });
        return;
    };

    let view = cam_tf.to_matrix().inverse();
    let proj = projection_matrix(projection, aspect, renderer.is_vulkan());
    let view_proj = proj * view;
    let (light_dir, light_strength) = extract_light(&lights, &point_lights, cam_tf.translation());
    let ambient_rgb = extract_ambient(ambient.as_deref());
    let view_pos = cam_tf.translation();

    let light = FrameLight {
        light_dir: light_dir.to_array(),
        light_strength,
        view_pos: view_pos.to_array(),
        ambient: ambient_rgb,
    };

    let mut batches: Vec<DrawBatch> = Vec::new();

    for (_entity, mesh3d, tf, mat3d, flo_surf, dynamic, skinned) in mesh_q.iter() {
        let Some(bevy_mesh) = mesh_assets.get(&mesh3d.0) else {
            continue;
        };

        let topology = match bevy_mesh.primitive_topology() {
            PrimitiveTopology::LineList => DrawTopology::Lines,
            PrimitiveTopology::TriangleList => DrawTopology::Triangles,
            _ => continue,
        };

        let mat = resolve_material(mat3d, flo_surf, &materials, &images);

        let dynamic = dynamic.is_some() || skinned.is_some();
        let id = mesh3d.0.id();

        let local_mesh = if dynamic {
            mesh_data_from_bevy(bevy_mesh)
        } else {
            if !renderer.mesh_cache.contains_key(&id) {
                if let Some(data) = mesh_data_from_bevy(bevy_mesh) {
                    renderer.mesh_cache.insert(id, data);
                }
            }
            renderer.mesh_cache.get(&id).cloned()
        };
        let Some(local_mesh) = local_mesh else {
            continue;
        };

        let model = tf.to_matrix();
        let joint_mats =
            skinned.and_then(|s| build_joint_matrices(s, &joint_tf, &inverse_bindposes));

        let mut vertices = Vec::with_capacity(local_mesh.vertices.len());
        for (i, v) in local_mesh.vertices.iter().enumerate() {
            let (world_pos, world_n) = if let Some(ref joints) = joint_mats {
                if let Some((ji, jw)) = skin_attrs_at(bevy_mesh, i) {
                    skin_transform(v, joints, ji, jw)
                } else {
                    transform_vertex(v, model)
                }
            } else {
                transform_vertex(v, model)
            };

            // Albedo only — specular/diffuse in fragment shader.
            vertices.push(Vertex::with_color(
                world_pos.to_array(),
                world_n.to_array(),
                v.uv,
                mat.albedo,
            ));
        }

        batches.push(DrawBatch {
            topology,
            vertices,
            indices: local_mesh.indices.clone(),
            texture: mat.base_tex,
            mr_texture: mat.mr_tex,
            roughness: mat.roughness,
            metallic: mat.metallic,
            unlit: mat.unlit,
        });
    }

    renderer.render_extracted(&ExtractedFrame {
        view_proj,
        light,
        batches,
    });
}

struct ResolvedMat {
    albedo: [f32; 4],
    unlit: bool,
    base_tex: Option<TextureData>,
    mr_tex: Option<TextureData>,
    roughness: f32,
    metallic: f32,
}

fn resolve_material(
    mat3d: Option<&MeshMaterial3d<StandardMaterial>>,
    flo_surf: Option<&FloSurface>,
    materials: &Assets<StandardMaterial>,
    images: &Assets<Image>,
) -> ResolvedMat {
    if let Some(surf) = flo_surf {
        return ResolvedMat {
            albedo: surf.color,
            unlit: surf.unlit,
            base_tex: None,
            mr_tex: None,
            roughness: 0.5,
            metallic: 0.0,
        };
    }
    if let Some(h) = mat3d {
        if let Some(m) = materials.get(&h.0) {
            let base_tex = m
                .base_color_texture
                .as_ref()
                .and_then(|img_h| images.get(img_h))
                .and_then(image_to_texture);
            let mr_tex = m
                .metallic_roughness_texture
                .as_ref()
                .and_then(|img_h| images.get(img_h))
                .and_then(image_to_texture);
            return ResolvedMat {
                albedo: color_rgba(m),
                unlit: m.unlit,
                base_tex,
                mr_tex,
                roughness: m.perceptual_roughness.clamp(0.04, 1.0),
                metallic: m.metallic.clamp(0.0, 1.0),
            };
        }
    }
    ResolvedMat {
        albedo: [0.7, 0.7, 0.7, 1.0],
        unlit: false,
        base_tex: None,
        mr_tex: None,
        roughness: 0.5,
        metallic: 0.0,
    }
}

fn image_to_texture(img: &Image) -> Option<TextureData> {
    let data = img.data.as_ref()?;
    let w = img.texture_descriptor.size.width;
    let h = img.texture_descriptor.size.height;
    if w == 0 || h == 0 {
        return None;
    }
    use bevy::render::render_resource::TextureFormat;
    let rgba = match img.texture_descriptor.format {
        TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb => data.clone(),
        TextureFormat::Bgra8Unorm | TextureFormat::Bgra8UnormSrgb => {
            let mut out = Vec::with_capacity(data.len());
            for chunk in data.chunks_exact(4) {
                out.extend_from_slice(&[chunk[2], chunk[1], chunk[0], chunk[3]]);
            }
            out
        }
        other => {
            if data.len() == (w * h * 4) as usize {
                data.clone()
            } else {
                eprintln!("flo: unsupported image format {other:?}");
                return None;
            }
        }
    };
    Some(TextureData::new(rgba, w, h))
}

fn transform_vertex(v: &Vertex, model: Mat4) -> (Vec3, Vec3) {
    let pos = model.transform_point3(Vec3::from_array(v.position));
    let n = Mat3::from_mat4(model)
        .mul_vec3(Vec3::from_array(v.normal))
        .normalize_or_zero();
    (pos, n)
}

fn skin_attrs_at(mesh: &Mesh, i: usize) -> Option<([u32; 4], [f32; 4])> {
    use bevy::render::mesh::VertexAttributeValues;
    let ji = mesh.attribute(Mesh::ATTRIBUTE_JOINT_INDEX)?;
    let jw = mesh.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT)?;
    let indices = match ji {
        VertexAttributeValues::Uint16x4(v) if i < v.len() => {
            [v[i][0] as u32, v[i][1] as u32, v[i][2] as u32, v[i][3] as u32]
        }
        VertexAttributeValues::Uint32x4(v) if i < v.len() => v[i],
        _ => return None,
    };
    let weights = match jw {
        VertexAttributeValues::Float32x4(v) if i < v.len() => v[i],
        _ => return None,
    };
    Some((indices, weights))
}

fn skin_transform(
    v: &Vertex,
    joints: &[Mat4],
    indices: [u32; 4],
    weights: [f32; 4],
) -> (Vec3, Vec3) {
    let lp = Vec4::new(v.position[0], v.position[1], v.position[2], 1.0);
    let ln = Vec4::new(v.normal[0], v.normal[1], v.normal[2], 0.0);
    let mut pos = Vec3::ZERO;
    let mut nrm = Vec3::ZERO;
    for k in 0..4 {
        let w = weights[k];
        if w <= 0.0 {
            continue;
        }
        let j = indices[k] as usize;
        if j >= joints.len() {
            continue;
        }
        let m = joints[j];
        pos += (m * lp).truncate() * w;
        nrm += (m * ln).truncate() * w;
    }
    (pos, nrm.normalize_or_zero())
}

fn build_joint_matrices(
    skinned: &SkinnedMesh,
    joint_tf: &Query<&GlobalTransform>,
    inverse_bindposes: &Assets<SkinnedMeshInverseBindposes>,
) -> Option<Vec<Mat4>> {
    let ibm = inverse_bindposes.get(&skinned.inverse_bindposes)?;
    let mut out = Vec::with_capacity(skinned.joints.len());
    for (i, joint_e) in skinned.joints.iter().enumerate() {
        let world = joint_tf.get(*joint_e).ok()?.to_matrix();
        let inv = ibm.get(i).copied().unwrap_or(Mat4::IDENTITY);
        out.push(world * inv);
    }
    Some(out)
}

fn projection_matrix(projection: Option<&Projection>, aspect: f32, vulkan_y_flip: bool) -> Mat4 {
    let (fov, near, far) = match projection {
        Some(Projection::Perspective(p)) => (p.fov, p.near, p.far),
        _ => (std::f32::consts::FRAC_PI_4, 0.1, 1000.0),
    };
    let mut proj = Mat4::perspective_rh(fov, aspect.max(0.001), near, far);
    if vulkan_y_flip {
        proj.y_axis.y *= -1.0;
    }
    proj
}

fn extract_light(
    lights: &Query<(&DirectionalLight, &GlobalTransform)>,
    point_lights: &Query<(&PointLight, &GlobalTransform)>,
    cam_pos: Vec3,
) -> (Vec3, f32) {
    if let Some((light, tf)) = lights.iter().next() {
        let dir = (-tf.forward().as_vec3()).normalize_or_zero();
        // Bevy illuminance is in lux; map to a usable diffuse/specular scale.
        let strength = (light.illuminance / 12_000.0).clamp(0.5, 3.0);
        return (dir, strength);
    }
    // Fallback: point light → direction from surface toward light approximated from camera area
    if let Some((pl, tf)) = point_lights.iter().next() {
        let to_light = (tf.translation() - cam_pos).normalize_or_zero();
        let strength = (pl.intensity / 1_500_000.0).clamp(0.4, 2.5);
        return (to_light, strength);
    }
    (Vec3::new(0.5, 1.0, 0.5).normalize(), 1.0)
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

fn mesh_data_from_bevy(mesh: &Mesh) -> Option<MeshData> {
    MeshData::from_bevy_mesh(mesh)
}

// ---------------------------------------------------------------------------
// Vulkan
// ---------------------------------------------------------------------------

#[cfg(feature = "vulkan")]
struct VulkanScene {
    core: super::vulkan::common::VulkanCore,
    solid_pipeline: vk::Pipeline,
    solid_layout: vk::PipelineLayout,
    line_pipeline: vk::Pipeline,
    line_layout: vk::PipelineLayout,
    textured_pipeline: vk::Pipeline,
    textured_layout: vk::PipelineLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set_layout: vk::DescriptorSetLayout,
    sampler: vk::Sampler,
    white_texture: super::vulkan::texture::Texture,
    default_mr_texture: super::vulkan::texture::Texture,
    white_set: vk::DescriptorSet,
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
    allocate_descriptor_sets, create_buffer, create_descriptor_pool, create_descriptor_set_layout,
    update_descriptor_sets_texture, PipelineBuilder, VulkanCore,
};
#[cfg(feature = "vulkan")]
use super::vulkan::texture::{create_texture_sampler, Texture};
#[cfg(feature = "vulkan")]
use crate::scene::mesh::Vertex as MeshVertex;
#[cfg(feature = "vulkan")]
use crate::util::constants::{DEPTH_CLEAR_VALUE, STENCIL_CLEAR_VALUE};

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
            .size(std::mem::size_of::<ScenePush>() as u32);

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let descriptor_set_layout = create_descriptor_set_layout(&core.device, &bindings)?;

        let (solid_pipeline, solid_layout) = PipelineBuilder::new(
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
        .with_topology(vk::PrimitiveTopology::TRIANGLE_LIST)
        .with_alpha_blending(true)
        .build()?;

        let (line_pipeline, line_layout) = PipelineBuilder::new(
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
        .with_topology(vk::PrimitiveTopology::LINE_LIST)
        .build()?;

        let (textured_pipeline, textured_layout) = PipelineBuilder::new(
            core.device.clone(),
            "shaders/scene_textured.vert.spv",
            "shaders/scene_textured.frag.spv",
            core.swapchain_extent,
            core.render_pass,
        )?
        .with_vertex_input(
            vec![MeshVertex::get_binding_description()],
            MeshVertex::get_attribute_descriptions(),
        )
        .with_push_constants(vec![push])
        .with_descriptor_sets(vec![descriptor_set_layout])
        .with_depth_test(true)
        .with_cull_mode(vk::CullModeFlags::NONE)
        .with_topology(vk::PrimitiveTopology::TRIANGLE_LIST)
        .with_alpha_blending(true)
        .build()?;

        let sampler = create_texture_sampler(&core.device)?;
        let white = TextureData::new(vec![255, 255, 255, 255], 1, 1);
        // Default MR: G=1.0 roughness, B=0 metallic (when map absent we ignore via has_mr).
        let default_mr = TextureData::new(vec![0, 255, 0, 255], 1, 1);
        let white_texture = Texture::create(
            &core.instance,
            &core.device,
            core.physical_device,
            core.command_pool,
            core.graphics_queue,
            &white,
        )?;
        let default_mr_texture = Texture::create(
            &core.instance,
            &core.device,
            core.physical_device,
            core.command_pool,
            core.graphics_queue,
            &default_mr,
        )?;

        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: 256,
        }];
        let descriptor_pool = create_descriptor_pool(&core.device, 128, &pool_sizes)?;
        let sets = allocate_descriptor_sets(
            &core.device,
            descriptor_pool,
            &[descriptor_set_layout],
        )?;
        let white_set = sets[0];
        update_descriptor_sets_texture(&core.device, white_set, white_texture.view, sampler, 0);
        update_descriptor_sets_texture(
            &core.device,
            white_set,
            default_mr_texture.view,
            sampler,
            1,
        );

        let (vertex_buffer, vertex_memory) = create_host_buffer(
            &core,
            (std::mem::size_of::<Vertex>() * 256) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;
        let (index_buffer, index_memory) = create_host_buffer(
            &core,
            (std::mem::size_of::<u32>() * 256) as u64,
            vk::BufferUsageFlags::INDEX_BUFFER,
        )?;

        Ok(Self {
            core,
            solid_pipeline,
            solid_layout,
            line_pipeline,
            line_layout,
            textured_pipeline,
            textured_layout,
            descriptor_pool,
            descriptor_set_layout,
            sampler,
            white_texture,
            default_mr_texture,
            white_set,
            vertex_buffer,
            vertex_memory,
            index_buffer,
            index_memory,
            capacity_vertices: 256,
            capacity_indices: 256,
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
            let cap = n_verts.next_power_of_two().max(256);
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
            let cap = n_idx.next_power_of_two().max(256);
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
        // Merge all batches into one buffer with ranges
        let mut all_v = Vec::new();
        let mut all_i = Vec::new();
        struct Range {
            topology: DrawTopology,
            textured: bool,
            texture: Option<TextureData>,
            mr_texture: Option<TextureData>,
            roughness: f32,
            metallic: f32,
            unlit: bool,
            i_first: u32,
            i_count: u32,
        }
        let mut ranges = Vec::new();

        for batch in &frame.batches {
            if batch.indices.is_empty() || batch.vertices.is_empty() {
                continue;
            }
            let v_off = all_v.len() as u32;
            let i_first = all_i.len() as u32;
            all_v.extend_from_slice(&batch.vertices);
            for idx in &batch.indices {
                all_i.push(v_off + *idx);
            }
            ranges.push(Range {
                topology: batch.topology,
                textured: batch.texture.is_some(),
                texture: batch.texture.clone(),
                mr_texture: batch.mr_texture.clone(),
                roughness: batch.roughness,
                metallic: batch.metallic,
                unlit: batch.unlit,
                i_first,
                i_count: batch.indices.len() as u32,
            });
        }

        if let Err(e) = self.ensure_capacity(all_v.len().max(1), all_i.len().max(1)) {
            eprintln!("flo vulkan capacity: {e}");
            return;
        }

        unsafe {
            if !all_v.is_empty() {
                let size = (std::mem::size_of::<Vertex>() * all_v.len()) as u64;
                let ptr = self
                    .core
                    .device
                    .map_memory(self.vertex_memory, 0, size, vk::MemoryMapFlags::empty())
                    .expect("map vb");
                std::ptr::copy_nonoverlapping(all_v.as_ptr() as *const u8, ptr as *mut u8, size as usize);
                self.core.device.unmap_memory(self.vertex_memory);
            }
            if !all_i.is_empty() {
                let size = (std::mem::size_of::<u32>() * all_i.len()) as u64;
                let ptr = self
                    .core
                    .device
                    .map_memory(self.index_memory, 0, size, vk::MemoryMapFlags::empty())
                    .expect("map ib");
                std::ptr::copy_nonoverlapping(all_i.as_ptr() as *const u8, ptr as *mut u8, size as usize);
                self.core.device.unmap_memory(self.index_memory);
            }
        }

        // Recreate descriptor sets each frame (pool reset). White set is reallocated first.
        unsafe {
            let _ = self.core.device.reset_descriptor_pool(
                self.descriptor_pool,
                vk::DescriptorPoolResetFlags::empty(),
            );
        }
        let white_sets = allocate_descriptor_sets(
            &self.core.device,
            self.descriptor_pool,
            &[self.descriptor_set_layout],
        );
        let white_set = match white_sets {
            Ok(s) => {
                update_descriptor_sets_texture(
                    &self.core.device,
                    s[0],
                    self.white_texture.view,
                    self.sampler,
                    0,
                );
                update_descriptor_sets_texture(
                    &self.core.device,
                    s[0],
                    self.default_mr_texture.view,
                    self.sampler,
                    1,
                );
                s[0]
            }
            Err(_) => self.white_set,
        };

        // Per-batch base + MR textures (recreated each frame).
        let mut gpu_tex: Vec<Option<GpuBatchTex>> = Vec::new();
        for r in &ranges {
            if !r.textured {
                gpu_tex.push(None);
                continue;
            }
            let Some(ref td) = r.texture else {
                gpu_tex.push(None);
                continue;
            };
            let base = match Texture::create(
                &self.core.instance,
                &self.core.device,
                self.core.physical_device,
                self.core.command_pool,
                self.core.graphics_queue,
                td,
            ) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("flo base tex: {e}");
                    gpu_tex.push(None);
                    continue;
                }
            };
            let mr_owned = if let Some(ref mrd) = r.mr_texture {
                Texture::create(
                    &self.core.instance,
                    &self.core.device,
                    self.core.physical_device,
                    self.core.command_pool,
                    self.core.graphics_queue,
                    mrd,
                )
                .ok()
            } else {
                None
            };
            let mr_view = mr_owned
                .as_ref()
                .map(|t| t.view)
                .unwrap_or(self.default_mr_texture.view);

            match allocate_descriptor_sets(
                &self.core.device,
                self.descriptor_pool,
                &[self.descriptor_set_layout],
            ) {
                Ok(s) => {
                    update_descriptor_sets_texture(
                        &self.core.device,
                        s[0],
                        base.view,
                        self.sampler,
                        0,
                    );
                    update_descriptor_sets_texture(
                        &self.core.device,
                        s[0],
                        mr_view,
                        self.sampler,
                        1,
                    );
                    gpu_tex.push(Some(GpuBatchTex {
                        base: Some(base),
                        mr: mr_owned,
                        set: s[0],
                    }));
                }
                Err(_) => {
                    base.destroy(&self.core.device);
                    if let Some(m) = mr_owned {
                        m.destroy(&self.core.device);
                    }
                    gpu_tex.push(None);
                }
            }
        }

        let image_index = match self.core.begin_frame() {
            Ok(i) => i,
            Err(e) => {
                eprintln!("flo vulkan begin_frame: {e}");
                self.destroy_temp_textures(&gpu_tex);
                return;
            }
        };

        let cb = self.core.command_buffers[image_index as usize];
        let fb = self.core.framebuffers[image_index as usize];

        unsafe {
            let begin_info = vk::CommandBufferBeginInfo::default();
            self.core
                .device
                .begin_command_buffer(cb, &begin_info)
                .expect("begin cb");

            let clear_values = [
                vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: CLEAR_COLOR_DEFAULT,
                    },
                },
                vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: DEPTH_CLEAR_VALUE,
                        stencil: STENCIL_CLEAR_VALUE,
                    },
                },
            ];
            let rp_info = vk::RenderPassBeginInfo::default()
                .render_pass(self.core.render_pass)
                .framebuffer(fb)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: self.core.swapchain_extent,
                })
                .clear_values(&clear_values);
            self.core
                .device
                .cmd_begin_render_pass(cb, &rp_info, vk::SubpassContents::INLINE);

            if !all_v.is_empty() {
                self.core.device.cmd_bind_vertex_buffers(
                    cb,
                    0,
                    &[self.vertex_buffer],
                    &[0],
                );
                self.core.device.cmd_bind_index_buffer(
                    cb,
                    self.index_buffer,
                    0,
                    vk::IndexType::UINT32,
                );
            }

            for (ri, r) in ranges.iter().enumerate() {
                let has_mr = r.mr_texture.is_some();
                let push = ScenePush::new(
                    frame.view_proj,
                    &frame.light,
                    r.roughness,
                    r.metallic,
                    r.unlit,
                    has_mr,
                );
                let push_bytes = bytemuck::bytes_of(&push);

                let (pipeline, layout, set) = match (r.topology, r.textured) {
                    (DrawTopology::Lines, _) => (self.line_pipeline, self.line_layout, None),
                    (DrawTopology::Triangles, true) => {
                        let set = gpu_tex
                            .get(ri)
                            .and_then(|t| t.as_ref().map(|g| g.set))
                            .unwrap_or(white_set);
                        (self.textured_pipeline, self.textured_layout, Some(set))
                    }
                    (DrawTopology::Triangles, false) => {
                        (self.solid_pipeline, self.solid_layout, None)
                    }
                };

                self.core.device.cmd_bind_pipeline(
                    cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    pipeline,
                );
                self.core.device.cmd_push_constants(
                    cb,
                    layout,
                    vk::ShaderStageFlags::VERTEX,
                    0,
                    push_bytes,
                );
                if let Some(set) = set {
                    self.core.device.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::GRAPHICS,
                        layout,
                        0,
                        &[set],
                        &[],
                    );
                }
                self.core
                    .device
                    .cmd_draw_indexed(cb, r.i_count, 1, r.i_first, 0, 0);
            }

            self.core.device.cmd_end_render_pass(cb);
            self.core.device.end_command_buffer(cb).expect("end cb");
        }

        if let Err(e) = self.core.end_frame(image_index) {
            eprintln!("flo vulkan end_frame: {e}");
        }
        self.destroy_temp_textures(&gpu_tex);
    }

    fn destroy_temp_textures(&self, gpu_tex: &[Option<GpuBatchTex>]) {
        for t in gpu_tex {
            if let Some(g) = t {
                if let Some(ref base) = g.base {
                    base.destroy(&self.core.device);
                }
                if let Some(ref mr) = g.mr {
                    mr.destroy(&self.core.device);
                }
            }
        }
    }
}

// Helper type visible to destroy_temp_textures method scope
#[cfg(feature = "vulkan")]
struct GpuBatchTex {
    base: Option<Texture>,
    mr: Option<Texture>,
    set: vk::DescriptorSet,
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
    solid_program: glow::Program,
    textured_program: glow::Program,
    vao: glow::VertexArray,
    vbo: glow::Buffer,
    ebo: glow::Buffer,
    width: u32,
    height: u32,
}

#[cfg(feature = "opengl")]
use glow::HasContext;
#[cfg(feature = "opengl")]
use super::opengl::advanced::{create_context, load_program, upload_rgba_texture};

#[cfg(feature = "opengl")]
impl OpenGlScene {
    fn new(
        window_handle: &RawHandleWrapperHolder,
        width: u32,
        height: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let ctx = create_context(window_handle, width, height)?;
        let solid_program = load_program(
            &ctx.gl,
            "shaders/opengl/scene.vert",
            "shaders/opengl/scene.frag",
        )?;
        let textured_program = load_program(
            &ctx.gl,
            "shaders/opengl/scene_textured.vert",
            "shaders/opengl/scene_textured.frag",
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
            gl.enable(glow::BLEND);
            gl.blend_func(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA);
            gl.disable(glow::CULL_FACE);
            (vao, vbo, ebo)
        };
        Ok(Self {
            ctx,
            solid_program,
            textured_program,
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
            gl.bind_vertex_array(Some(self.vao));

            for batch in &frame.batches {
                if batch.indices.is_empty() {
                    continue;
                }
                let program = if batch.texture.is_some() {
                    self.textured_program
                } else {
                    self.solid_program
                };
                gl.use_program(Some(program));
                let loc = gl.get_uniform_location(program, "u_view_proj");
                gl.uniform_matrix_4_f32_slice(loc.as_ref(), false, &frame.view_proj.to_cols_array());
                let light = [
                    frame.light.light_dir[0],
                    frame.light.light_dir[1],
                    frame.light.light_dir[2],
                    frame.light.light_strength,
                ];
                if let Some(u) = gl.get_uniform_location(program, "u_light_dir_strength") {
                    gl.uniform_4_f32_slice(Some(&u), &light);
                }
                if let Some(u) = gl.get_uniform_location(program, "u_view_pos") {
                    gl.uniform_3_f32_slice(Some(&u), &frame.light.view_pos);
                }
                if let Some(u) = gl.get_uniform_location(program, "u_ambient") {
                    gl.uniform_3_f32_slice(Some(&u), &frame.light.ambient);
                }
                let has_mr = batch.mr_texture.is_some();
                let mat = [
                    batch.roughness,
                    batch.metallic,
                    if batch.unlit { 1.0 } else { 0.0 },
                    if has_mr { 1.0 } else { 0.0 },
                ];
                if let Some(u) = gl.get_uniform_location(program, "u_mat_params") {
                    gl.uniform_4_f32_slice(Some(&u), &mat);
                }

                let mut tex_ids = Vec::new();
                if let Some(ref td) = batch.texture {
                    if let Ok(t) = upload_rgba_texture(gl, td) {
                        gl.active_texture(glow::TEXTURE0);
                        gl.bind_texture(glow::TEXTURE_2D, Some(t));
                        if let Some(u) = gl.get_uniform_location(program, "u_base") {
                            gl.uniform_1_i32(Some(&u), 0);
                        }
                        tex_ids.push(t);
                    }
                }
                if let Some(ref mrd) = batch.mr_texture {
                    if let Ok(t) = upload_rgba_texture(gl, mrd) {
                        gl.active_texture(glow::TEXTURE1);
                        gl.bind_texture(glow::TEXTURE_2D, Some(t));
                        if let Some(u) = gl.get_uniform_location(program, "u_mr") {
                            gl.uniform_1_i32(Some(&u), 1);
                        }
                        tex_ids.push(t);
                    }
                }

                gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.vbo));
                gl.buffer_data_u8_slice(
                    glow::ARRAY_BUFFER,
                    bytemuck::cast_slice(&batch.vertices),
                    glow::DYNAMIC_DRAW,
                );
                gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.ebo));
                gl.buffer_data_u8_slice(
                    glow::ELEMENT_ARRAY_BUFFER,
                    bytemuck::cast_slice(&batch.indices),
                    glow::DYNAMIC_DRAW,
                );

                let mode = match batch.topology {
                    DrawTopology::Triangles => glow::TRIANGLES,
                    DrawTopology::Lines => glow::LINES,
                };
                gl.draw_elements(
                    mode,
                    batch.indices.len() as i32,
                    glow::UNSIGNED_INT,
                    0,
                );

                for t in tex_ids {
                    gl.delete_texture(t);
                }
            }
        }
        if let Err(e) = self.ctx.swap_buffers() {
            eprintln!("flo opengl swap: {e}");
        }
    }
}
