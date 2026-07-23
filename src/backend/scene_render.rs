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

// Scene shaders embedded at compile time — host apps ship no shader files.
#[cfg(feature = "vulkan")]
const SCENE_VERT_SPV: &[u8] = include_bytes!("../../shaders/scene.vert.spv");
#[cfg(feature = "vulkan")]
const SCENE_FRAG_SPV: &[u8] = include_bytes!("../../shaders/scene.frag.spv");
#[cfg(feature = "opengl")]
const GL_SCENE_VERT: &str = include_str!("../../shaders/opengl/scene.vert");
#[cfg(feature = "opengl")]
const GL_SCENE_FRAG: &str = include_str!("../../shaders/opengl/scene.frag");

// ---------------------------------------------------------------------------
// Frame data
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawTopology {
    Triangles,
    Lines,
}

/// One GPU draw. Static meshes keep **local-space** verts in a GPU cache (`mesh_id`);
/// only `model` changes per instance. Dynamic/skinned fill `vertices` (world space, model=I).
pub struct DrawBatch {
    pub topology: DrawTopology,
    /// Static: reuse GPU mesh by asset id (no per-frame vertex upload).
    pub mesh_id: Option<AssetId<Mesh>>,
    /// Dynamic only (empty when `mesh_id` is set).
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub model: Mat4,
    pub albedo: [f32; 4],
    pub base_id: Option<AssetId<Image>>,
    pub mr_id: Option<AssetId<Image>>,
    pub normal_id: Option<AssetId<Image>>,
    pub ao_id: Option<AssetId<Image>>,
    pub roughness: f32,
    pub metallic: f32,
    pub reflectance: f32,
    pub unlit: bool,
}

/// Frame lights (Bevy-compatible premultiplied radiances).
#[derive(Clone, Copy)]
pub struct FrameLight {
    pub view_pos: [f32; 3],
    /// color.rgb * brightness (cd/m²), same as Bevy GPU ambient_color
    pub ambient: [f32; 3],
    /// Bevy Exposure::BLENDER → exp2(-9.7)/1.2
    pub exposure: f32,
    pub dir_active: bool,
    pub dir_to_light: [f32; 3],
    /// color * illuminance
    pub dir_radiance: [f32; 3],
    pub point_active: bool,
    pub point_pos: [f32; 3],
    /// 1 / range²
    pub point_inv_range2: f32,
    /// color * intensity / (4π)
    pub point_radiance: [f32; 3],
}

pub struct ExtractedFrame {
    pub view_proj: Mat4,
    pub light: FrameLight,
    pub batches: Vec<DrawBatch>,
}

/// Matches `shaders/scene.vert` push layout (256 bytes).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ScenePush {
    view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    view_pos_pad: [f32; 4],
    ambient_exposure: [f32; 4],
    dir_dir: [f32; 4],
    dir_color: [f32; 4],
    point_pos_invr2: [f32; 4],
    point_color: [f32; 4],
    mat_rmur: [f32; 4],
    /// x = flags (bit0 mr, bit1 normal, bit2 ao), yzw = albedo.rgb
    mat_flags_albedo: [f32; 4],
}

impl ScenePush {
    fn new(view_proj: Mat4, light: &FrameLight, batch: &DrawBatch) -> Self {
        let flags = (batch.mr_id.is_some() as u32)
            | ((batch.normal_id.is_some() as u32) << 1)
            | ((batch.ao_id.is_some() as u32) << 2);
        Self {
            view_proj: view_proj.to_cols_array_2d(),
            model: batch.model.to_cols_array_2d(),
            view_pos_pad: [
                light.view_pos[0],
                light.view_pos[1],
                light.view_pos[2],
                0.0,
            ],
            ambient_exposure: [
                light.ambient[0],
                light.ambient[1],
                light.ambient[2],
                light.exposure,
            ],
            dir_dir: [
                light.dir_to_light[0],
                light.dir_to_light[1],
                light.dir_to_light[2],
                if light.dir_active { 1.0 } else { 0.0 },
            ],
            dir_color: [
                light.dir_radiance[0],
                light.dir_radiance[1],
                light.dir_radiance[2],
                0.0,
            ],
            point_pos_invr2: [
                light.point_pos[0],
                light.point_pos[1],
                light.point_pos[2],
                light.point_inv_range2,
            ],
            point_color: [
                light.point_radiance[0],
                light.point_radiance[1],
                light.point_radiance[2],
                if light.point_active { 1.0 } else { 0.0 },
            ],
            mat_rmur: [
                batch.roughness,
                batch.metallic,
                if batch.unlit { 1.0 } else { 0.0 },
                batch.reflectance,
            ],
            mat_flags_albedo: [
                flags as f32,
                batch.albedo[0],
                batch.albedo[1],
                batch.albedo[2],
            ],
        }
    }
}

fn bevy_exposure_blender() -> f32 {
    (-9.7_f32).exp2() / 1.2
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
            SceneGpu::Vulkan(gpu) => gpu.draw(frame, &self.mesh_cache),
            #[cfg(feature = "opengl")]
            SceneGpu::OpenGl(gpu) => gpu.draw(frame, &self.mesh_cache),
        }
    }

    fn ensure_image(&mut self, id: AssetId<Image>, images: &Assets<Image>, srgb: bool) {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            SceneGpu::Vulkan(gpu) => gpu.ensure_image(id, images, srgb),
            #[cfg(feature = "opengl")]
            SceneGpu::OpenGl(gpu) => gpu.ensure_image(id, images, srgb),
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
            light: default_frame_light(),
            batches: Vec::new(),
        });
        return;
    };

    let view = cam_tf.to_matrix().inverse();
    let proj = projection_matrix(projection, aspect, renderer.is_vulkan());
    let view_proj = proj * view;
    let light = extract_frame_light(
        &lights,
        &point_lights,
        ambient.as_deref(),
        cam_tf.translation(),
    );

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

        let mat = resolve_material(mat3d, flo_surf, &materials);

        // Ensure GPU textures exist once (upload on first use only).
        if let Some(id) = mat.base_id {
            renderer.ensure_image(id, &images, true);
        }
        if let Some(id) = mat.mr_id {
            renderer.ensure_image(id, &images, false);
        }
        if let Some(id) = mat.normal_id {
            renderer.ensure_image(id, &images, false);
        }
        if let Some(id) = mat.ao_id {
            renderer.ensure_image(id, &images, false);
        }

        let is_dynamic = dynamic.is_some() || skinned.is_some();
        let id = mesh3d.0.id();
        let model = tf.to_matrix();

        if is_dynamic {
            // Skinned / dynamic: CPU path (world-space verts, model = I).
            let Some(local_mesh) = mesh_data_from_bevy(bevy_mesh) else {
                continue;
            };
            let joint_mats =
                skinned.and_then(|s| build_joint_matrices(s, &joint_tf, &inverse_bindposes));
            let (vertices, indices) =
                transform_mesh(&local_mesh, model, joint_mats.as_deref(), bevy_mesh);
            batches.push(DrawBatch {
                topology,
                mesh_id: None,
                vertices,
                indices,
                model: Mat4::IDENTITY,
                albedo: mat.albedo,
                base_id: mat.base_id,
                mr_id: mat.mr_id,
                normal_id: mat.normal_id,
                ao_id: mat.ao_id,
                roughness: mat.roughness,
                metallic: mat.metallic,
                reflectance: mat.reflectance,
                unlit: mat.unlit,
            });
        } else {
            // Static: cache local mesh once; GPU applies `model` in the VS.
            if !renderer.mesh_cache.contains_key(&id) {
                if let Some(data) = mesh_data_from_bevy(bevy_mesh) {
                    renderer.mesh_cache.insert(id, data);
                }
            }
            if !renderer.mesh_cache.contains_key(&id) {
                continue;
            }
            batches.push(DrawBatch {
                topology,
                mesh_id: Some(id),
                vertices: Vec::new(),
                indices: Vec::new(),
                model,
                albedo: mat.albedo,
                base_id: mat.base_id,
                mr_id: mat.mr_id,
                normal_id: mat.normal_id,
                ao_id: mat.ao_id,
                roughness: mat.roughness,
                metallic: mat.metallic,
                reflectance: mat.reflectance,
                unlit: mat.unlit,
            });
        }
    }

    renderer.render_extracted(&ExtractedFrame {
        view_proj,
        light,
        batches,
    });
}

fn transform_mesh(
    local_mesh: &MeshData,
    model: Mat4,
    joint_mats: Option<&[Mat4]>,
    bevy_mesh: &Mesh,
) -> (Vec<Vertex>, Vec<u32>) {
    let mut vertices = Vec::with_capacity(local_mesh.vertices.len());
    for (i, v) in local_mesh.vertices.iter().enumerate() {
        let (world_pos, world_n) = if let Some(joints) = joint_mats {
            if let Some((ji, jw)) = skin_attrs_at(bevy_mesh, i) {
                skin_transform(v, joints, ji, jw)
            } else {
                transform_vertex(v, model)
            }
        } else {
            transform_vertex(v, model)
        };
        let mut out = *v;
        out.position = world_pos.to_array();
        out.normal = world_n.to_array();
        let t = Vec3::from_array([v.tangent[0], v.tangent[1], v.tangent[2]]);
        let tw = Mat3::from_mat4(model).mul_vec3(t).normalize_or_zero();
        out.tangent = [tw.x, tw.y, tw.z, v.tangent[3]];
        vertices.push(out);
    }
    (vertices, local_mesh.indices.clone())
}

struct ResolvedMat {
    albedo: [f32; 4],
    unlit: bool,
    base_id: Option<AssetId<Image>>,
    mr_id: Option<AssetId<Image>>,
    normal_id: Option<AssetId<Image>>,
    ao_id: Option<AssetId<Image>>,
    roughness: f32,
    metallic: f32,
    reflectance: f32,
}

fn resolve_material(
    mat3d: Option<&MeshMaterial3d<StandardMaterial>>,
    flo_surf: Option<&FloSurface>,
    materials: &Assets<StandardMaterial>,
) -> ResolvedMat {
    if let Some(surf) = flo_surf {
        return ResolvedMat {
            albedo: surf.color,
            unlit: surf.unlit,
            base_id: None,
            mr_id: None,
            normal_id: None,
            ao_id: None,
            roughness: 0.5,
            metallic: 0.0,
            reflectance: 0.5,
        };
    }
    if let Some(h) = mat3d {
        if let Some(m) = materials.get(&h.0) {
            return ResolvedMat {
                albedo: color_rgba(m),
                unlit: m.unlit,
                base_id: m.base_color_texture.as_ref().map(|h| h.id()),
                mr_id: m.metallic_roughness_texture.as_ref().map(|h| h.id()),
                normal_id: m.normal_map_texture.as_ref().map(|h| h.id()),
                ao_id: m.occlusion_texture.as_ref().map(|h| h.id()),
                roughness: m.perceptual_roughness.clamp(0.089, 1.0),
                metallic: m.metallic.clamp(0.0, 1.0),
                reflectance: m.reflectance.clamp(0.0, 1.0),
            };
        }
    }
    ResolvedMat {
        albedo: [0.7, 0.7, 0.7, 1.0],
        unlit: false,
        base_id: None,
        mr_id: None,
        normal_id: None,
        ao_id: None,
        roughness: 0.5,
        metallic: 0.0,
        reflectance: 0.5,
    }
}

fn image_to_texture(img: &Image, srgb: bool) -> Option<TextureData> {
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
    Some(if srgb {
        TextureData::new(rgba, w, h)
    } else {
        TextureData::new_linear(rgba, w, h)
    })
}

fn default_frame_light() -> FrameLight {
    FrameLight {
        view_pos: [0.0, 0.0, 0.0],
        ambient: [80.0, 80.0, 80.0], // GlobalAmbientLight::default brightness * white
        exposure: bevy_exposure_blender(),
        dir_active: false,
        dir_to_light: [0.0, 1.0, 0.0],
        dir_radiance: [0.0, 0.0, 0.0],
        point_active: false,
        point_pos: [0.0, 0.0, 0.0],
        point_inv_range2: 0.0,
        point_radiance: [0.0, 0.0, 0.0],
    }
}

fn extract_frame_light(
    lights: &Query<(&DirectionalLight, &GlobalTransform)>,
    point_lights: &Query<(&PointLight, &GlobalTransform)>,
    ambient: Option<&GlobalAmbientLight>,
    cam_pos: Vec3,
) -> FrameLight {
    // Bevy: ambient_color = linear(color) * brightness
    let amb = ambient.cloned().unwrap_or_default();
    let ac = amb.color.to_linear();
    let ambient_rgb = [
        ac.red * amb.brightness,
        ac.green * amb.brightness,
        ac.blue * amb.brightness,
    ];

    let mut fl = FrameLight {
        view_pos: cam_pos.to_array(),
        ambient: ambient_rgb,
        exposure: bevy_exposure_blender(),
        dir_active: false,
        dir_to_light: [0.0, 1.0, 0.0],
        dir_radiance: [0.0, 0.0, 0.0],
        point_active: false,
        point_pos: [0.0, 0.0, 0.0],
        point_inv_range2: 0.0,
        point_radiance: [0.0, 0.0, 0.0],
    };

    if let Some((light, tf)) = lights.iter().next() {
        // Bevy: direction_to_light = -forward
        let dir = (-tf.forward().as_vec3()).normalize_or_zero();
        let c = light.color.to_linear();
        // Bevy: color * illuminance premultiplied
        fl.dir_active = true;
        fl.dir_to_light = dir.to_array();
        fl.dir_radiance = [
            c.red * light.illuminance,
            c.green * light.illuminance,
            c.blue * light.illuminance,
        ];
    }

    if let Some((pl, tf)) = point_lights.iter().next() {
        let c = pl.color.to_linear();
        // Bevy: intensity / 4π as luminous intensity factor
        let inv_4pi = 1.0 / (4.0 * std::f32::consts::PI);
        let range = pl.range.max(0.001);
        fl.point_active = true;
        fl.point_pos = tf.translation().to_array();
        fl.point_inv_range2 = 1.0 / (range * range);
        fl.point_radiance = [
            c.red * pl.intensity * inv_4pi,
            c.green * pl.intensity * inv_4pi,
            c.blue * pl.intensity * inv_4pi,
        ];
    }

    fl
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
struct VulkanGpuMesh {
    vertex_buffer: vk::Buffer,
    vertex_memory: vk::DeviceMemory,
    index_buffer: vk::Buffer,
    index_memory: vk::DeviceMemory,
    index_count: u32,
}

#[cfg(feature = "vulkan")]
struct VulkanScene {
    core: super::vulkan::common::VulkanCore,
    solid_pipeline: vk::Pipeline,
    solid_layout: vk::PipelineLayout,
    line_pipeline: vk::Pipeline,
    line_layout: vk::PipelineLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set_layout: vk::DescriptorSetLayout,
    sampler: vk::Sampler,
    white_texture: super::vulkan::texture::Texture,
    default_mr_texture: super::vulkan::texture::Texture,
    default_normal_texture: super::vulkan::texture::Texture,
    default_ao_texture: super::vulkan::texture::Texture,
    white_set: vk::DescriptorSet,
    /// Cached GPU textures by Bevy image asset id.
    tex_cache: HashMap<AssetId<Image>, Texture>,
    /// Cached descriptor sets for material texture combos.
    set_cache: HashMap<[Option<AssetId<Image>>; 4], vk::DescriptorSet>,
    /// Local-space mesh GPU buffers (static path).
    gpu_mesh_cache: HashMap<AssetId<Mesh>, VulkanGpuMesh>,
    /// Stream buffers for dynamic/skinned batches.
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

        let mut bindings = Vec::new();
        for b in 0u32..4 {
            bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            );
        }
        let descriptor_set_layout = create_descriptor_set_layout(&core.device, &bindings)?;

        let (solid_pipeline, solid_layout) = PipelineBuilder::from_bytes(
            core.device.clone(),
            SCENE_VERT_SPV.to_vec(),
            SCENE_FRAG_SPV.to_vec(),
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

        let (line_pipeline, line_layout) = PipelineBuilder::from_bytes(
            core.device.clone(),
            SCENE_VERT_SPV.to_vec(),
            SCENE_FRAG_SPV.to_vec(),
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
        .with_topology(vk::PrimitiveTopology::LINE_LIST)
        .build()?;

        let sampler = create_texture_sampler(&core.device)?;
        let white = TextureData::new(vec![255, 255, 255, 255], 1, 1); // sRGB
        let default_mr = TextureData::new_linear(vec![0, 255, 0, 255], 1, 1); // rough=1, metal=0
        let default_normal = TextureData::new_linear(vec![128, 128, 255, 255], 1, 1); // +Z
        let default_ao = TextureData::new_linear(vec![255, 255, 255, 255], 1, 1);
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
        let default_normal_texture = Texture::create(
            &core.instance,
            &core.device,
            core.physical_device,
            core.command_pool,
            core.graphics_queue,
            &default_normal,
        )?;
        let default_ao_texture = Texture::create(
            &core.instance,
            &core.device,
            core.physical_device,
            core.command_pool,
            core.graphics_queue,
            &default_ao,
        )?;

        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: 512,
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
        update_descriptor_sets_texture(
            &core.device,
            white_set,
            default_normal_texture.view,
            sampler,
            2,
        );
        update_descriptor_sets_texture(
            &core.device,
            white_set,
            default_ao_texture.view,
            sampler,
            3,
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
            descriptor_pool,
            descriptor_set_layout,
            sampler,
            white_texture,
            default_mr_texture,
            default_normal_texture,
            default_ao_texture,
            white_set,
            tex_cache: HashMap::new(),
            set_cache: HashMap::new(),
            gpu_mesh_cache: HashMap::new(),
            vertex_buffer,
            vertex_memory,
            index_buffer,
            index_memory,
            capacity_vertices: 256,
            capacity_indices: 256,
        })
    }

    fn ensure_gpu_mesh(
        &mut self,
        id: AssetId<Mesh>,
        cpu: &MeshData,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if self.gpu_mesh_cache.contains_key(&id) {
            return Ok(());
        }
        let v_size = (std::mem::size_of::<Vertex>() * cpu.vertices.len().max(1)) as u64;
        let i_size = (std::mem::size_of::<u32>() * cpu.indices.len().max(1)) as u64;
        let (vertex_buffer, vertex_memory) =
            create_host_buffer(&self.core, v_size, vk::BufferUsageFlags::VERTEX_BUFFER)?;
        let (index_buffer, index_memory) =
            create_host_buffer(&self.core, i_size, vk::BufferUsageFlags::INDEX_BUFFER)?;
        unsafe {
            if !cpu.vertices.is_empty() {
                let ptr = self
                    .core
                    .device
                    .map_memory(vertex_memory, 0, v_size, vk::MemoryMapFlags::empty())?;
                std::ptr::copy_nonoverlapping(
                    cpu.vertices.as_ptr() as *const u8,
                    ptr as *mut u8,
                    std::mem::size_of_val(cpu.vertices.as_slice()),
                );
                self.core.device.unmap_memory(vertex_memory);
            }
            if !cpu.indices.is_empty() {
                let ptr = self
                    .core
                    .device
                    .map_memory(index_memory, 0, i_size, vk::MemoryMapFlags::empty())?;
                std::ptr::copy_nonoverlapping(
                    cpu.indices.as_ptr() as *const u8,
                    ptr as *mut u8,
                    std::mem::size_of_val(cpu.indices.as_slice()),
                );
                self.core.device.unmap_memory(index_memory);
            }
        }
        self.gpu_mesh_cache.insert(
            id,
            VulkanGpuMesh {
                vertex_buffer,
                vertex_memory,
                index_buffer,
                index_memory,
                index_count: cpu.indices.len() as u32,
            },
        );
        Ok(())
    }

    fn ensure_image(&mut self, id: AssetId<Image>, images: &Assets<Image>, srgb: bool) {
        if self.tex_cache.contains_key(&id) {
            return;
        }
        let Some(img) = images.get(id) else {
            return;
        };
        let Some(data) = image_to_texture(img, srgb) else {
            return;
        };
        match Texture::create(
            &self.core.instance,
            &self.core.device,
            self.core.physical_device,
            self.core.command_pool,
            self.core.graphics_queue,
            &data,
        ) {
            Ok(tex) => {
                self.tex_cache.insert(id, tex);
            }
            Err(e) => eprintln!("flo: texture upload {id:?}: {e}"),
        }
    }

    fn view_for(&self, id: Option<AssetId<Image>>, fallback: vk::ImageView) -> vk::ImageView {
        id.and_then(|i| self.tex_cache.get(&i).map(|t| t.view))
            .unwrap_or(fallback)
    }

    fn descriptor_for_batch(&mut self, batch: &DrawBatch) -> vk::DescriptorSet {
        let key = [batch.base_id, batch.mr_id, batch.normal_id, batch.ao_id];
        if let Some(&set) = self.set_cache.get(&key) {
            return set;
        }
        let Ok(sets) = allocate_descriptor_sets(
            &self.core.device,
            self.descriptor_pool,
            &[self.descriptor_set_layout],
        ) else {
            return self.white_set;
        };
        let set = sets[0];
        let base = self.view_for(batch.base_id, self.white_texture.view);
        let mr = self.view_for(batch.mr_id, self.default_mr_texture.view);
        let nrm = self.view_for(batch.normal_id, self.default_normal_texture.view);
        let ao = self.view_for(batch.ao_id, self.default_ao_texture.view);
        update_descriptor_sets_texture(&self.core.device, set, base, self.sampler, 0);
        update_descriptor_sets_texture(&self.core.device, set, mr, self.sampler, 1);
        update_descriptor_sets_texture(&self.core.device, set, nrm, self.sampler, 2);
        update_descriptor_sets_texture(&self.core.device, set, ao, self.sampler, 3);
        self.set_cache.insert(key, set);
        set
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

    fn draw(&mut self, frame: &ExtractedFrame, mesh_cache: &HashMap<AssetId<Mesh>, MeshData>) {
        // Ensure static GPU meshes once; pack dynamic verts into stream buffer.
        let mut dyn_v = Vec::new();
        let mut dyn_i = Vec::new();
        enum DrawSrc {
            Static(AssetId<Mesh>),
            Dynamic { i_first: u32, i_count: u32 },
        }
        let mut draws: Vec<(usize, DrawSrc, DrawTopology)> = Vec::new();

        for (bi, batch) in frame.batches.iter().enumerate() {
            if let Some(mid) = batch.mesh_id {
                let Some(cpu) = mesh_cache.get(&mid) else {
                    continue;
                };
                if let Err(e) = self.ensure_gpu_mesh(mid, cpu) {
                    eprintln!("flo vulkan mesh cache: {e}");
                    continue;
                }
                draws.push((bi, DrawSrc::Static(mid), batch.topology));
            } else {
                if batch.indices.is_empty() || batch.vertices.is_empty() {
                    continue;
                }
                let v_off = dyn_v.len() as u32;
                let i_first = dyn_i.len() as u32;
                dyn_v.extend_from_slice(&batch.vertices);
                for idx in &batch.indices {
                    dyn_i.push(v_off + *idx);
                }
                draws.push((
                    bi,
                    DrawSrc::Dynamic {
                        i_first,
                        i_count: batch.indices.len() as u32,
                    },
                    batch.topology,
                ));
            }
        }

        if !dyn_v.is_empty() {
            if let Err(e) = self.ensure_capacity(dyn_v.len(), dyn_i.len()) {
                eprintln!("flo vulkan capacity: {e}");
                return;
            }
            unsafe {
                let size = (std::mem::size_of::<Vertex>() * dyn_v.len()) as u64;
                let ptr = self
                    .core
                    .device
                    .map_memory(self.vertex_memory, 0, size, vk::MemoryMapFlags::empty())
                    .expect("map vb");
                std::ptr::copy_nonoverlapping(
                    dyn_v.as_ptr() as *const u8,
                    ptr as *mut u8,
                    size as usize,
                );
                self.core.device.unmap_memory(self.vertex_memory);
                let size = (std::mem::size_of::<u32>() * dyn_i.len()) as u64;
                let ptr = self
                    .core
                    .device
                    .map_memory(self.index_memory, 0, size, vk::MemoryMapFlags::empty())
                    .expect("map ib");
                std::ptr::copy_nonoverlapping(
                    dyn_i.as_ptr() as *const u8,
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

        let cb = self.core.command_buffers[image_index as usize];
        let fb = self.core.framebuffers[image_index as usize];

        // Descriptor sets resolved before recording (may allocate).
        let sets: Vec<vk::DescriptorSet> = draws
            .iter()
            .map(|(bi, _, _)| self.descriptor_for_batch(&frame.batches[*bi]))
            .collect();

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

            for (ri, (bi, src, topology)) in draws.iter().enumerate() {
                let batch = &frame.batches[*bi];
                let push = ScenePush::new(frame.view_proj, &frame.light, batch);
                let push_bytes = bytemuck::bytes_of(&push);
                let (pipeline, layout) = match topology {
                    DrawTopology::Lines => (self.line_pipeline, self.line_layout),
                    DrawTopology::Triangles => (self.solid_pipeline, self.solid_layout),
                };

                let (vb, ib, i_first, i_count) = match src {
                    DrawSrc::Static(mid) => {
                        let g = &self.gpu_mesh_cache[mid];
                        (g.vertex_buffer, g.index_buffer, 0u32, g.index_count)
                    }
                    DrawSrc::Dynamic { i_first, i_count } => {
                        (self.vertex_buffer, self.index_buffer, *i_first, *i_count)
                    }
                };

                self.core.device.cmd_bind_pipeline(
                    cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    pipeline,
                );
                self.core
                    .device
                    .cmd_bind_vertex_buffers(cb, 0, &[vb], &[0]);
                self.core.device.cmd_bind_index_buffer(
                    cb,
                    ib,
                    0,
                    vk::IndexType::UINT32,
                );
                self.core.device.cmd_push_constants(
                    cb,
                    layout,
                    vk::ShaderStageFlags::VERTEX,
                    0,
                    push_bytes,
                );
                self.core.device.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    layout,
                    0,
                    &[sets[ri]],
                    &[],
                );
                self.core
                    .device
                    .cmd_draw_indexed(cb, i_count, 1, i_first, 0, 0);
            }

            self.core.device.cmd_end_render_pass(cb);
            self.core.device.end_command_buffer(cb).expect("end cb");
        }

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
struct OpenGlGpuMesh {
    vao: glow::VertexArray,
    vbo: glow::Buffer,
    ebo: glow::Buffer,
    index_count: i32,
}

#[cfg(feature = "opengl")]
struct OpenGlScene {
    ctx: super::opengl::context::GlContext,
    solid_program: glow::Program,
    /// Stream VAO for dynamic batches.
    vao: glow::VertexArray,
    vbo: glow::Buffer,
    ebo: glow::Buffer,
    width: u32,
    height: u32,
    tex_cache: HashMap<AssetId<Image>, glow::Texture>,
    gpu_mesh_cache: HashMap<AssetId<Mesh>, OpenGlGpuMesh>,
    white_tex: glow::Texture,
    default_mr: glow::Texture,
    default_normal: glow::Texture,
    default_ao: glow::Texture,
}

#[cfg(feature = "opengl")]
use glow::HasContext;
#[cfg(feature = "opengl")]
use super::opengl::advanced::{create_context, upload_rgba_texture};

#[cfg(feature = "opengl")]
unsafe fn gl_setup_vertex_attribs(gl: &glow::Context) {
    let stride = std::mem::size_of::<Vertex>() as i32;
    gl.enable_vertex_attrib_array(0);
    gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, stride, 0);
    gl.enable_vertex_attrib_array(1);
    gl.vertex_attrib_pointer_f32(1, 3, glow::FLOAT, false, stride, 12);
    gl.enable_vertex_attrib_array(2);
    gl.vertex_attrib_pointer_f32(2, 2, glow::FLOAT, false, stride, 24);
    gl.enable_vertex_attrib_array(3);
    gl.vertex_attrib_pointer_f32(3, 4, glow::FLOAT, false, stride, 32);
    gl.enable_vertex_attrib_array(4);
    gl.vertex_attrib_pointer_f32(4, 4, glow::FLOAT, false, stride, 48);
}

#[cfg(feature = "opengl")]
impl OpenGlScene {
    fn new(
        window_handle: &RawHandleWrapperHolder,
        width: u32,
        height: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let ctx = create_context(window_handle, width, height)?;
        let solid_program = unsafe {
            super::opengl::shader::compile_program(
                &ctx.gl,
                &super::opengl::shader::expand_embedded(GL_SCENE_VERT)?,
                &super::opengl::shader::expand_embedded(GL_SCENE_FRAG)?,
            )?
        };
        let (vao, vbo, ebo) = unsafe {
            let gl = &ctx.gl;
            let vao = gl.create_vertex_array().map_err(|e| e.to_string())?;
            let vbo = gl.create_buffer().map_err(|e| e.to_string())?;
            let ebo = gl.create_buffer().map_err(|e| e.to_string())?;
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
            gl_setup_vertex_attribs(gl);
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));
            gl.enable(glow::DEPTH_TEST);
            gl.enable(glow::BLEND);
            gl.blend_func(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA);
            gl.disable(glow::CULL_FACE);
            (vao, vbo, ebo)
        };
        let white_tex = unsafe {
            upload_rgba_texture(&ctx.gl, &TextureData::new(vec![255, 255, 255, 255], 1, 1))?
        };
        let default_mr = unsafe {
            upload_rgba_texture(
                &ctx.gl,
                &TextureData::new_linear(vec![0, 255, 0, 255], 1, 1),
            )?
        };
        let default_normal = unsafe {
            upload_rgba_texture(
                &ctx.gl,
                &TextureData::new_linear(vec![128, 128, 255, 255], 1, 1),
            )?
        };
        let default_ao = unsafe {
            upload_rgba_texture(
                &ctx.gl,
                &TextureData::new_linear(vec![255, 255, 255, 255], 1, 1),
            )?
        };
        Ok(Self {
            ctx,
            solid_program,
            vao,
            vbo,
            ebo,
            width: width.max(1),
            height: height.max(1),
            tex_cache: HashMap::new(),
            gpu_mesh_cache: HashMap::new(),
            white_tex,
            default_mr,
            default_normal,
            default_ao,
        })
    }

    fn ensure_gpu_mesh(&mut self, id: AssetId<Mesh>, cpu: &MeshData) {
        if self.gpu_mesh_cache.contains_key(&id) {
            return;
        }
        let gl = &self.ctx.gl;
        unsafe {
            let vao = match gl.create_vertex_array() {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("flo gl mesh vao: {e}");
                    return;
                }
            };
            let vbo = match gl.create_buffer() {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("flo gl mesh vbo: {e}");
                    return;
                }
            };
            let ebo = match gl.create_buffer() {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("flo gl mesh ebo: {e}");
                    return;
                }
            };
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
            gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                bytemuck::cast_slice(&cpu.vertices),
                glow::STATIC_DRAW,
            );
            gl_setup_vertex_attribs(gl);
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));
            gl.buffer_data_u8_slice(
                glow::ELEMENT_ARRAY_BUFFER,
                bytemuck::cast_slice(&cpu.indices),
                glow::STATIC_DRAW,
            );
            self.gpu_mesh_cache.insert(
                id,
                OpenGlGpuMesh {
                    vao,
                    vbo,
                    ebo,
                    index_count: cpu.indices.len() as i32,
                },
            );
        }
    }

    fn ensure_image(&mut self, id: AssetId<Image>, images: &Assets<Image>, srgb: bool) {
        if self.tex_cache.contains_key(&id) {
            return;
        }
        let Some(img) = images.get(id) else {
            return;
        };
        let Some(data) = image_to_texture(img, srgb) else {
            return;
        };
        if let Err(e) = self.ctx.make_current() {
            eprintln!("flo gl make_current: {e}");
            return;
        }
        match unsafe { upload_rgba_texture(&self.ctx.gl, &data) } {
            Ok(tex) => {
                self.tex_cache.insert(id, tex);
            }
            Err(e) => eprintln!("flo gl tex: {e}"),
        }
    }

    fn tex_or(&self, id: Option<AssetId<Image>>, fallback: glow::Texture) -> glow::Texture {
        id.and_then(|i| self.tex_cache.get(&i).copied())
            .unwrap_or(fallback)
    }

    fn draw(&mut self, frame: &ExtractedFrame, mesh_cache: &HashMap<AssetId<Mesh>, MeshData>) {
        if let Err(e) = self.ctx.make_current() {
            eprintln!("flo opengl make_current: {e}");
            return;
        }
        // Ensure static meshes before borrow of gl for draw loop.
        for batch in &frame.batches {
            if let Some(mid) = batch.mesh_id {
                if let Some(cpu) = mesh_cache.get(&mid) {
                    self.ensure_gpu_mesh(mid, cpu);
                }
            }
        }

        let gl = &self.ctx.gl;
        unsafe {
            gl.viewport(0, 0, self.width as i32, self.height as i32);
            let c = CLEAR_COLOR_DEFAULT;
            gl.clear_color(c[0], c[1], c[2], c[3]);
            gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);

            let program = self.solid_program;
            gl.use_program(Some(program));

            // Frame uniforms once.
            if let Some(u) = gl.get_uniform_location(program, "u_view_proj") {
                gl.uniform_matrix_4_f32_slice(
                    Some(&u),
                    false,
                    &frame.view_proj.to_cols_array(),
                );
            }
            if let Some(u) = gl.get_uniform_location(program, "u_view_pos") {
                gl.uniform_3_f32_slice(Some(&u), &frame.light.view_pos);
            }
            if let Some(u) = gl.get_uniform_location(program, "u_ambient_exposure") {
                gl.uniform_4_f32_slice(
                    Some(&u),
                    &[
                        frame.light.ambient[0],
                        frame.light.ambient[1],
                        frame.light.ambient[2],
                        frame.light.exposure,
                    ],
                );
            }
            if let Some(u) = gl.get_uniform_location(program, "u_dir_dir") {
                gl.uniform_4_f32_slice(
                    Some(&u),
                    &[
                        frame.light.dir_to_light[0],
                        frame.light.dir_to_light[1],
                        frame.light.dir_to_light[2],
                        if frame.light.dir_active { 1.0 } else { 0.0 },
                    ],
                );
            }
            if let Some(u) = gl.get_uniform_location(program, "u_dir_color") {
                gl.uniform_4_f32_slice(
                    Some(&u),
                    &[
                        frame.light.dir_radiance[0],
                        frame.light.dir_radiance[1],
                        frame.light.dir_radiance[2],
                        0.0,
                    ],
                );
            }
            if let Some(u) = gl.get_uniform_location(program, "u_point_pos") {
                gl.uniform_4_f32_slice(
                    Some(&u),
                    &[
                        frame.light.point_pos[0],
                        frame.light.point_pos[1],
                        frame.light.point_pos[2],
                        frame.light.point_inv_range2,
                    ],
                );
            }
            if let Some(u) = gl.get_uniform_location(program, "u_point_color") {
                gl.uniform_4_f32_slice(
                    Some(&u),
                    &[
                        frame.light.point_radiance[0],
                        frame.light.point_radiance[1],
                        frame.light.point_radiance[2],
                        if frame.light.point_active { 1.0 } else { 0.0 },
                    ],
                );
            }

            for batch in &frame.batches {
                let flags = (batch.mr_id.is_some() as u32)
                    | ((batch.normal_id.is_some() as u32) << 1)
                    | ((batch.ao_id.is_some() as u32) << 2);

                if let Some(u) = gl.get_uniform_location(program, "u_model") {
                    gl.uniform_matrix_4_f32_slice(
                        Some(&u),
                        false,
                        &batch.model.to_cols_array(),
                    );
                }
                if let Some(u) = gl.get_uniform_location(program, "u_mat_rmur") {
                    gl.uniform_4_f32_slice(
                        Some(&u),
                        &[
                            batch.roughness,
                            batch.metallic,
                            if batch.unlit { 1.0 } else { 0.0 },
                            batch.reflectance,
                        ],
                    );
                }
                if let Some(u) = gl.get_uniform_location(program, "u_mat_flags_albedo") {
                    gl.uniform_4_f32_slice(
                        Some(&u),
                        &[
                            flags as f32,
                            batch.albedo[0],
                            batch.albedo[1],
                            batch.albedo[2],
                        ],
                    );
                }

                let base = self.tex_or(batch.base_id, self.white_tex);
                let mr = self.tex_or(batch.mr_id, self.default_mr);
                let nrm = self.tex_or(batch.normal_id, self.default_normal);
                let ao = self.tex_or(batch.ao_id, self.default_ao);
                gl.active_texture(glow::TEXTURE0);
                gl.bind_texture(glow::TEXTURE_2D, Some(base));
                if let Some(u) = gl.get_uniform_location(program, "baseMap") {
                    gl.uniform_1_i32(Some(&u), 0);
                }
                gl.active_texture(glow::TEXTURE1);
                gl.bind_texture(glow::TEXTURE_2D, Some(mr));
                if let Some(u) = gl.get_uniform_location(program, "mrMap") {
                    gl.uniform_1_i32(Some(&u), 1);
                }
                gl.active_texture(glow::TEXTURE2);
                gl.bind_texture(glow::TEXTURE_2D, Some(nrm));
                if let Some(u) = gl.get_uniform_location(program, "normalMap") {
                    gl.uniform_1_i32(Some(&u), 2);
                }
                gl.active_texture(glow::TEXTURE3);
                gl.bind_texture(glow::TEXTURE_2D, Some(ao));
                if let Some(u) = gl.get_uniform_location(program, "aoMap") {
                    gl.uniform_1_i32(Some(&u), 3);
                }

                let mode = match batch.topology {
                    DrawTopology::Triangles => glow::TRIANGLES,
                    DrawTopology::Lines => glow::LINES,
                };

                if let Some(mid) = batch.mesh_id {
                    let Some(gpu) = self.gpu_mesh_cache.get(&mid) else {
                        continue;
                    };
                    gl.bind_vertex_array(Some(gpu.vao));
                    gl.draw_elements(mode, gpu.index_count, glow::UNSIGNED_INT, 0);
                } else {
                    if batch.indices.is_empty() || batch.vertices.is_empty() {
                        continue;
                    }
                    gl.bind_vertex_array(Some(self.vao));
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
                    gl.draw_elements(
                        mode,
                        batch.indices.len() as i32,
                        glow::UNSIGNED_INT,
                        0,
                    );
                }
            }
        }
        if let Err(e) = self.ctx.swap_buffers() {
            eprintln!("flo opengl swap: {e}");
        }
    }
}

